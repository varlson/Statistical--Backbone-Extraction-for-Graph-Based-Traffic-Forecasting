"""Run all dataset-method backbone sweeps for one forecasting model."""

import contextlib
import io
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.config import (
    SweepConfig,
    SweepExperimentConfig,
    forecast_config_payload,
)
from pipeline.sweep import (
    joint_comparison_node_ids,
    prepare_shared_validation_baseline,
    run_sweep_config,
)


@dataclass(frozen=True, slots=True)
class ExperimentSweep:
    """One of the four sweeps in a model experiment."""

    config: SweepConfig
    output_dir: Path


def run_sweep_experiment(
    config: SweepExperimentConfig,
    *,
    dry_run: bool = False,
    progress: bool = True,
    resume: bool = False,
) -> tuple[Path, ...]:
    """Run both backbone methods over METR-LA and PEMS-BAY."""

    if not isinstance(config, SweepExperimentConfig):
        raise TypeError("config must be a SweepExperimentConfig")
    for value, name in (
        (dry_run, "dry_run"),
        (progress, "progress"),
        (resume, "resume"),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")

    sweeps = _experiment_sweeps(config)
    comparison_nodes = _joint_comparison_nodes(sweeps)
    completed = []
    pending = []
    for sweep in sweeps:
        if sweep.output_dir.exists():
            if not resume:
                raise FileExistsError(
                    f"sweep experiment output already exists: {sweep.output_dir}"
                )
            _validate_completed_sweep(
                sweep,
                comparison_nodes[sweep.config.forecast.dataset],
            )
            completed.append(sweep)
        else:
            pending.append(sweep)

    if dry_run:
        print(
            f"sweep-experiment-plan | model={config.model}"
            f" | combinations={len(sweeps)} | resume={'yes' if resume else 'no'}"
        )
        for index, sweep in enumerate(sweeps, start=1):
            status = "completed" if sweep in completed else "pending"
            print(_combination_line(index, len(sweeps), sweep, status=status))
            if status == "pending":
                run_sweep_config(
                    sweep.config,
                    output_dir=sweep.output_dir,
                    dry_run=True,
                    progress=False,
                    comparison_node_ids=comparison_nodes[
                        sweep.config.forecast.dataset
                    ],
                )
        return ()

    _preflight_pending(pending, comparison_nodes)
    if progress:
        print(
            f"sweep-experiment | model={config.model}"
            f" | combinations={len(sweeps)} | pending={len(pending)}"
            f" | completed={len(completed)}",
            flush=True,
        )

    with tempfile.TemporaryDirectory(
        prefix="backbone-sweep-experiment-"
    ) as temporary:
        checkpoint_root = Path(temporary)
        baselines = {}
        for index, sweep in enumerate(sweeps, start=1):
            if sweep in completed:
                if progress:
                    print(
                        _combination_line(
                            index, len(sweeps), sweep, status="skipped"
                        ),
                        flush=True,
                    )
                continue
            if progress:
                print(
                    _combination_line(
                        index, len(sweeps), sweep, status="running"
                    ),
                    flush=True,
                )
            dataset = sweep.config.forecast.dataset
            if dataset not in baselines:
                baselines[dataset] = prepare_shared_validation_baseline(
                    sweep.config.forecast,
                    comparison_nodes[dataset],
                    checkpoint_root / dataset / "original",
                    progress=progress,
                )
            run_sweep_config(
                sweep.config,
                output_dir=sweep.output_dir,
                progress=progress,
                comparison_node_ids=comparison_nodes[dataset],
                shared_baseline=baselines[dataset],
            )

    if progress:
        print(
            f"experiment-done | model={config.model}"
            f" | executed={len(pending)} | outputs={config.output_root / config.model}",
            flush=True,
        )
    return tuple(sweep.output_dir for sweep in sweeps)


def _experiment_sweeps(
    config: SweepExperimentConfig,
) -> tuple[ExperimentSweep, ...]:
    sweeps = []
    for forecast in config.forecasts:
        for method in ("disp_fil", "nois_corr"):
            if method == "disp_fil":
                parameter_name = "alpha"
                values = config.alpha_values
                method_dir = "disparity-filter"
            else:
                parameter_name = "delta"
                values = config.delta_values
                method_dir = "noise-corrected"
            sweeps.append(
                ExperimentSweep(
                    config=SweepConfig(
                        config_file=config.config_file,
                        forecast=forecast,
                        method=method,
                        parameter_name=parameter_name,
                        values=values,
                        output_root=config.output_root,
                    ),
                    output_dir=(
                        config.output_root
                        / config.model
                        / forecast.dataset
                        / method_dir
                    ),
                )
            )
    return tuple(sweeps)


def _joint_comparison_nodes(
    sweeps: tuple[ExperimentSweep, ...],
) -> dict[str, np.ndarray]:
    grouped = {}
    for sweep in sweeps:
        grouped.setdefault(sweep.config.forecast.dataset, []).append(sweep.config)
    return {
        dataset: joint_comparison_node_ids(tuple(configs))
        for dataset, configs in grouped.items()
    }


def _preflight_pending(
    sweeps: list[ExperimentSweep],
    comparison_nodes: dict[str, np.ndarray],
) -> None:
    for sweep in sweeps:
        with contextlib.redirect_stdout(io.StringIO()):
            run_sweep_config(
                sweep.config,
                output_dir=sweep.output_dir,
                dry_run=True,
                progress=False,
                comparison_node_ids=comparison_nodes[
                    sweep.config.forecast.dataset
                ],
            )


def _validate_completed_sweep(
    sweep: ExperimentSweep,
    comparison_node_ids: np.ndarray,
) -> None:
    output_dir = sweep.output_dir
    if not output_dir.is_dir():
        raise ValueError(f"completed sweep output must be a directory: {output_dir}")
    expected = {
        "selected_forecast.json",
        "selection.json",
    }
    missing = sorted(name for name in expected if not (output_dir / name).is_file())
    if missing:
        raise ValueError(
            f"completed sweep output is missing artifacts: {', '.join(missing)}"
        )

    selection = _read_json(output_dir / "selection.json")
    selected_forecast = _read_json(output_dir / "selected_forecast.json")
    expected_identity = {
        "model": sweep.config.forecast.model,
        "dataset": sweep.config.forecast.dataset,
        "method": sweep.config.method,
    }
    for name, expected_value in expected_identity.items():
        if selection.get(name) != expected_value:
            raise ValueError(
                f"completed sweep has unexpected {name}: {output_dir}"
            )
    if selection.get("parameter_name") != sweep.config.parameter_name or selection.get(
        "parameter_values"
    ) != list(sweep.config.values):
        raise ValueError(f"completed sweep has an unexpected cutoff grid: {output_dir}")
    comparison = selection.get("comparison")
    if (
        not isinstance(comparison, dict)
        or comparison.get("test_evaluated") is not False
    ):
        raise ValueError(
            f"completed sweep must record test_evaluated=false: {output_dir}"
        )
    if comparison.get("node_rule") != "joint_method_intersection":
        raise ValueError(
            f"completed sweep must use the joint method intersection: {output_dir}"
        )
    expected_node_ids = _json_node_ids(comparison_node_ids)
    if comparison.get("common_node_ids") != expected_node_ids:
        raise ValueError(
            f"completed sweep has unexpected comparison nodes: {output_dir}"
        )
    for name in ("model", "dataset"):
        if selected_forecast.get(name) != expected_identity[name]:
            raise ValueError(
                f"selected forecast has unexpected {name}: {output_dir}"
            )
    backbone = selected_forecast.get("backbone")
    if not isinstance(backbone, str) or not backbone.startswith(
        f"{sweep.config.method}/"
    ):
        raise ValueError(f"selected forecast has an unexpected backbone: {output_dir}")
    expected_forecast = forecast_config_payload(
        sweep.config.forecast,
        backbone=backbone,
    )
    if selected_forecast != expected_forecast:
        raise ValueError(
            f"selected forecast does not match the experiment config: {output_dir}"
        )


def _read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not validate completed sweep JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"completed sweep JSON must contain an object: {path}")
    return payload


def _json_node_ids(node_ids: np.ndarray) -> list[str | int | float | bool]:
    values = []
    for node_id in node_ids:
        value = node_id.item() if hasattr(node_id, "item") else node_id
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        values.append(value)
    return values


def _combination_line(
    index: int,
    total: int,
    sweep: ExperimentSweep,
    *,
    status: str,
) -> str:
    return (
        f"combination {index:02d}/{total:02d}"
        f" | dataset={sweep.config.forecast.dataset}"
        f" | method={sweep.config.method} | status={status}"
    )
