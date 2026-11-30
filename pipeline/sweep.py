"""Validation-only selection of one backbone cutoff."""

import contextlib
import hashlib
import io
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from backbone.disparity_filter import disparity_filter
from backbone.io import load_backbone
from backbone.noise_corrected import noise_corrected
from pipeline.build_backbones import (
    backbone_parameter,
    build_backbones,
)
from pipeline.config import ForecastConfig, SweepConfig, forecast_config_payload
from pipeline.forecast import create_dataloaders, evaluate, fit
from pipeline.run_forecast import (
    build_forecast_model,
    forecast_training_parameters,
    prepare_model_data,
    resolve_device,
    set_seed,
)
from shared.data.data_processor import select_nodes
from shared.data.reader import RawData, load_raw_data, validate_raw_data


@dataclass(frozen=True, slots=True)
class SweepCandidate:
    """One canonical backbone in the parameter grid."""

    value: float
    backbone: str
    data: RawData
    num_edges: int


@dataclass(frozen=True, slots=True)
class ValidationSummary:
    """Validation MAE and temporary checkpoints for one graph condition."""

    losses: tuple[float, ...]
    mean: float
    standard_deviation: float
    checkpoints: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class SharedValidationBaseline:
    """One original-graph baseline shared by both methods of an experiment."""

    forecast: ForecastConfig
    common_node_ids: np.ndarray
    summary: ValidationSummary


def run_sweep_config(
    config: SweepConfig,
    *,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
    progress: bool = True,
    comparison_node_ids: np.ndarray | None = None,
    shared_baseline: SharedValidationBaseline | None = None,
) -> Path | None:
    """Select one cutoff on common-node validation data and create four artifacts."""

    if not isinstance(config, SweepConfig):
        raise TypeError("config must be a SweepConfig")
    if not isinstance(dry_run, bool) or not isinstance(progress, bool):
        raise ValueError("dry_run and progress must be booleans")

    forecast = config.forecast
    device = resolve_device(forecast.device)
    output_dir = _output_directory(config, output_dir)
    output_parent = output_dir.parent
    if output_parent.exists() and not output_parent.is_dir():
        raise ValueError("sweep output parent must be a directory")
    if output_dir.exists():
        raise FileExistsError(f"sweep output already exists: {output_dir}")

    raw = load_raw_data(forecast.data_root / forecast.dataset / "raw")
    candidates = tuple(
        _candidate(config, raw, value, persist=not dry_run, progress=progress)
        for value in config.values
    )
    if comparison_node_ids is None:
        common_node_ids = _common_node_ids(raw, candidates)
        node_rule = "global_intersection"
    else:
        common_node_ids = _validate_comparison_node_ids(
            raw,
            candidates,
            comparison_node_ids,
        )
        node_rule = "joint_method_intersection"
    duplicate_of = _duplicate_candidates(candidates)

    if dry_run:
        print(
            f"sweep-plan | dataset={forecast.dataset} | model={forecast.model}"
            f" | method={config.method} | parameter={config.parameter_name}"
        )
        print(
            f"execution | values={','.join(f'{value:g}' for value in config.values)}"
            f" | seeds={','.join(str(seed) for seed in forecast.seeds)}"
            f" | epochs={forecast.epochs} | device={device}"
        )
        print(
            f"comparison | nodes={common_node_ids.size}/{raw.node_ids.size}"
            f" | node_rule={node_rule} | split=validation"
            " | metric=val_mae | test=no"
        )
        print(
            f"topology | candidates={len(candidates)}"
            " | unique_graphs="
            f"{len(candidates) - sum(value is not None for value in duplicate_of)}"
        )
        for candidate, repeated_value in zip(candidates, duplicate_of, strict=True):
            duplicate = (
                ""
                if repeated_value is None
                else f" | duplicate_of={repeated_value:g}"
            )
            print(
                f"candidate-topology | {config.parameter_name}={candidate.value:g}"
                f" | nodes={candidate.data.node_ids.size}"
                f" | edges={candidate.num_edges}{duplicate}"
            )
        print(f"outputs | directory={output_dir}")
        return None

    started_at = time.perf_counter()
    if progress:
        print(
            f"sweep | dataset={forecast.dataset} | model={forecast.model}"
            f" | method={config.method} | candidates={len(candidates)}"
            f" | common_nodes={common_node_ids.size} | test=no",
            flush=True,
        )

    with tempfile.TemporaryDirectory(prefix="backbone-sweep-") as temporary:
        checkpoint_root = Path(temporary)
        if shared_baseline is None:
            baseline = _train_condition(
                forecast,
                raw,
                common_node_ids,
                device,
                checkpoint_root / "original",
                label="original",
                progress=progress,
            )
        else:
            _validate_shared_baseline(
                shared_baseline,
                forecast,
                common_node_ids,
            )
            baseline = shared_baseline.summary
        candidate_summaries = []
        for index, candidate in enumerate(candidates, start=1):
            repeated_value = duplicate_of[index - 1]
            if progress:
                duplicate = (
                    ""
                    if repeated_value is None
                    else f" | duplicate_of={repeated_value:g}"
                )
                print(
                    f"candidate {index:02d}/{len(candidates):02d}"
                    f" | {config.parameter_name}={candidate.value:g}"
                    f" | nodes={candidate.data.node_ids.size}"
                    f" | edges={candidate.num_edges}{duplicate}",
                    flush=True,
                )
            if repeated_value is None:
                summary = _train_condition(
                    forecast,
                    candidate.data,
                    common_node_ids,
                    device,
                    checkpoint_root / f"candidate_{index}",
                    label=f"{config.parameter_name}={candidate.value:g}",
                    progress=progress,
                )
            else:
                repeated_index = next(
                    previous
                    for previous, previous_candidate in enumerate(
                        candidates[: index - 1]
                    )
                    if previous_candidate.value == repeated_value
                )
                summary = candidate_summaries[repeated_index]
            candidate_summaries.append(summary)

        selected_index = min(
            range(len(candidates)),
            key=lambda index: (
                candidate_summaries[index].mean,
                -candidates[index].num_edges,
                candidates[index].value,
            ),
        )
        selected = candidates[selected_index]
        selected_summary = candidate_summaries[selected_index]
        output_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{output_dir.name}-",
            dir=output_parent,
        ) as staging_parent:
            staging_dir = Path(staging_parent) / "artifacts"
            staging_dir.mkdir()
            _write_json(
                staging_dir / "selected_forecast.json",
                forecast_config_payload(
                    forecast, backbone=selected.backbone
                ),
            )
            _write_json(
                staging_dir / "selection.json",
                _selection_payload(
                    config,
                    raw,
                    common_node_ids,
                    candidates,
                    baseline,
                    tuple(candidate_summaries),
                    selected_index,
                    node_rule=node_rule,
                    duplicate_of=duplicate_of,
                    elapsed_seconds=time.perf_counter() - started_at,
                ),
            )
            staging_dir.rename(output_dir)

    if progress:
        print(
            f"selected | {config.parameter_name}={selected.value:g}"
            f" | val_mae={selected_summary.mean:.4f}"
            f" | backbone={selected.backbone}",
            flush=True,
        )
        print(f"done | artifacts={output_dir}", flush=True)
    return output_dir


def joint_comparison_node_ids(
    configs: tuple[SweepConfig, ...],
) -> np.ndarray:
    """Return the original-order node intersection across multiple sweeps."""

    if not configs:
        raise ValueError("at least one sweep config is required")
    first = configs[0].forecast
    for config in configs:
        forecast = config.forecast
        if forecast.dataset != first.dataset:
            raise ValueError("joint sweep configs must use the same dataset")
        if forecast.data_root != first.data_root:
            raise ValueError("joint sweep configs must use the same data_root")

    raw = load_raw_data(first.data_root / first.dataset / "raw")
    keep = np.ones(raw.node_ids.size, dtype=bool)
    for config in configs:
        for value in config.values:
            if config.method == "disp_fil":
                _, node_indices = disparity_filter(raw.adjacency, value)
            else:
                _, node_indices = noise_corrected(raw.adjacency, value)
            candidate_keep = np.zeros(raw.node_ids.size, dtype=bool)
            candidate_keep[node_indices] = True
            keep &= candidate_keep
    node_ids = raw.node_ids[keep]
    if node_ids.size == 0:
        raise ValueError("joint sweep candidates do not share any node")
    return node_ids


def prepare_shared_validation_baseline(
    forecast: ForecastConfig,
    common_node_ids: np.ndarray,
    checkpoint_dir: str | Path,
    *,
    progress: bool,
) -> SharedValidationBaseline:
    """Train one baseline whose checkpoints can be reused by DF and NC."""

    raw = load_raw_data(forecast.data_root / forecast.dataset / "raw")
    validated_ids = _validate_comparison_node_ids(raw, (), common_node_ids)
    device = resolve_device(forecast.device)
    summary = _train_condition(
        forecast,
        raw,
        validated_ids,
        device,
        Path(checkpoint_dir),
        label="original-shared",
        progress=progress,
    )
    return SharedValidationBaseline(
        forecast=forecast,
        common_node_ids=validated_ids,
        summary=summary,
    )


def _output_directory(
    config: SweepConfig, output_dir: str | Path | None
) -> Path:
    if output_dir is None:
        return config.output_root / config.config_file.stem
    if not isinstance(output_dir, (str, Path)):
        raise TypeError("output_dir must be a path")
    if isinstance(output_dir, str) and not output_dir.strip():
        raise ValueError("output_dir cannot be empty")
    output_dir = Path(output_dir)
    if output_dir.name in {"", ".", ".."}:
        raise ValueError("output_dir must identify a directory")
    return output_dir


def _candidate(
    config: SweepConfig,
    raw: RawData,
    value: float,
    *,
    persist: bool,
    progress: bool,
) -> SweepCandidate:
    alpha = value if config.method == "disp_fil" else None
    delta = value if config.method == "nois_corr" else None
    parameter_name, parameter_value, directory_name = backbone_parameter(
        config.method, alpha, delta
    )
    relative = f"{config.method}/{directory_name}"
    path = (
        config.forecast.data_root
        / config.forecast.dataset
        / "backbones"
        / relative
    )
    raw_dir = config.forecast.data_root / config.forecast.dataset / "raw"

    if path.exists():
        data, metadata = load_backbone(raw_dir, path)
        expected = {
            "dataset": config.forecast.dataset,
            "method": config.method,
            "parameter_name": parameter_name,
        }
        for name, expected_value in expected.items():
            if metadata[name] != expected_value:
                raise ValueError(f"existing backbone has unexpected {name}: {path}")
        if float(metadata["parameter_value"]) != parameter_value:
            raise ValueError(f"existing backbone has an unexpected cutoff: {path}")
    elif persist:
        output = (
            contextlib.nullcontext()
            if progress
            else contextlib.redirect_stdout(io.StringIO())
        )
        with output:
            build_backbones(
                [config.forecast.dataset],
                config.method,
                alpha=alpha,
                delta=delta,
                data_root=config.forecast.data_root,
            )
        data, _ = load_backbone(raw_dir, path)
    else:
        data = _extract_in_memory(raw, config.method, parameter_value)

    return SweepCandidate(
        value=value,
        backbone=relative,
        data=data,
        num_edges=_count_edges(data.adjacency),
    )


def _extract_in_memory(raw: RawData, method: str, value: float) -> RawData:
    if method == "disp_fil":
        adjacency, node_indices = disparity_filter(raw.adjacency, value)
    else:
        adjacency, node_indices = noise_corrected(raw.adjacency, value)
    selected = select_nodes(raw, node_indices)
    data = RawData(
        series=selected.series,
        adjacency=adjacency,
        node_ids=selected.node_ids,
        timestamps=selected.timestamps,
        stored_series_ndim=selected.stored_series_ndim,
    )
    validate_raw_data(data)
    return data


def _common_node_ids(
    raw: RawData, candidates: tuple[SweepCandidate, ...]
) -> np.ndarray:
    common = set(raw.node_ids.tolist())
    for candidate in candidates:
        common.intersection_update(candidate.data.node_ids.tolist())
    mask = np.asarray([node_id in common for node_id in raw.node_ids.tolist()])
    node_ids = raw.node_ids[mask]
    if node_ids.size == 0:
        raise ValueError("sweep candidates do not share any node")
    return node_ids


def _validate_comparison_node_ids(
    raw: RawData,
    candidates: tuple[SweepCandidate, ...],
    comparison_node_ids: np.ndarray,
) -> np.ndarray:
    node_ids = np.asarray(comparison_node_ids)
    if node_ids.ndim != 1 or node_ids.size == 0:
        raise ValueError(
            "comparison_node_ids must be a non-empty one-dimensional array"
        )
    if len(set(node_ids.tolist())) != node_ids.size:
        raise ValueError("comparison_node_ids cannot contain duplicates")

    requested = set(node_ids.tolist())
    ordered = np.asarray(
        [node_id for node_id in raw.node_ids.tolist() if node_id in requested],
        dtype=raw.node_ids.dtype,
    )
    if ordered.size != node_ids.size:
        raise ValueError("comparison_node_ids must belong to the original dataset")
    if not np.array_equal(ordered, node_ids):
        raise ValueError("comparison_node_ids must follow the original node order")
    for candidate in candidates:
        if not requested.issubset(set(candidate.data.node_ids.tolist())):
            raise ValueError("comparison_node_ids must be present in every candidate")
    return ordered


def _candidate_signature(candidate: SweepCandidate) -> bytes:
    digest = hashlib.sha256()
    for array in (candidate.data.node_ids, candidate.data.adjacency):
        contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.digest()


def _duplicate_candidates(
    candidates: tuple[SweepCandidate, ...],
) -> tuple[float | None, ...]:
    first_value_by_signature: dict[bytes, float] = {}
    duplicates = []
    for candidate in candidates:
        signature = _candidate_signature(candidate)
        duplicates.append(first_value_by_signature.get(signature))
        first_value_by_signature.setdefault(signature, candidate.value)
    return tuple(duplicates)


def _validate_shared_baseline(
    baseline: SharedValidationBaseline,
    forecast: ForecastConfig,
    common_node_ids: np.ndarray,
) -> None:
    if not isinstance(baseline, SharedValidationBaseline):
        raise TypeError("shared_baseline must be a SharedValidationBaseline")
    if baseline.forecast != forecast:
        raise ValueError("shared baseline forecast does not match the sweep forecast")
    if not np.array_equal(baseline.common_node_ids, common_node_ids):
        raise ValueError(
            "shared baseline nodes do not match the sweep comparison nodes"
        )
    if len(baseline.summary.losses) != len(forecast.seeds):
        raise ValueError("shared baseline does not contain every configured seed")
    missing = [
        checkpoint
        for checkpoint in baseline.summary.checkpoints
        if not checkpoint.is_file()
    ]
    if missing:
        raise ValueError("shared baseline checkpoints are no longer available")


def _condition_indices(data: RawData, common_node_ids: np.ndarray) -> tuple[int, ...]:
    positions = {node_id: index for index, node_id in enumerate(data.node_ids.tolist())}
    try:
        return tuple(positions[node_id] for node_id in common_node_ids.tolist())
    except KeyError as error:
        raise ValueError("common nodes are not present in a graph condition") from error


def _train_condition(
    config: ForecastConfig,
    data: RawData,
    common_node_ids: np.ndarray,
    device: torch.device,
    checkpoint_dir: Path,
    *,
    label: str,
    progress: bool,
) -> ValidationSummary:
    prepared = prepare_model_data(config, data)
    node_indices = _condition_indices(data, common_node_ids)
    checkpoint_dir.mkdir(parents=True)
    losses = []
    checkpoints = []
    for seed in config.seeds:
        if progress:
            print(f"fit | condition={label} | seed={seed}", flush=True)
        set_seed(seed, device)
        loaders = create_dataloaders(
            prepared,
            batch_size=config.batch_size,
            seed=seed,
            pin_memory=device.type == "cuda",
        )
        model = build_forecast_model(config, data).to(device)
        checkpoint = checkpoint_dir / f"seed_{seed}.pt"
        result = fit(
            model,
            loaders,
            prepared.scaler,
            target_feature=prepared.target_feature,
            checkpoint_path=checkpoint,
            progress=progress,
            validation_node_indices=node_indices,
            **forecast_training_parameters(config),
        )
        losses.append(result.best_validation_loss)
        checkpoints.append(checkpoint)
    return ValidationSummary(
        losses=tuple(losses),
        mean=float(np.mean(losses)),
        standard_deviation=float(np.std(losses)),
        checkpoints=tuple(checkpoints),
    )


def _selection_payload(
    config: SweepConfig,
    raw: RawData,
    common_node_ids: np.ndarray,
    candidates: tuple[SweepCandidate, ...],
    baseline: ValidationSummary,
    summaries: tuple[ValidationSummary, ...],
    selected_index: int,
    *,
    node_rule: str,
    duplicate_of: tuple[float | None, ...],
    elapsed_seconds: float,
) -> dict:
    selected = candidates[selected_index]
    return {
        "config_file": str(config.config_file),
        "forecast_config": str(config.forecast.config_file),
        "dataset": config.forecast.dataset,
        "model": config.forecast.model,
        "method": config.method,
        "parameter_name": config.parameter_name,
        "parameter_values": list(config.values),
        "selection_metric": "val_mae",
        "comparison": {
            "split": "validation",
            "node_rule": node_rule,
            "original_num_nodes": int(raw.node_ids.size),
            "common_num_nodes": int(common_node_ids.size),
            "common_node_ratio": float(common_node_ids.size / raw.node_ids.size),
            "common_node_ids": _json_node_ids(common_node_ids),
            "test_evaluated": False,
        },
        "baseline": _summary_payload(baseline),
        "unique_candidate_graphs": len(candidates)
        - sum(value is not None for value in duplicate_of),
        "candidates": [
            {
                config.parameter_name: candidate.value,
                "backbone": candidate.backbone,
                "num_nodes": int(candidate.data.node_ids.size),
                "num_edges": candidate.num_edges,
                "duplicate_of": repeated_value,
                **_summary_payload(summary),
            }
            for candidate, summary, repeated_value in zip(
                candidates,
                summaries,
                duplicate_of,
                strict=True,
            )
        ],
        "selected": {
            config.parameter_name: selected.value,
            "backbone": selected.backbone,
            "tie_break": ["mean_val_mae", "more_edges", "lower_cutoff"],
        },
        "elapsed_seconds": elapsed_seconds,
        "artifacts": {
            "selected_forecast": "selected_forecast.json",
        },
    }


def _summary_payload(summary: ValidationSummary) -> dict:
    return {
        "validation_mae_by_seed": list(summary.losses),
        "validation_mae_mean": summary.mean,
        "validation_mae_std": summary.standard_deviation,
    }


def _write_json(path: Path, payload: dict) -> None:
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    with path.open("w", encoding="utf-8") as file:
        file.write(serialized + "\n")


def _json_node_ids(node_ids: np.ndarray) -> list[str | int | float | bool]:
    values = []
    for node_id in node_ids:
        value = node_id.item() if isinstance(node_id, np.generic) else node_id
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError("byte node IDs must use UTF-8 encoding") from error
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError("node IDs must be strings or JSON numbers")
        values.append(value)
    return values


def _count_edges(adjacency: np.ndarray) -> int:
    edges = adjacency != 0
    edges = edges.copy()
    np.fill_diagonal(edges, False)
    return int(np.count_nonzero(edges))
