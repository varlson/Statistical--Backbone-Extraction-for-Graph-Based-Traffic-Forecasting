"""Test-set summary for frozen final forecasting runs."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from pipeline.config import PROJECT_ROOT
from shared.evaluation.metrics import masked_regression_metrics


_CONDITIONS = ("original", "disparity_filter", "noise_corrected")


def summarize_test_protocol(
    protocol_file: str | Path,
    *,
    dry_run: bool = False,
) -> Path | None:
    """Compare final runs on the node intersection frozen by screening.

    Training and model evaluation remain the responsibility of ``forecast``.
    This reader recalculates test metrics from saved arrays without retraining.
    """

    protocol_path = Path(protocol_file).resolve()
    protocol = _read_json(protocol_path)
    _validate_protocol(protocol)
    selections = {
        name: _read_json(_relative_path(protocol_path, path))
        for name, path in protocol["selection"].items()
    }
    common_node_ids = _common_node_ids(selections, protocol)
    output_root = _relative_path(protocol_path, protocol["output_root"])
    run_metrics, _, _ = _read_condition_metrics(protocol, output_root, common_node_ids)
    summary = _summary_payload(protocol, common_node_ids, run_metrics)
    output_path = (
        PROJECT_ROOT
        / "outputs"
        / "test"
        / protocol["version"]
        / protocol["model"]
        / protocol["dataset"]
        / "summary.json"
    )
    if output_path.exists():
        raise FileExistsError(f"test summary already exists: {output_path}")
    if dry_run:
        print(
            "test-plan"
            f" | model={protocol['model']} | dataset={protocol['dataset']}"
            f" | nodes={common_node_ids.size}"
            f" | seeds={','.join(str(seed) for seed in protocol['seeds'])}"
        )
        print(f"outputs | summary={output_path}")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, summary)
    print(f"done | summary={output_path}")
    return output_path


def _read_condition_metrics(
    protocol: dict,
    output_root: Path,
    common_node_ids: np.ndarray,
) -> tuple[dict[str, dict[str, dict]], np.ndarray, np.ndarray]:
    results = {}
    reference_timestamps = None
    reference_targets = None
    for condition in _CONDITIONS:
        backbone = protocol["conditions"][condition]
        condition_path = Path("original") if backbone is None else Path(backbone)
        by_seed = {}
        for seed in protocol["seeds"]:
            run_dir = (
                output_root
                / protocol["dataset"]
                / condition_path
                / protocol["model"]
                / f"seed_{seed}"
            )
            predictions, targets, timestamps, node_ids = _read_run_arrays(run_dir)
            indices = _indices_for_ids(node_ids, common_node_ids)
            predictions = predictions[:, :, indices, :]
            targets = targets[:, :, indices, :]
            if reference_timestamps is None:
                reference_timestamps = timestamps
                reference_targets = targets
            else:
                if not np.array_equal(timestamps, reference_timestamps):
                    raise ValueError("final runs use different test timestamps")
                if not np.allclose(targets, reference_targets, equal_nan=True):
                    raise ValueError("final runs have different test targets")
            by_seed[str(seed)] = _metrics_payload(predictions, targets)
        results[condition] = by_seed
    if reference_timestamps is None or reference_targets is None:
        raise ValueError("test summary found no forecasting results")
    return results, reference_timestamps, reference_targets


def _read_run_arrays(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    required = {
        "predictions": run_dir / "predictions.npy",
        "targets": run_dir / "targets.npy",
        "timestamps": run_dir / "target_timestamps.npy",
        "node_ids": run_dir / "node_ids.npy",
        "manifest": run_dir / "run.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"final run is incomplete: {run_dir} (missing {', '.join(missing)})"
        )
    manifest = _read_json(required["manifest"])
    if "test" not in manifest:
        raise ValueError(f"final run manifest has no test result: {run_dir}")
    arrays = tuple(
        np.load(required[name], allow_pickle=False)
        for name in ("predictions", "targets", "timestamps", "node_ids")
    )
    predictions, targets, timestamps, node_ids = arrays
    if predictions.ndim != 4 or predictions.shape[-1] != 1:
        raise ValueError(f"predictions must have shape [sample, horizon, node, 1]: {run_dir}")
    if predictions.shape != targets.shape:
        raise ValueError(f"predictions and targets differ in shape: {run_dir}")
    if timestamps.shape != predictions.shape[:2]:
        raise ValueError(f"timestamps are not aligned with predictions: {run_dir}")
    if node_ids.ndim != 1 or node_ids.size != predictions.shape[2]:
        raise ValueError(f"node IDs are not aligned with predictions: {run_dir}")
    return predictions, targets, timestamps, node_ids


def _common_node_ids(selections: dict[str, dict], protocol: dict) -> np.ndarray:
    comparisons = []
    for name in ("disparity_filter", "noise_corrected"):
        selection = selections[name]
        comparison = selection.get("comparison")
        if not isinstance(comparison, dict):
            raise ValueError(f"selection has no comparison metadata: {name}")
        if selection.get("dataset") != protocol["dataset"] or selection.get("model") != protocol["model"]:
            raise ValueError(f"selection identity does not match protocol: {name}")
        if comparison.get("test_evaluated") is not False:
            raise ValueError(f"selection must be validation-only: {name}")
        comparisons.append(comparison)
    first, second = comparisons
    node_ids = first.get("common_node_ids")
    if not isinstance(node_ids, list) or not node_ids:
        raise ValueError("selection must provide non-empty common_node_ids")
    if first.get("node_rule") != "joint_method_intersection" or second.get("node_rule") != "joint_method_intersection":
        raise ValueError("test summary requires a joint-method node intersection")
    if node_ids != second.get("common_node_ids"):
        raise ValueError("DF and NC selections do not share the same common nodes")
    if len(node_ids) != protocol["comparison"]["common_num_nodes"]:
        raise ValueError("protocol has an unexpected common-node count")
    return np.asarray(node_ids)


def _indices_for_ids(node_ids: np.ndarray, common_node_ids: np.ndarray) -> tuple[int, ...]:
    if np.unique(node_ids).size != node_ids.size:
        raise ValueError("run node IDs must be unique")
    positions = {_id_key(node_id): index for index, node_id in enumerate(node_ids)}
    try:
        return tuple(positions[_id_key(node_id)] for node_id in common_node_ids)
    except KeyError as error:
        raise ValueError("a final run does not contain every common node") from error


def _id_key(value: object) -> object:
    """Normalize NumPy scalars and UTF-8 byte IDs to one comparable value."""

    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _metrics_payload(predictions: np.ndarray, targets: np.ndarray) -> dict:
    overall = asdict(masked_regression_metrics(predictions, targets))
    by_horizon = [
        {"horizon": index, **asdict(masked_regression_metrics(predictions[:, index - 1], targets[:, index - 1]))}
        for index in range(1, predictions.shape[1] + 1)
    ]
    return {"overall": overall, "by_horizon": by_horizon}


def _summary_payload(
    protocol: dict,
    common_node_ids: np.ndarray,
    results: dict,
) -> dict:
    conditions = {
        name: {"by_seed": values, "overall": _aggregate_overall(values)}
        for name, values in results.items()
    }
    paired = {
        "df_minus_original": _paired(results["disparity_filter"], results["original"]),
        "nc_minus_original": _paired(results["noise_corrected"], results["original"]),
    }
    summary = {
        "version": protocol["version"],
        "dataset": protocol["dataset"],
        "model": protocol["model"],
        "seeds": protocol["seeds"],
        "comparison": {
            "split": "test",
            "node_rule": protocol["comparison"]["node_rule"],
            "common_num_nodes": int(common_node_ids.size),
            "original_num_nodes": protocol["comparison"]["original_num_nodes"],
            "common_node_ids": _json_ids(common_node_ids),
        },
        "conditions": conditions,
        "paired_overall_difference": paired,
    }
    return summary


def _aggregate_overall(by_seed: dict[str, dict]) -> dict:
    return {
        metric: {
            "mean": float(np.mean([item["overall"][metric] for item in by_seed.values()])),
            "std": float(np.std([item["overall"][metric] for item in by_seed.values()])),
        }
        for metric in ("mae", "rmse", "mape")
    }


def _paired(backbone: dict[str, dict], original: dict[str, dict]) -> dict:
    by_seed = {
        seed: {
            metric: backbone[seed]["overall"][metric] - original[seed]["overall"][metric]
            for metric in ("mae", "rmse", "mape")
        }
        for seed in original
    }
    return {
        "definition": "backbone_minus_original",
        "by_seed": by_seed,
        "aggregate": {
            metric: {
                "mean": float(np.mean([item[metric] for item in by_seed.values()])),
                "std": float(np.std([item[metric] for item in by_seed.values()])),
            }
            for metric in ("mae", "rmse", "mape")
        },
    }


def _validate_protocol(protocol: dict) -> None:
    required = {"version", "dataset", "model", "seeds", "epochs", "selection", "conditions", "comparison", "output_root"}
    if set(protocol) != required:
        raise ValueError("protocol has unexpected or missing fields")
    if not isinstance(protocol["version"], str) or not protocol["version"]:
        raise ValueError("protocol version must be a non-empty string")
    if not isinstance(protocol["seeds"], list) or not protocol["seeds"] or len(set(protocol["seeds"])) != len(protocol["seeds"]):
        raise ValueError("protocol seeds must be a non-empty unique list")
    if set(protocol["selection"]) != {"disparity_filter", "noise_corrected"}:
        raise ValueError("protocol must identify DF and NC selections")
    if set(protocol["conditions"]) != set(_CONDITIONS):
        raise ValueError("protocol must define original, DF, and NC conditions")
    if protocol["conditions"]["original"] is not None:
        raise ValueError("original condition must use backbone=null")


def _relative_path(base: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("protocol path must be a non-empty string")
    path = Path(value)
    return path if path.is_absolute() else (base.parent / path).resolve()


def _read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            value = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _write_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def _json_ids(node_ids: np.ndarray) -> list:
    return [_id_key(value) for value in node_ids]
