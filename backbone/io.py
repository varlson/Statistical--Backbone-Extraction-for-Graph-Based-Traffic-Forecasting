"""Save and load reusable backbone datasets."""

import json
from pathlib import Path

import numpy as np

from shared.data.data_processor import select_nodes
from shared.data.reader import RawData, load_raw_data, validate_raw_data


REQUIRED_FILES = ("adjacency.npy", "node_indices.npy", "node_ids.npy", "metadata.json")


def save_backbone(
    data: RawData,
    filtered_adjacency: np.ndarray,
    node_indices: np.ndarray,
    output_dir: str | Path,
    *,
    dataset: str,
    method: str,
    parameter_name: str,
    parameter_value: float,
) -> Path:
    """Save a filtered graph and any node-aligned arrays that changed."""

    validate_raw_data(data)
    node_indices = np.asarray(node_indices)
    selected = select_nodes(data, node_indices)
    if np.any(node_indices[1:] <= node_indices[:-1]):
        raise ValueError("node_indices must preserve the original node order")

    filtered_adjacency = np.asarray(filtered_adjacency)
    expected_shape = (node_indices.size, node_indices.size)
    if filtered_adjacency.shape != expected_shape:
        raise ValueError(
            f"filtered_adjacency must have shape {expected_shape}, "
            f"got {filtered_adjacency.shape}"
        )
    if filtered_adjacency.dtype != data.adjacency.dtype:
        raise ValueError("filtered_adjacency must preserve the original dtype")
    if (
        filtered_adjacency.dtype.kind not in "iuf"
        or not np.isfinite(filtered_adjacency).all()
    ):
        raise ValueError("filtered_adjacency must contain only finite real numbers")

    if isinstance(parameter_value, bool):
        raise ValueError("parameter_value must be a finite real number")
    try:
        parameter_value = float(parameter_value)
    except (TypeError, ValueError) as error:
        raise ValueError("parameter_value must be a finite real number") from error
    if not np.isfinite(parameter_value):
        raise ValueError("parameter_value must be finite")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset cannot be empty")
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method cannot be empty")
    if not isinstance(parameter_name, str) or not parameter_name.strip():
        raise ValueError("parameter_name cannot be empty")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "adjacency.npy", filtered_adjacency, allow_pickle=False)
    np.save(
        output_dir / "node_indices.npy",
        node_indices.astype(np.int64, copy=False),
        allow_pickle=False,
    )
    np.save(output_dir / "node_ids.npy", selected.node_ids, allow_pickle=False)

    nodes_removed = node_indices.size < data.adjacency.shape[0]
    series_path = output_dir / "series.npy"
    if nodes_removed:
        stored_series = selected.series
        if data.stored_series_ndim == 2:
            stored_series = stored_series[..., 0]
        np.save(series_path, stored_series, allow_pickle=False)
    elif series_path.exists():
        series_path.unlink()

    metadata = {
        "dataset": dataset,
        "method": method,
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "directed": True,
        "original_num_nodes": int(data.adjacency.shape[0]),
        "backbone_num_nodes": int(node_indices.size),
        "nodes_removed": int(data.adjacency.shape[0] - node_indices.size),
        "series_saved": nodes_removed,
        "stored_series_ndim": data.stored_series_ndim,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_dir


def load_backbone(
    raw_dir: str | Path, backbone_dir: str | Path
) -> tuple[RawData, dict]:
    """Load a backbone and restore timestamps from its original raw dataset."""

    raw_data = load_raw_data(raw_dir)
    backbone_dir = Path(backbone_dir)
    for filename in REQUIRED_FILES:
        if not (backbone_dir / filename).is_file():
            raise FileNotFoundError(f"required backbone file not found: {backbone_dir / filename}")

    try:
        adjacency = np.load(backbone_dir / "adjacency.npy", allow_pickle=False)
        node_indices = np.load(backbone_dir / "node_indices.npy", allow_pickle=False)
        node_ids = np.load(backbone_dir / "node_ids.npy", allow_pickle=False)
        metadata = json.loads((backbone_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"could not load backbone safely: {backbone_dir}") from error

    selected = select_nodes(raw_data, node_indices)
    if np.any(node_indices[1:] <= node_indices[:-1]):
        raise ValueError("node_indices must preserve the original node order")
    if node_ids.dtype != selected.node_ids.dtype or not np.array_equal(
        node_ids, selected.node_ids
    ):
        raise ValueError("node_ids do not match node_indices in the raw dataset")
    if adjacency.shape != selected.adjacency.shape:
        raise ValueError("backbone adjacency shape does not match node_indices")
    if adjacency.dtype != raw_data.adjacency.dtype:
        raise ValueError("backbone adjacency does not preserve the original dtype")

    nodes_removed = node_indices.size < raw_data.adjacency.shape[0]
    series_path = backbone_dir / "series.npy"
    if nodes_removed and not series_path.is_file():
        raise FileNotFoundError(f"series.npy is required when nodes are removed: {series_path}")
    if not nodes_removed and series_path.exists():
        raise ValueError("series.npy must only be stored when nodes are removed")

    series = selected.series
    if nodes_removed:
        try:
            stored_series = np.load(series_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"could not load backbone series safely: {series_path}") from error
        stored_ndim = stored_series.ndim
        if stored_ndim != raw_data.stored_series_ndim:
            raise ValueError("backbone series does not preserve its stored dimensions")
        if stored_ndim == 2:
            stored_series = stored_series[..., np.newaxis]
        if stored_ndim not in (2, 3):
            raise ValueError("backbone series must have shape [T, N] or [T, N, F]")
        if stored_series.dtype != raw_data.series.dtype:
            raise ValueError("backbone series does not preserve the original dtype")
        if not np.array_equal(stored_series, selected.series):
            raise ValueError("backbone series does not match node_indices in the raw dataset")
        series = stored_series

    _validate_metadata(metadata, raw_data, node_indices, nodes_removed)
    data = RawData(
        series=series,
        adjacency=adjacency,
        node_ids=node_ids,
        timestamps=raw_data.timestamps,
        stored_series_ndim=raw_data.stored_series_ndim,
    )
    validate_raw_data(data)
    return data, metadata


def _validate_metadata(
    metadata: dict, raw_data: RawData, node_indices: np.ndarray, nodes_removed: bool
) -> None:
    required = {
        "dataset",
        "method",
        "parameter_name",
        "parameter_value",
        "directed",
        "original_num_nodes",
        "backbone_num_nodes",
        "nodes_removed",
        "series_saved",
        "stored_series_ndim",
    }
    if not isinstance(metadata, dict) or required - metadata.keys():
        raise ValueError("metadata.json does not follow the backbone contract")
    original_nodes = raw_data.adjacency.shape[0]
    expected = {
        "directed": True,
        "original_num_nodes": original_nodes,
        "backbone_num_nodes": int(node_indices.size),
        "nodes_removed": int(original_nodes - node_indices.size),
        "series_saved": nodes_removed,
        "stored_series_ndim": raw_data.stored_series_ndim,
    }
    for key, value in expected.items():
        if metadata[key] != value:
            raise ValueError(f"metadata field {key!r} is inconsistent")
    names = (metadata["dataset"], metadata["method"], metadata["parameter_name"])
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("metadata names cannot be empty")
    if (
        isinstance(metadata["parameter_value"], bool)
        or not isinstance(metadata["parameter_value"], (int, float))
        or not np.isfinite(metadata["parameter_value"])
    ):
        raise ValueError("metadata parameter_value must be finite")
