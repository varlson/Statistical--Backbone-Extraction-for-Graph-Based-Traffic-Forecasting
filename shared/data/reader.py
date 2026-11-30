"""Load and validate a dataset's raw NumPy arrays."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class RawData:
    """Arrays read from ``data/<dataset>/raw`` in their canonical layout."""

    series: np.ndarray
    adjacency: np.ndarray
    node_ids: np.ndarray
    timestamps: np.ndarray
    stored_series_ndim: int = 3


def load_raw_data(raw_dir: str | Path) -> RawData:
    """Load the four raw files without changing values or node order.

    A stored series with shape ``[T, N]`` receives only a singleton feature
    axis and is returned as ``[T, N, 1]``. The adjacency is never symmetrized.
    """

    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw directory not found: {raw_dir}")

    arrays = {}
    for name in ("series", "adjacency", "node_ids", "timestamps"):
        path = raw_dir / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"required raw file not found: {path}")
        try:
            arrays[name] = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(f"could not load raw file safely: {path}") from error

    series = arrays["series"]
    stored_series_ndim = series.ndim
    if series.ndim == 2:
        series = series[..., np.newaxis]

    data = RawData(
        series=series,
        adjacency=arrays["adjacency"],
        node_ids=arrays["node_ids"],
        timestamps=arrays["timestamps"],
        stored_series_ndim=stored_series_ndim,
    )
    validate_raw_data(data)
    return data


def validate_raw_data(data: RawData) -> None:
    """Validate the canonical arrays and their stored series layout."""

    series = data.series
    adjacency = data.adjacency
    node_ids = data.node_ids
    timestamps = data.timestamps

    if series.ndim != 3 or 0 in series.shape:
        raise ValueError(f"series must have shape [T, N, F], got {series.shape}")
    if data.stored_series_ndim not in (2, 3):
        raise ValueError("stored_series_ndim must be 2 or 3")
    if data.stored_series_ndim == 2 and series.shape[2] != 1:
        raise ValueError("a two-dimensional stored series must have one feature")
    if series.dtype.kind not in "iuf" or not np.isfinite(series).all():
        raise ValueError("series must contain only finite real numbers")

    num_steps, num_nodes, _ = series.shape
    if adjacency.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"adjacency must have shape [{num_nodes}, {num_nodes}], "
            f"got {adjacency.shape}"
        )
    if adjacency.dtype.kind not in "iuf" or not np.isfinite(adjacency).all():
        raise ValueError("adjacency must contain only finite real numbers")

    if node_ids.ndim != 1 or node_ids.shape[0] != num_nodes:
        raise ValueError(f"node_ids must have shape [{num_nodes}], got {node_ids.shape}")
    if np.unique(node_ids).size != num_nodes:
        raise ValueError("node_ids must be unique")

    if timestamps.ndim != 1 or timestamps.shape[0] != num_steps:
        raise ValueError(
            f"timestamps must have shape [{num_steps}], got {timestamps.shape}"
        )
    if timestamps.dtype.kind not in "Miuf":
        raise ValueError("timestamps must use a datetime or numeric dtype")
    if timestamps.dtype.kind == "M" and np.isnat(timestamps).any():
        raise ValueError("timestamps cannot contain NaT")
    if not np.all(timestamps[1:] > timestamps[:-1]):
        raise ValueError("timestamps must be strictly increasing")
