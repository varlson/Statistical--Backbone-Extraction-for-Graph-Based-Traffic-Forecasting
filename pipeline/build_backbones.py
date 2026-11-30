"""Extract and save backbone datasets."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from backbone.disparity_filter import disparity_filter
from backbone.io import load_backbone, save_backbone
from backbone.noise_corrected import noise_corrected
from shared.data.reader import load_raw_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_backbones(
    datasets: list[str] | tuple[str, ...],
    method: str,
    *,
    alpha: float | Sequence[float] | None = None,
    delta: float | Sequence[float] | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
    overwrite: bool = False,
) -> list[Path]:
    """Build one method and one or more cutoffs for each dataset."""

    if not datasets:
        raise ValueError("at least one dataset is required")
    if len(set(datasets)) != len(datasets):
        raise ValueError("datasets cannot contain duplicates")

    parameter_name, parameters = _backbone_parameters(method, alpha, delta)
    data_root = Path(data_root)
    output_dirs = [
        data_root / dataset / "backbones" / method / directory_name
        for dataset in datasets
        for _, directory_name in parameters
    ]
    existing = [path for path in output_dirs if path.exists()]
    if existing and not overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"backbone already exists: {paths}; use --overwrite")

    output_index = 0
    for dataset in datasets:
        raw_dir = data_root / dataset / "raw"
        data = load_raw_data(raw_dir)
        original_edges = _count_edges(data.adjacency)

        for parameter_value, _ in parameters:
            output_dir = output_dirs[output_index]
            output_index += 1
            if method == "disp_fil":
                filtered_adjacency, node_indices = disparity_filter(
                    data.adjacency, parameter_value
                )
            else:
                filtered_adjacency, node_indices = noise_corrected(
                    data.adjacency, parameter_value
                )

            save_backbone(
                data,
                filtered_adjacency,
                node_indices,
                output_dir,
                dataset=dataset,
                method=method,
                parameter_name=parameter_name,
                parameter_value=parameter_value,
            )
            loaded, _ = load_backbone(raw_dir, output_dir)
            print(
                f"dataset={dataset} method={method} "
                f"{parameter_name}={parameter_value:g} "
                f"nodes={data.adjacency.shape[0]}->{loaded.adjacency.shape[0]} "
                f"edges={original_edges}->{_count_edges(loaded.adjacency)} "
                f"output={output_dir}"
            )

    return output_dirs


def _backbone_parameters(
    method: str,
    alpha: float | Sequence[float] | None,
    delta: float | Sequence[float] | None,
) -> tuple[str, tuple[tuple[float, str], ...]]:
    if method == "disp_fil":
        if alpha is None:
            raise ValueError("disp_fil requires alpha")
        if delta is not None:
            raise ValueError("disp_fil does not accept delta")
        candidates = _parameter_candidates(alpha, "alpha")
    elif method == "nois_corr":
        if delta is None:
            raise ValueError("nois_corr requires delta")
        if alpha is not None:
            raise ValueError("nois_corr does not accept alpha")
        candidates = _parameter_candidates(delta, "delta")
    else:
        raise ValueError(f"unknown backbone method: {method}")

    parameters = []
    for candidate in candidates:
        candidate_alpha = candidate if method == "disp_fil" else None
        candidate_delta = candidate if method == "nois_corr" else None
        parameter_name, value, directory_name = backbone_parameter(
            method, candidate_alpha, candidate_delta
        )
        parameters.append((value, directory_name))

    values = [value for value, _ in parameters]
    if len(set(values)) != len(values):
        raise ValueError(f"{parameter_name} values cannot contain duplicates")
    return parameter_name, tuple(parameters)


def _parameter_candidates(
    values: float | Sequence[float], parameter_name: str
) -> tuple[float, ...]:
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        candidates = tuple(values)
    else:
        candidates = (values,)
    if not candidates:
        raise ValueError(f"at least one {parameter_name} value is required")
    return candidates


def backbone_parameter(
    method: str, alpha: float | None, delta: float | None
) -> tuple[str, float, str]:
    if method == "disp_fil":
        if alpha is None:
            raise ValueError("disp_fil requires alpha")
        if delta is not None:
            raise ValueError("disp_fil does not accept delta")
        value = float(alpha)
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError("alpha must satisfy 0 < alpha <= 1")
        return "alpha", value, f"a{_format_parameter(value)}"
    if method == "nois_corr":
        if delta is None:
            raise ValueError("nois_corr requires delta")
        if alpha is not None:
            raise ValueError("nois_corr does not accept alpha")
        value = float(delta)
        if not np.isfinite(value) or value < 0:
            raise ValueError("delta must be finite and non-negative")
        return "delta", value, f"d{_format_parameter(value)}"
    raise ValueError(f"unknown backbone method: {method}")


def _format_parameter(value: float) -> str:
    if value == 0:
        value = 0.0
    text = np.format_float_positional(value, unique=True, trim="-")
    if "." not in text:
        return f"{text}.00"
    decimals = len(text.rsplit(".", 1)[1])
    return text + "0" * max(0, 2 - decimals)


def _count_edges(adjacency: np.ndarray) -> int:
    edges = adjacency != 0
    edges = edges.copy()
    np.fill_diagonal(edges, False)
    return int(np.count_nonzero(edges))
