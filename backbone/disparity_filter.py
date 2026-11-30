"""Directed Disparity Filter by Serrano, Boguñá and Vespignani (2009).

Reference: https://doi.org/10.1073/pnas.0808904106

The directed formulation evaluates outgoing and incoming weight distributions
separately and keeps an edge when either endpoint finds it significant.
Dataset self-loops are excluded from the test and restored for retained nodes.
Removing nodes left without non-self edges is project post-processing.
"""

import numpy as np


def disparity_filter(
    adjacency: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the directed backbone and retained original node indices.

    Positive off-diagonal values are edge weights. For degree ``k > 1``, an
    edge with normalized local weight ``p`` is significant when
    ``(1 - p) ** (k - 1) < alpha``. A sole edge (``k == 1``) is retained.
    """

    adjacency = np.asarray(adjacency)
    _validate(adjacency, alpha)
    alpha = float(alpha)

    num_nodes = adjacency.shape[0]
    edge_mask = adjacency > 0
    edge_mask[np.diag_indices(num_nodes)] = False
    keep = np.zeros_like(edge_mask)

    for source in range(num_nodes):
        targets = np.flatnonzero(edge_mask[source])
        significant = _significant(adjacency[source, targets], alpha)
        keep[source, targets[significant]] = True

    for target in range(num_nodes):
        sources = np.flatnonzero(edge_mask[:, target])
        significant = _significant(adjacency[sources, target], alpha)
        keep[sources[significant], target] = True

    node_indices = np.flatnonzero(keep.any(axis=0) | keep.any(axis=1))
    filtered = np.zeros_like(adjacency)
    filtered[keep] = adjacency[keep]
    diagonal = np.diag_indices(num_nodes)
    filtered[diagonal] = adjacency[diagonal]
    return filtered[np.ix_(node_indices, node_indices)], node_indices


def _significant(weights: np.ndarray, alpha: float) -> np.ndarray:
    degree = weights.size
    if degree == 0:
        return np.zeros(0, dtype=bool)
    if degree == 1:
        return np.ones(1, dtype=bool)

    weights = weights.astype(np.float64, copy=False)
    normalized_weights = weights / weights.sum()
    p_values = np.power(1.0 - normalized_weights, degree - 1)
    return p_values < alpha


def _validate(adjacency: np.ndarray, alpha: float) -> None:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if adjacency.shape[0] == 0:
        raise ValueError("adjacency cannot be empty")
    if adjacency.dtype.kind not in "iuf" or not np.isfinite(adjacency).all():
        raise ValueError("adjacency must contain only finite real numbers")
    if np.any(adjacency < 0):
        raise ValueError("Disparity Filter requires non-negative edge weights")
    if not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError("alpha must be a real number")
    if not np.isfinite(alpha) or not 0 < float(alpha) <= 1:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
