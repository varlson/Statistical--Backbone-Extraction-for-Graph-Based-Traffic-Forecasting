"""Noise-Corrected backbone by Coscia and Neffke (2017).

Reference: https://doi.org/10.1109/ICDE.2017.100
Reference code: https://www.michelecoscia.com/?page_id=287

The calculation follows the authors' Bayesian score and variance equations.
Dataset self-loops are excluded from the model and restored for retained nodes.
Removing nodes left without non-self edges is project post-processing.
"""

import numpy as np


def noise_corrected(
    adjacency: np.ndarray, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return edges whose NC score exceeds ``delta`` standard deviations."""

    adjacency = np.asarray(adjacency)
    _validate(adjacency, delta)
    delta = float(delta)

    num_nodes = adjacency.shape[0]
    edge_mask = adjacency > 0
    edge_mask[np.diag_indices(num_nodes)] = False
    sources, targets = np.nonzero(edge_mask)
    if sources.size == 0:
        return np.empty((0, 0), dtype=adjacency.dtype), np.empty(0, dtype=np.int64)

    weights = adjacency[sources, targets].astype(np.float64, copy=False)
    edge_weights = np.where(edge_mask, adjacency, 0.0)
    outgoing_strength = edge_weights.sum(axis=1, dtype=np.float64)
    incoming_strength = edge_weights.sum(axis=0, dtype=np.float64)
    total_weight = weights.sum()
    if total_weight <= 1:
        raise ValueError("Noise-Corrected requires total off-diagonal weight greater than 1")

    source_strength = outgoing_strength[sources]
    target_strength = incoming_strength[targets]
    marginal_product = source_strength * target_strength

    mean_prior_probability = marginal_product / total_weight**2
    kappa = total_weight / marginal_product
    score = (kappa * weights - 1) / (kappa * weights + 1)

    variance_prior_probability = (
        marginal_product
        * (total_weight - source_strength)
        * (total_weight - target_strength)
        / (total_weight**4 * (total_weight - 1))
    )
    if np.any(variance_prior_probability <= 0):
        raise ValueError("Noise-Corrected prior variance is undefined for these marginals")

    alpha_prior = (
        mean_prior_probability**2
        * (1 - mean_prior_probability)
        / variance_prior_probability
        - mean_prior_probability
    )
    beta_prior = (
        mean_prior_probability
        * (1 - mean_prior_probability**2)
        / variance_prior_probability
        - (1 - mean_prior_probability)
    )
    alpha_posterior = alpha_prior + weights
    beta_posterior = total_weight - weights + beta_prior
    expected_probability = alpha_posterior / (alpha_posterior + beta_posterior)
    variance_weight = (
        expected_probability * (1 - expected_probability) * total_weight
    )

    derivative_kappa = (
        1 / marginal_product
        - total_weight
        * (source_strength + target_strength)
        / marginal_product**2
    )
    variance_score = variance_weight * (
        2
        * (kappa + weights * derivative_kappa)
        / (kappa * weights + 1) ** 2
    ) ** 2
    standard_deviation = np.sqrt(variance_score)
    significant = score - delta * standard_deviation > 0

    keep = np.zeros_like(edge_mask)
    keep[sources[significant], targets[significant]] = True
    node_indices = np.flatnonzero(keep.any(axis=0) | keep.any(axis=1))

    filtered = np.zeros_like(adjacency)
    filtered[keep] = adjacency[keep]
    diagonal = np.diag_indices(num_nodes)
    filtered[diagonal] = adjacency[diagonal]
    return filtered[np.ix_(node_indices, node_indices)], node_indices


def _validate(adjacency: np.ndarray, delta: float) -> None:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if adjacency.shape[0] == 0:
        raise ValueError("adjacency cannot be empty")
    if adjacency.dtype.kind not in "iuf" or not np.isfinite(adjacency).all():
        raise ValueError("adjacency must contain only finite real numbers")
    if np.any(adjacency < 0):
        raise ValueError("Noise-Corrected requires non-negative edge weights")
    if not isinstance(delta, (int, float, np.integer, np.floating)):
        raise ValueError("delta must be a real number")
    if not np.isfinite(delta) or float(delta) < 0:
        raise ValueError("delta must be finite and non-negative")
