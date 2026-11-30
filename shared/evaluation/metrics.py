"""Forecast losses and metrics."""

import math
import operator
from dataclasses import dataclass

import numpy as np
import torch

from shared.data.data_processor import StandardScaler


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    """Masked forecasting metrics in the scale supplied by the caller."""

    mae: float
    rmse: float
    mape: float


def masked_mae(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    null_value: float = 0.0,
) -> torch.Tensor:
    """Return the MAE after excluding targets equal to ``null_value``.

    The mask normalization follows the official DCRNN implementation. If a
    batch has no valid target, its differentiable loss is zero.
    """

    _validate_tensors(predictions, targets)
    null_value = _validate_null_value(null_value)

    if math.isnan(null_value):
        valid_targets = ~torch.isnan(targets)
    else:
        valid_targets = targets != null_value
    return _mean_absolute_error(predictions, targets, valid_targets)


def masked_mae_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    scaler: StandardScaler,
    *,
    target_feature: int,
    null_value: float = 0.0,
) -> torch.Tensor:
    """Compute masked MAE after restoring the target's original scale."""

    _validate_tensors(predictions, targets)
    if not isinstance(scaler, StandardScaler):
        raise TypeError("scaler must be a StandardScaler")
    if isinstance(target_feature, bool):
        raise ValueError("target_feature must be an integer")
    try:
        target_feature = operator.index(target_feature)
    except TypeError as error:
        raise ValueError("target_feature must be an integer") from error
    if target_feature < 0 or target_feature >= scaler.mean.size:
        raise ValueError(
            f"target_feature must be between 0 and {scaler.mean.size - 1}"
        )
    if predictions.shape[-1] != 1:
        raise ValueError("predictions and targets must have one target feature")

    null_value = _validate_null_value(null_value)
    original_mean = float(scaler.mean[target_feature])
    original_std = float(scaler.std[target_feature])
    mean = predictions.new_tensor(original_mean)
    std = predictions.new_tensor(original_std)
    original_predictions = predictions * std + mean
    original_targets = targets * std + mean

    if math.isnan(null_value):
        valid_targets = ~torch.isnan(targets)
    else:
        normalized_null = targets.new_tensor(
            (null_value - original_mean) / original_std
        )
        valid_targets = targets != normalized_null
    return _mean_absolute_error(
        original_predictions,
        original_targets,
        valid_targets,
    )


def huber_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    scaler: StandardScaler,
    *,
    target_feature: int,
    rho: float = 1.0,
) -> torch.Tensor:
    """Return Huber loss in the original data scale."""

    _validate_tensors(predictions, targets)
    if not isinstance(scaler, StandardScaler):
        raise TypeError("scaler must be a StandardScaler")
    if isinstance(target_feature, bool):
        raise ValueError("target_feature must be an integer")
    try:
        target_feature = operator.index(target_feature)
    except TypeError as error:
        raise ValueError("target_feature must be an integer") from error
    if target_feature < 0 or target_feature >= scaler.mean.size:
        raise ValueError(
            f"target_feature must be between 0 and {scaler.mean.size - 1}"
        )
    if predictions.shape[-1] != 1:
        raise ValueError("predictions and targets must have one target feature")
    if isinstance(rho, bool) or not isinstance(rho, (int, float)):
        raise ValueError("rho must be a positive finite number")
    rho = float(rho)
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a positive finite number")

    mean = predictions.new_tensor(float(scaler.mean[target_feature]))
    std = predictions.new_tensor(float(scaler.std[target_feature]))
    errors = torch.abs((predictions * std + mean) - (targets * std + mean))
    quadratic = 0.5 * errors.square() / rho
    linear = errors - 0.5 * rho
    return torch.where(errors > rho, linear, quadratic).mean()


def masked_regression_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    *,
    null_value: float = 0.0,
) -> RegressionMetrics:
    """Return official DCRNN MAE, RMSE and MAPE for NumPy arrays.

    MAPE is returned as a ratio, so ``0.10`` represents ten percent.
    """

    predictions, targets = _validate_arrays(predictions, targets)
    null_value = _validate_null_value(null_value)
    if math.isnan(null_value):
        mask = ~np.isnan(targets)
    else:
        mask = targets != null_value

    mask = mask.astype(np.float32)
    if mask.mean() == 0:
        return RegressionMetrics(mae=0.0, rmse=0.0, mape=0.0)
    mask /= mask.mean()

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        errors = predictions - targets
        absolute_errors = np.abs(errors).astype(np.float32)
        squared_errors = np.square(errors).astype(np.float32)
        percentage_errors = np.abs(errors.astype(np.float32) / targets)

        mae = np.mean(np.nan_to_num(absolute_errors * mask, nan=0.0))
        mse = np.mean(np.nan_to_num(squared_errors * mask, nan=0.0))
        mape = np.mean(np.nan_to_num(percentage_errors * mask, nan=0.0))
    return RegressionMetrics(
        mae=float(mae),
        rmse=float(np.sqrt(mse)),
        mape=float(mape),
    )


def _mean_absolute_error(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid_targets: torch.Tensor,
) -> torch.Tensor:
    mask = valid_targets.to(dtype=targets.dtype)
    mask = mask / mask.mean()
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)

    errors = torch.abs(predictions - targets) * mask
    errors = torch.where(torch.isnan(errors), torch.zeros_like(errors), errors)
    return errors.mean()


def _validate_tensors(
    predictions: torch.Tensor, targets: torch.Tensor
) -> None:
    if not isinstance(predictions, torch.Tensor) or not isinstance(
        targets, torch.Tensor
    ):
        raise TypeError("predictions and targets must be PyTorch tensors")
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    if predictions.numel() == 0:
        raise ValueError("predictions and targets cannot be empty")
    if not predictions.is_floating_point() or not targets.is_floating_point():
        raise ValueError("predictions and targets must be floating-point tensors")
    if predictions.device != targets.device:
        raise ValueError("predictions and targets must use the same device")


def _validate_arrays(
    predictions: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    if predictions.size == 0:
        raise ValueError("predictions and targets cannot be empty")
    if predictions.dtype.kind not in "iuf" or targets.dtype.kind not in "iuf":
        raise ValueError("predictions and targets must contain real numbers")
    return predictions, targets


def _validate_null_value(null_value: float) -> float:
    if isinstance(null_value, bool):
        raise ValueError("null_value must be a real number or NaN")
    try:
        null_value = float(null_value)
    except (TypeError, ValueError) as error:
        raise ValueError("null_value must be a real number or NaN") from error
    if math.isinf(null_value):
        raise ValueError("null_value must be finite or NaN")
    return null_value
