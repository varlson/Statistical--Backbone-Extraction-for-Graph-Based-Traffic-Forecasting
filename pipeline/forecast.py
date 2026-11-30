"""Shared forecasting data loading, training and evaluation."""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from backbone.io import load_backbone
from shared.data.data_processor import (
    PreparedForecastData,
    StandardScaler,
    WindowedSplit,
)
from shared.data.reader import RawData, load_raw_data
from shared.evaluation.metrics import (
    RegressionMetrics,
    huber_loss,
    masked_mae_loss,
    masked_regression_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ForecastDataset(Dataset):
    """PyTorch dataset backed by memory-efficient NumPy window views."""

    def __init__(self, split: WindowedSplit):
        self.split = split

    def __len__(self) -> int:
        return self.split.inputs.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = np.array(self.split.inputs[index], copy=True, order="C")
        targets = np.array(self.split.targets[index], copy=True, order="C")
        return torch.from_numpy(inputs), torch.from_numpy(targets)


@dataclass(frozen=True, slots=True)
class ForecastDataLoaders:
    """Training, validation and test loaders for one graph condition."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader


@dataclass(frozen=True, slots=True)
class FitResult:
    """Loss history and validation selection from a completed fit."""

    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    learning_rates: tuple[float, ...]
    best_epoch: int
    best_validation_loss: float
    batches_seen: int
    stopped_early: bool
    checkpoint_path: Path


@dataclass(frozen=True, slots=True)
class ForecastPredictions:
    """Normalized predictions and targets collected on the CPU."""

    predictions: torch.Tensor
    targets: torch.Tensor


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Original-scale arrays and masked metrics from one data split."""

    predictions: np.ndarray
    targets: np.ndarray
    overall: RegressionMetrics
    by_horizon: tuple[RegressionMetrics, ...]


def load_forecast_data(
    dataset: str,
    *,
    backbone: str | Path | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
) -> RawData:
    """Load an original dataset or one of its saved backbone conditions."""

    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset cannot be empty")
    if Path(dataset).name != dataset:
        raise ValueError("dataset must be a directory name, not a path")

    data_root = Path(data_root)
    raw_dir = data_root / dataset / "raw"
    if backbone is None:
        return load_raw_data(raw_dir)

    backbone = Path(backbone)
    if backbone.is_absolute() or ".." in backbone.parts:
        raise ValueError("backbone must be relative to the dataset backbones directory")
    data, _ = load_backbone(raw_dir, data_root / dataset / "backbones" / backbone)
    return data


def create_dataloaders(
    prepared: PreparedForecastData,
    *,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> ForecastDataLoaders:
    """Create seeded training and chronological evaluation DataLoaders."""

    batch_size = _validate_integer(batch_size, "batch_size", minimum=1)
    seed = _validate_integer(seed, "seed", minimum=0)
    num_workers = _validate_integer(num_workers, "num_workers", minimum=0)
    if not isinstance(pin_memory, bool):
        raise ValueError("pin_memory must be a boolean")

    generator = torch.Generator()
    generator.manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
    }
    return ForecastDataLoaders(
        train=DataLoader(
            ForecastDataset(prepared.train),
            shuffle=True,
            generator=generator,
            **common,
        ),
        validation=DataLoader(
            ForecastDataset(prepared.validation), shuffle=False, **common
        ),
        test=DataLoader(ForecastDataset(prepared.test), shuffle=False, **common),
    )


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: StandardScaler,
    *,
    target_feature: int,
    batches_seen: int = 0,
    max_grad_norm: float | None = 5.0,
    null_value: float = 0.0,
    curriculum_step_size: int | None = None,
    training_loss: str = "masked_mae",
    huber_rho: float = 1.0,
    polynomial_schedule: tuple[float, float, int, int] | None = None,
) -> tuple[float, int]:
    """Train one epoch and return its mean loss and updated batch count."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a PyTorch optimizer")
    batches_seen = _validate_integer(batches_seen, "batches_seen", minimum=0)
    if max_grad_norm is not None:
        max_grad_norm = _validate_positive_number(max_grad_norm, "max_grad_norm")
    curriculum_step_size = _optional_positive_integer(
        curriculum_step_size, "curriculum_step_size"
    )
    training_loss = _validate_training_loss(training_loss)
    huber_rho = _validate_positive_number(huber_rho, "huber_rho")
    device = _model_device(model)

    model.train()
    total_loss = 0.0
    total_examples = 0
    for inputs, targets in data_loader:
        if polynomial_schedule is not None:
            base_rate, power, warmup_updates, total_updates = polynomial_schedule
            current_rate = _polynomial_learning_rate(
                batches_seen + 1,
                base_rate=base_rate,
                power=power,
                warmup_updates=warmup_updates,
                total_updates=total_updates,
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_rate
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs, targets, batches_seen=batches_seen)
        loss_targets = targets
        if curriculum_step_size is not None:
            active_horizon = min(
                targets.shape[1],
                1 + (batches_seen + 1) // curriculum_step_size,
            )
            predictions = predictions[:, :active_horizon]
            loss_targets = targets[:, :active_horizon]
        if training_loss == "mse":
            loss = torch.mean((predictions - loss_targets) ** 2)
        elif training_loss == "huber":
            loss = huber_loss(
                predictions,
                loss_targets,
                scaler,
                target_feature=target_feature,
                rho=huber_rho,
            )
        else:
            loss = masked_mae_loss(
                predictions,
                loss_targets,
                scaler,
                target_feature=target_feature,
                null_value=null_value,
            )
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        batch_size = inputs.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_examples += batch_size
        batches_seen += 1

    if total_examples == 0:
        raise ValueError("training data_loader cannot be empty")
    return total_loss / total_examples, batches_seen


def validate_one_epoch(
    model: torch.nn.Module,
    data_loader: DataLoader,
    scaler: StandardScaler,
    *,
    target_feature: int,
    null_value: float = 0.0,
    node_indices: tuple[int, ...] | None = None,
) -> float:
    """Evaluate one epoch autoregressively without updating the model."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module")
    device = _model_device(model)

    model.eval()
    total_loss = 0.0
    total_examples = 0
    with torch.inference_mode():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            predictions = model(inputs)
            selected = _node_indices(node_indices, predictions.shape[2])
            if selected is not None:
                index = torch.as_tensor(selected, device=device)
                predictions = predictions.index_select(2, index)
                targets = targets.index_select(2, index)
            loss = masked_mae_loss(
                predictions,
                targets,
                scaler,
                target_feature=target_feature,
                null_value=null_value,
            )
            batch_size = inputs.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    if total_examples == 0:
        raise ValueError("validation data_loader cannot be empty")
    return total_loss / total_examples


def fit(
    model: torch.nn.Module,
    data_loaders: ForecastDataLoaders,
    scaler: StandardScaler,
    *,
    target_feature: int,
    checkpoint_path: str | Path,
    epochs: int = 100,
    learning_rate: float = 0.01,
    adam_epsilon: float = 0.001,
    weight_decay: float = 0.0,
    learning_rate_steps: tuple[int, ...] = (20, 30, 40, 50),
    learning_rate_decay: float = 0.1,
    min_learning_rate: float = 2e-6,
    patience: int | None = 50,
    max_grad_norm: float | None = 5.0,
    null_value: float = 0.0,
    batches_seen: int = 0,
    progress: bool = True,
    validation_node_indices: tuple[int, ...] | None = None,
    curriculum_step_size: int | None = None,
    training_loss: str = "masked_mae",
    huber_rho: float = 1.0,
    polynomial_learning_rate_power: float | None = None,
    warmup_epochs: int = 0,
) -> FitResult:
    """Fit a model, persist its best checkpoint, and restore that state.

    When ``progress`` is enabled, one compact line is printed after each epoch.
    """

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module")
    if not isinstance(data_loaders, ForecastDataLoaders):
        raise TypeError("data_loaders must be ForecastDataLoaders")
    epochs = _validate_integer(epochs, "epochs", minimum=1)
    learning_rate = _validate_positive_number(learning_rate, "learning_rate")
    adam_epsilon = _validate_positive_number(adam_epsilon, "adam_epsilon")
    weight_decay = _validate_nonnegative_number(weight_decay, "weight_decay")
    learning_rate_steps = _validate_learning_rate_steps(learning_rate_steps)
    learning_rate_decay = _validate_positive_number(
        learning_rate_decay, "learning_rate_decay"
    )
    if learning_rate_decay > 1:
        raise ValueError("learning_rate_decay must be less than or equal to 1")
    min_learning_rate = _validate_nonnegative_number(
        min_learning_rate, "min_learning_rate"
    )
    if min_learning_rate > learning_rate:
        raise ValueError("min_learning_rate cannot exceed learning_rate")
    if patience is not None:
        patience = _validate_integer(patience, "patience", minimum=0)
    curriculum_step_size = _optional_positive_integer(
        curriculum_step_size, "curriculum_step_size"
    )
    if max_grad_norm is not None:
        max_grad_norm = _validate_positive_number(max_grad_norm, "max_grad_norm")
    training_loss = _validate_training_loss(training_loss)
    huber_rho = _validate_positive_number(huber_rho, "huber_rho")
    warmup_epochs = _validate_integer(warmup_epochs, "warmup_epochs", minimum=0)
    if polynomial_learning_rate_power is not None:
        polynomial_learning_rate_power = _validate_positive_number(
            polynomial_learning_rate_power,
            "polynomial_learning_rate_power",
        )
        if learning_rate_steps:
            raise ValueError(
                "learning_rate_steps must be empty with a polynomial schedule"
            )
        if warmup_epochs >= epochs:
            raise ValueError("warmup_epochs must be less than epochs")
        if batches_seen != 0:
            raise ValueError("a polynomial schedule requires batches_seen=0")
    elif warmup_epochs != 0:
        raise ValueError("warmup_epochs requires a polynomial schedule")
    batches_seen = _validate_integer(batches_seen, "batches_seen", minimum=0)
    if not isinstance(progress, bool):
        raise ValueError("progress must be a boolean")
    checkpoint_path = _prepare_checkpoint_path(checkpoint_path)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        eps=adam_epsilon,
        weight_decay=weight_decay,
    )
    train_losses = []
    validation_losses = []
    learning_rates = []
    best_validation_loss = math.inf
    best_epoch = 0
    wait = 0
    stopped_early = False
    polynomial_schedule = None
    if polynomial_learning_rate_power is not None:
        updates_per_epoch = len(data_loaders.train)
        polynomial_schedule = (
            learning_rate,
            polynomial_learning_rate_power,
            warmup_epochs * updates_per_epoch,
            epochs * updates_per_epoch,
        )

    for epoch_index in range(epochs):
        epoch_started_at = time.perf_counter()
        epoch = epoch_index + 1
        if polynomial_schedule is None:
            decay_count = sum(epoch_index >= step for step in learning_rate_steps)
            current_learning_rate = max(
                min_learning_rate,
                learning_rate * learning_rate_decay**decay_count,
            )
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = current_learning_rate

        train_loss, batches_seen = train_one_epoch(
            model,
            data_loaders.train,
            optimizer,
            scaler,
            target_feature=target_feature,
            batches_seen=batches_seen,
            max_grad_norm=max_grad_norm,
            null_value=null_value,
            curriculum_step_size=curriculum_step_size,
            training_loss=training_loss,
            huber_rho=huber_rho,
            polynomial_schedule=polynomial_schedule,
        )
        current_learning_rate = optimizer.param_groups[0]["lr"]
        validation_loss = validate_one_epoch(
            model,
            data_loaders.validation,
            scaler,
            target_feature=target_feature,
            null_value=null_value,
            node_indices=validation_node_indices,
        )
        if not math.isfinite(train_loss) or not math.isfinite(validation_loss):
            raise FloatingPointError("training and validation losses must be finite")

        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        learning_rates.append(current_learning_rate)
        improved = validation_loss <= best_validation_loss
        should_stop = False
        if improved:
            best_validation_loss = validation_loss
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "batches_seen": batches_seen,
                    "learning_rate": current_learning_rate,
                },
                checkpoint_path,
            )
        else:
            wait += 1
            if patience is not None and wait > patience:
                stopped_early = True
                should_stop = True

        if progress:
            elapsed = time.perf_counter() - epoch_started_at
            print(
                f"epoch {epoch:03d}/{epochs:03d}"
                f" | train_{training_loss.replace('masked_', '')}="
                f"{train_loss:.4f}"
                f" | val_mae={validation_loss:.4f}"
                f" | lr={current_learning_rate:.6f}"
                f" | best={'yes' if improved else 'no'}"
                f" | {elapsed:.1f}s",
                flush=True,
            )
        if should_stop:
            if progress:
                print(
                    f"early-stop | epoch={epoch} | best_epoch={best_epoch}"
                    f" | best_val_mae={best_validation_loss:.4f}",
                    flush=True,
                )
            break

    checkpoint = torch.load(
        checkpoint_path,
        map_location=_model_device(model),
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return FitResult(
        train_losses=tuple(train_losses),
        validation_losses=tuple(validation_losses),
        learning_rates=tuple(learning_rates),
        best_epoch=best_epoch,
        best_validation_loss=best_validation_loss,
        batches_seen=batches_seen,
        stopped_early=stopped_early,
        checkpoint_path=checkpoint_path,
    )


def predict(
    model: torch.nn.Module,
    data_loader: DataLoader,
) -> ForecastPredictions:
    """Collect autoregressive predictions and targets in DataLoader order."""

    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a PyTorch module")
    device = _model_device(model)
    collected_predictions = []
    collected_targets = []

    model.eval()
    with torch.inference_mode():
        for inputs, targets in data_loader:
            inputs = inputs.to(device)
            predictions = model(inputs)
            if not isinstance(predictions, torch.Tensor):
                raise TypeError("model predictions must be PyTorch tensors")
            if predictions.shape != targets.shape:
                raise ValueError("model predictions and targets must have the same shape")
            collected_predictions.append(predictions.cpu())
            collected_targets.append(targets.cpu())

    if not collected_predictions:
        raise ValueError("prediction data_loader cannot be empty")
    return ForecastPredictions(
        predictions=torch.cat(collected_predictions, dim=0),
        targets=torch.cat(collected_targets, dim=0),
    )


def evaluate(
    model: torch.nn.Module,
    data_loader: DataLoader,
    scaler: StandardScaler,
    *,
    target_feature: int,
    null_value: float = 0.0,
    node_indices: tuple[int, ...] | None = None,
) -> EvaluationResult:
    """Predict and calculate original-scale metrics overall and by horizon."""

    if not isinstance(scaler, StandardScaler):
        raise TypeError("scaler must be a StandardScaler")
    if isinstance(null_value, bool):
        raise ValueError("null_value must be a real number or NaN")
    try:
        null_value = float(null_value)
    except (TypeError, ValueError) as error:
        raise ValueError("null_value must be a real number or NaN") from error
    if math.isinf(null_value):
        raise ValueError("null_value must be finite or NaN")

    normalized = predict(model, data_loader)
    if normalized.predictions.ndim != 4:
        raise ValueError("predictions and targets must have shape [S, H, N, 1]")
    normalized_predictions = normalized.predictions.numpy()
    normalized_targets = normalized.targets.numpy()
    selected = _node_indices(node_indices, normalized_predictions.shape[2])
    if selected is not None:
        normalized_predictions = normalized_predictions[:, :, selected, :]
        normalized_targets = normalized_targets[:, :, selected, :]
    predictions = scaler.inverse_transform(
        normalized_predictions,
        feature=target_feature,
    ).astype(np.float32)
    targets = scaler.inverse_transform(
        normalized_targets,
        feature=target_feature,
    ).astype(np.float32)

    if math.isnan(null_value):
        missing_targets = np.isnan(normalized_targets)
    else:
        normalized_null = np.asarray(
            (null_value - scaler.mean[target_feature]) / scaler.std[target_feature],
            dtype=normalized_targets.dtype,
        )
        missing_targets = normalized_targets == normalized_null
    targets[missing_targets] = null_value

    overall = masked_regression_metrics(
        predictions,
        targets,
        null_value=null_value,
    )
    by_horizon = tuple(
        masked_regression_metrics(
            predictions[:, horizon],
            targets[:, horizon],
            null_value=null_value,
        )
        for horizon in range(predictions.shape[1])
    )
    return EvaluationResult(
        predictions=predictions,
        targets=targets,
        overall=overall,
        by_horizon=by_horizon,
    )


def _validate_integer(value: int, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    return int(value)


def _node_indices(
    value: tuple[int, ...] | None, num_nodes: int
) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, tuple) or not value:
        raise ValueError("node_indices must be a non-empty tuple")
    indices = tuple(
        _validate_integer(index, "node_indices", minimum=0) for index in value
    )
    if len(set(indices)) != len(indices):
        raise ValueError("node_indices cannot contain duplicates")
    if max(indices) >= num_nodes:
        raise ValueError("node_indices are outside the model node axis")
    return indices


def _validate_positive_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _validate_nonnegative_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def _optional_positive_integer(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    return _validate_integer(value, name, minimum=1)


def _validate_learning_rate_steps(steps: tuple[int, ...]) -> tuple[int, ...]:
    if not isinstance(steps, tuple):
        raise ValueError("learning_rate_steps must be a tuple of increasing integers")
    validated = tuple(
        _validate_integer(step, "learning_rate_steps", minimum=1) for step in steps
    )
    if any(current >= following for current, following in zip(validated, validated[1:])):
        raise ValueError("learning_rate_steps must be strictly increasing")
    return validated


def _validate_training_loss(value: str) -> str:
    if not isinstance(value, str) or value not in {
        "masked_mae",
        "huber",
        "mse",
    }:
        raise ValueError(
            "training_loss must be 'masked_mae', 'huber' or 'mse'"
        )
    return value


def _polynomial_learning_rate(
    update: int,
    *,
    base_rate: float,
    power: float,
    warmup_updates: int,
    total_updates: int,
) -> float:
    """Decay a rate polynomially after an optional linear warmup."""

    if total_updates <= warmup_updates or update < 1:
        raise ValueError("polynomial schedule updates are inconsistent")
    if warmup_updates and update <= warmup_updates:
        return base_rate * update / warmup_updates
    progress = (update - warmup_updates) / (total_updates - warmup_updates)
    return base_rate * max(0.0, 1.0 - progress) ** power


def _prepare_checkpoint_path(checkpoint_path: str | Path) -> Path:
    if not isinstance(checkpoint_path, (str, Path)):
        raise TypeError("checkpoint_path must be a path")
    if isinstance(checkpoint_path, str) and not checkpoint_path.strip():
        raise ValueError("checkpoint_path cannot be empty")
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists() and checkpoint_path.is_dir():
        raise ValueError("checkpoint_path must be a file path")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return checkpoint_path


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model must have at least one trainable parameter") from error
