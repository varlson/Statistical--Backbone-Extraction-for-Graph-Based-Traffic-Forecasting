"""Data transformations shared by forecasting and backbone workflows."""

from dataclasses import dataclass

import numpy as np

from shared.data.reader import RawData, validate_raw_data


@dataclass(frozen=True, slots=True)
class StandardScaler:
    """Per-feature z-score statistics fitted on training time steps."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Standardize arrays whose last dimension is the feature axis."""

        values = np.asarray(values)
        if values.shape[-1] != self.mean.size:
            raise ValueError("values and normalization features do not match")
        return (values - self.mean) / self.std

    def inverse_transform(
        self, values: np.ndarray, *, feature: int | None = None
    ) -> np.ndarray:
        """Restore all features, or one target feature, to the original scale."""

        values = np.asarray(values)
        if feature is None:
            if values.shape[-1] != self.mean.size:
                raise ValueError("values and normalization features do not match")
            return values * self.std + self.mean

        feature = _validate_feature(feature, self.mean.size)
        if values.shape[-1] != 1:
            raise ValueError("single-feature values must have a final dimension of 1")
        return values * self.std[feature] + self.mean[feature]


@dataclass(frozen=True, slots=True)
class WindowedSplit:
    """Chronological forecasting windows for one temporal split."""

    inputs: np.ndarray
    targets: np.ndarray
    target_timestamps: np.ndarray


@dataclass(frozen=True, slots=True)
class PreparedForecastData:
    """Training, validation and test windows with their train-fitted scaler."""

    train: WindowedSplit
    validation: WindowedSplit
    test: WindowedSplit
    scaler: StandardScaler
    target_feature: int
    train_end: int
    validation_end: int


def select_nodes(data: RawData, node_indices: np.ndarray) -> RawData:
    """Select the same ordered nodes from series, adjacency, and node IDs."""

    node_indices = np.asarray(node_indices)
    if node_indices.ndim != 1:
        raise ValueError("node_indices must be one-dimensional")
    if node_indices.dtype.kind not in "iu":
        raise ValueError("node_indices must contain integers")
    if node_indices.size == 0:
        raise ValueError("node_indices cannot be empty")
    if np.unique(node_indices).size != node_indices.size:
        raise ValueError("node_indices must be unique")

    num_nodes = data.series.shape[1]
    if np.any(node_indices < 0) or np.any(node_indices >= num_nodes):
        raise ValueError(f"node_indices must be between 0 and {num_nodes - 1}")

    if np.array_equal(node_indices, np.arange(num_nodes)):
        return data

    return RawData(
        series=data.series[:, node_indices, :],
        adjacency=data.adjacency[np.ix_(node_indices, node_indices)],
        node_ids=data.node_ids[node_indices],
        timestamps=data.timestamps,
        stored_series_ndim=data.stored_series_ndim,
    )


def prepare_forecast_data(
    data: RawData,
    *,
    history: int,
    horizon: int,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.2,
    target_feature: int = 0,
    add_time_in_day: bool = False,
) -> PreparedForecastData:
    """Standardize a series and create leakage-safe chronological windows.

    Split membership is determined by target timestamps. Validation inputs may
    use training history, and test inputs may use validation history, while all
    targets stay entirely inside their own split.
    """

    validate_raw_data(data)
    history = _validate_positive_integer(history, "history")
    horizon = _validate_positive_integer(horizon, "horizon")
    target_feature = _validate_feature(target_feature, data.series.shape[2])
    if not isinstance(add_time_in_day, bool):
        raise ValueError("add_time_in_day must be a boolean")
    train_end, validation_end = _split_boundaries(
        data.series.shape[0],
        history,
        horizon,
        train_ratio,
        validation_ratio,
        test_ratio,
    )

    scaler = fit_standard_scaler(data.series[:train_end])
    normalized_series = scaler.transform(data.series).astype(np.float32, copy=False)
    if add_time_in_day:
        normalized_series = _append_time_in_day(normalized_series, data.timestamps)

    train = _create_windows(
        normalized_series,
        data.timestamps,
        first_target=history,
        split_end=train_end,
        history=history,
        horizon=horizon,
        target_feature=target_feature,
    )
    validation = _create_windows(
        normalized_series,
        data.timestamps,
        first_target=train_end,
        split_end=validation_end,
        history=history,
        horizon=horizon,
        target_feature=target_feature,
    )
    test = _create_windows(
        normalized_series,
        data.timestamps,
        first_target=validation_end,
        split_end=data.series.shape[0],
        history=history,
        horizon=horizon,
        target_feature=target_feature,
    )
    return PreparedForecastData(
        train=train,
        validation=validation,
        test=test,
        scaler=scaler,
        target_feature=target_feature,
        train_end=train_end,
        validation_end=validation_end,
    )


def fit_standard_scaler(train_series: np.ndarray) -> StandardScaler:
    """Fit one mean and standard deviation per feature."""

    train_series = np.asarray(train_series)
    if train_series.ndim != 3 or 0 in train_series.shape:
        raise ValueError("train_series must have shape [T, N, F]")
    if train_series.dtype.kind not in "iuf" or not np.isfinite(train_series).all():
        raise ValueError("train_series must contain only finite real numbers")

    mean = train_series.mean(axis=(0, 1), dtype=np.float64)
    std = train_series.std(axis=(0, 1), dtype=np.float64)
    if np.any(std == 0):
        raise ValueError("training features must have non-zero standard deviation")
    return StandardScaler(mean=mean, std=std)


def _split_boundaries(
    num_steps: int,
    history: int,
    horizon: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[int, int]:
    ratios = np.asarray((train_ratio, validation_ratio, test_ratio), dtype=np.float64)
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("split ratios must be finite and positive")
    if not np.isclose(ratios.sum(), 1.0):
        raise ValueError("split ratios must sum to 1")

    train_end = int(num_steps * train_ratio)
    validation_end = train_end + int(num_steps * validation_ratio)
    split_lengths = (
        train_end,
        validation_end - train_end,
        num_steps - validation_end,
    )
    if split_lengths[0] < history + horizon:
        raise ValueError("training split is too short for history and horizon")
    if split_lengths[1] < horizon:
        raise ValueError("validation split is too short for the horizon")
    if split_lengths[2] < horizon:
        raise ValueError("test split is too short for the horizon")
    return train_end, validation_end


def _create_windows(
    series: np.ndarray,
    timestamps: np.ndarray,
    *,
    first_target: int,
    split_end: int,
    history: int,
    horizon: int,
    target_feature: int,
) -> WindowedSplit:
    last_target_exclusive = split_end - horizon + 1

    input_windows = np.lib.stride_tricks.sliding_window_view(
        series, window_shape=history, axis=0
    )
    input_windows = np.moveaxis(input_windows, -1, 1)
    target_windows = np.lib.stride_tricks.sliding_window_view(
        series[..., target_feature : target_feature + 1],
        window_shape=horizon,
        axis=0,
    )
    target_windows = np.moveaxis(target_windows, -1, 1)
    timestamp_windows = np.lib.stride_tricks.sliding_window_view(
        timestamps, window_shape=horizon
    )

    return WindowedSplit(
        inputs=input_windows[
            first_target - history : last_target_exclusive - history
        ],
        targets=target_windows[first_target:last_target_exclusive],
        target_timestamps=timestamp_windows[first_target:last_target_exclusive],
    )


def _append_time_in_day(
    series: np.ndarray, timestamps: np.ndarray
) -> np.ndarray:
    if timestamps.dtype.kind != "M":
        raise ValueError("time-in-day features require datetime64 timestamps")
    day_start = timestamps.astype("datetime64[D]")
    time_in_day = (timestamps - day_start) / np.timedelta64(1, "D")
    time_in_day = np.asarray(time_in_day, dtype=np.float32)[:, np.newaxis, np.newaxis]
    time_in_day = np.broadcast_to(
        time_in_day, (series.shape[0], series.shape[1], 1)
    )
    return np.concatenate((series, time_in_day), axis=-1)


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_feature(feature: int, num_features: int) -> int:
    if isinstance(feature, bool) or not isinstance(feature, (int, np.integer)):
        raise ValueError("target_feature must be an integer")
    if not 0 <= int(feature) < num_features:
        raise ValueError(f"target_feature must be between 0 and {num_features - 1}")
    return int(feature)
