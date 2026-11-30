"""Minimal DCRNN-specific data preparation."""

from shared.data.data_processor import PreparedForecastData, prepare_forecast_data
from shared.data.reader import RawData


def prepare_dcrnn_data(
    data: RawData,
    *,
    history: int = 12,
    horizon: int = 12,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.2,
    target_feature: int = 0,
) -> PreparedForecastData:
    """Prepare traffic values plus the reference time-in-day input feature."""

    return prepare_forecast_data(
        data,
        history=history,
        horizon=horizon,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        target_feature=target_feature,
        add_time_in_day=True,
    )
