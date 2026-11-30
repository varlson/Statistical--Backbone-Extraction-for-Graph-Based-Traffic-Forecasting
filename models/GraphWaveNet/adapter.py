"""Minimal translation between shared tensors and Graph WaveNet."""

import torch
from torch import nn

from models.GraphWaveNet.model import GraphWaveNet
from shared.data.data_processor import PreparedForecastData, prepare_forecast_data
from shared.data.reader import RawData


def prepare_graph_wavenet_data(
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


class GraphWaveNetForecastAdapter(nn.Module):
    """Expose Graph WaveNet through the shared ``[B, L, N, F]`` contract."""

    def __init__(self, model: GraphWaveNet):
        super().__init__()
        if not isinstance(model, GraphWaveNet):
            raise TypeError("model must be a GraphWaveNet")
        self.model = model

    def forward(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        batches_seen: int | None = None,
    ) -> torch.Tensor:
        del labels, batches_seen
        if inputs.ndim != 4:
            raise ValueError("inputs must have shape [B, L, N, F]")
        return self.model(inputs.permute(0, 3, 2, 1).contiguous())
