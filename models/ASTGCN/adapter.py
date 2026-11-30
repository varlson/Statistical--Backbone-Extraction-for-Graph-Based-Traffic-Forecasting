"""Minimal translation between shared forecasting tensors and ASTGCN-r."""

import torch
from torch import nn

from models.ASTGCN.model import ASTGCN
from shared.data.data_processor import (
    PreparedForecastData,
    WindowedSplit,
    prepare_forecast_data,
)
from shared.data.reader import RawData


def prepare_astgcn_data(
    data: RawData,
    *,
    history: int = 12,
    horizon: int = 12,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.2,
    target_feature: int = 0,
) -> PreparedForecastData:
    """Prepare only the normalized target feature used by ASTGCN-r."""

    prepared = prepare_forecast_data(
        data,
        history=history,
        horizon=horizon,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        target_feature=target_feature,
        add_time_in_day=False,
    )
    return PreparedForecastData(
        train=_select_input_feature(prepared.train, target_feature),
        validation=_select_input_feature(
            prepared.validation, target_feature
        ),
        test=_select_input_feature(prepared.test, target_feature),
        scaler=prepared.scaler,
        target_feature=prepared.target_feature,
        train_end=prepared.train_end,
        validation_end=prepared.validation_end,
    )


class ASTGCNForecastAdapter(nn.Module):
    """Expose ASTGCN-r through the shared ``[B, L, N, F]`` contract."""

    def __init__(self, model: ASTGCN):
        super().__init__()
        if not isinstance(model, ASTGCN):
            raise TypeError("model must be an ASTGCN")
        self.model = model

    def forward(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        batches_seen: int | None = None,
    ) -> torch.Tensor:
        del labels, batches_seen
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            raise ValueError("inputs must have shape [B, L, N, F]")
        output = self.model(inputs.permute(0, 2, 3, 1).contiguous())
        return output.permute(0, 2, 1).unsqueeze(-1)


def _select_input_feature(
    split: WindowedSplit,
    feature: int,
) -> WindowedSplit:
    return WindowedSplit(
        inputs=split.inputs[..., feature : feature + 1],
        targets=split.targets,
        target_timestamps=split.target_timestamps,
    )
