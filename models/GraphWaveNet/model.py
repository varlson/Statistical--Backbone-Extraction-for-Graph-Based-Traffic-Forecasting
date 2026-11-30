"""Graph WaveNet with the predefined graph from Wu et al. (IJCAI 2019).

Paper: https://arxiv.org/abs/1906.00121
Official code: https://github.com/nnzhan/Graph-WaveNet

This module implements the official ``gcn_bool=True, addaptadj=False`` path.
The directed graph is represented by the two ``doubletransition`` supports:
the row-normalized adjacency and the row-normalized transposed adjacency.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GraphConvolution(nn.Module):
    """Graph WaveNet diffusion followed by the official 1x1 projection."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        support_count: int,
        order: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        input_channels = _positive_integer(input_channels, "input_channels")
        output_channels = _positive_integer(output_channels, "output_channels")
        support_count = _positive_integer(support_count, "support_count")
        self.order = _positive_integer(order, "order")
        self.dropout = _probability(dropout, "dropout")
        channels = (support_count * self.order + 1) * input_channels
        self.projection = nn.Conv2d(channels, output_channels, kernel_size=(1, 1))

    def diffusion_terms(
        self,
        values: torch.Tensor,
        supports: tuple[torch.Tensor, ...] | list[torch.Tensor],
    ) -> tuple[torch.Tensor, ...]:
        """Return ``X, AX, A²X, ...`` for every support before projection."""

        if values.ndim != 4:
            raise ValueError("values must have shape [B, C, N, T]")
        if not isinstance(supports, (tuple, list)) or not supports:
            raise ValueError("supports must be a non-empty tuple or list")

        terms = [values]
        for support in supports:
            _validate_support(support, values.shape[2])
            propagated = _node_convolution(values, support)
            terms.append(propagated)
            for _ in range(2, self.order + 1):
                propagated = _node_convolution(propagated, support)
                terms.append(propagated)
        return tuple(terms)

    def forward(
        self,
        values: torch.Tensor,
        supports: tuple[torch.Tensor, ...] | list[torch.Tensor],
    ) -> torch.Tensor:
        terms = self.diffusion_terms(values, supports)
        expected_channels = self.projection.in_channels
        if sum(term.shape[1] for term in terms) != expected_channels:
            raise ValueError("support count does not match the configured graph convolution")
        output = self.projection(torch.cat(terms, dim=1))
        return F.dropout(output, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """Official Graph WaveNet restricted to a predefined directed graph."""

    def __init__(
        self,
        adjacency: np.ndarray | torch.Tensor,
        *,
        input_dim: int = 2,
        history: int = 12,
        horizon: int = 12,
        hidden_dim: int = 32,
        blocks: int = 4,
        layers: int = 2,
        kernel_size: int = 2,
        diffusion_order: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.history = _positive_integer(history, "history")
        self.horizon = _positive_integer(horizon, "horizon")
        hidden_dim = _positive_integer(hidden_dim, "hidden_dim")
        self.blocks = _positive_integer(blocks, "blocks")
        self.layers = _positive_integer(layers, "layers")
        self.kernel_size = _positive_integer(kernel_size, "kernel_size")
        self.diffusion_order = _positive_integer(
            diffusion_order, "diffusion_order"
        )
        self.dropout = _probability(dropout, "dropout")

        forward_support, reverse_support = directed_supports(adjacency)
        self.num_nodes = forward_support.shape[0]
        self.register_buffer("forward_support", forward_support)
        self.register_buffer("reverse_support", reverse_support)

        residual_channels = hidden_dim
        dilation_channels = hidden_dim
        skip_channels = hidden_dim * 8
        end_channels = hidden_dim * 16

        self.start_convolution = nn.Conv2d(
            self.input_dim, residual_channels, kernel_size=(1, 1)
        )
        self.filter_convolutions = nn.ModuleList()
        self.gate_convolutions = nn.ModuleList()
        self.skip_convolutions = nn.ModuleList()
        self.graph_convolutions = nn.ModuleList()
        self.normalizations = nn.ModuleList()

        self.receptive_field = 1
        for _ in range(self.blocks):
            dilation = 1
            for _ in range(self.layers):
                self.filter_convolutions.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, self.kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.gate_convolutions.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels,
                        kernel_size=(1, self.kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.skip_convolutions.append(
                    nn.Conv2d(
                        dilation_channels, skip_channels, kernel_size=(1, 1)
                    )
                )
                self.graph_convolutions.append(
                    GraphConvolution(
                        dilation_channels,
                        residual_channels,
                        support_count=2,
                        order=self.diffusion_order,
                        dropout=self.dropout,
                    )
                )
                self.normalizations.append(nn.BatchNorm2d(residual_channels))
                self.receptive_field += (self.kernel_size - 1) * dilation
                dilation *= 2

        self.end_convolution_1 = nn.Conv2d(
            skip_channels, end_channels, kernel_size=(1, 1)
        )
        self.end_convolution_2 = nn.Conv2d(
            end_channels, self.horizon, kernel_size=(1, 1)
        )

    @property
    def supports(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the two predefined directed supports."""

        return self.forward_support, self.reverse_support

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predict ``[B, horizon, N, 1]`` from ``[B, F, N, history]``."""

        if inputs.ndim != 4:
            raise ValueError("inputs must have shape [B, F, N, history]")
        if inputs.shape[1] != self.input_dim or inputs.shape[2] != self.num_nodes:
            raise ValueError("inputs do not match the model input_dim and nodes")
        if inputs.shape[3] != self.history:
            raise ValueError(f"inputs must contain exactly {self.history} history steps")
        if inputs.shape[3] < self.receptive_field:
            inputs = F.pad(inputs, (self.receptive_field - inputs.shape[3], 0, 0, 0))

        values = self.start_convolution(inputs)
        skip: torch.Tensor | None = None
        for layer in range(self.blocks * self.layers):
            residual = values
            filtered = torch.tanh(self.filter_convolutions[layer](values))
            gated = torch.sigmoid(self.gate_convolutions[layer](values))
            values = F.dropout(
                filtered * gated, self.dropout, training=self.training
            )

            layer_skip = self.skip_convolutions[layer](values)
            if skip is not None:
                skip = skip[..., -layer_skip.shape[-1] :]
            skip = layer_skip if skip is None else skip + layer_skip

            values = self.graph_convolutions[layer](values, self.supports)
            values = values + residual[..., -values.shape[-1] :]
            values = self.normalizations[layer](values)

        if skip is None:  # construction requires at least one layer
            raise RuntimeError("GraphWaveNet has no temporal layers")
        output = F.relu(skip)
        output = F.relu(self.end_convolution_1(output))
        output = self.end_convolution_2(output)
        return output[..., -1:]


def directed_supports(
    adjacency: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the official ``doubletransition`` supports without symmetrizing."""

    matrix = _adjacency_tensor(adjacency)
    return _asymmetric_transition(matrix), _asymmetric_transition(matrix.T)


def _asymmetric_transition(matrix: torch.Tensor) -> torch.Tensor:
    degree = matrix.sum(dim=1)
    inverse_degree = torch.zeros_like(degree)
    nonzero = degree != 0
    inverse_degree[nonzero] = degree[nonzero].reciprocal()
    return inverse_degree[:, None] * matrix


def _node_convolution(values: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bcnt,nm->bcmt", values, support)


def _adjacency_tensor(adjacency: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(adjacency, torch.Tensor):
        matrix = adjacency.detach().to(dtype=torch.float32).clone()
    else:
        array = np.asarray(adjacency)
        if array.dtype.kind not in "iuf":
            raise ValueError("adjacency must contain real numbers")
        matrix = torch.as_tensor(array, dtype=torch.float32).clone()
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if matrix.shape[0] == 0:
        raise ValueError("adjacency cannot be empty")
    if not torch.isfinite(matrix).all() or torch.any(matrix < 0):
        raise ValueError("adjacency must contain finite non-negative values")
    return matrix


def _validate_support(support: torch.Tensor, num_nodes: int) -> None:
    if not isinstance(support, torch.Tensor):
        raise ValueError("each support must be a tensor")
    if support.ndim != 2 or support.shape != (num_nodes, num_nodes):
        raise ValueError("each support must match the node axis")
    if not torch.isfinite(support).all():
        raise ValueError("supports must contain only finite values")


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _probability(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be in [0, 1)")
    number = float(value)
    if not np.isfinite(number) or number < 0 or number >= 1:
        raise ValueError(f"{name} must be in [0, 1)")
    return number
