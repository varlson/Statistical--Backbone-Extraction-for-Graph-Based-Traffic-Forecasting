"""MTGNN with the predefined graph from Wu et al. (KDD 2020).

Paper: https://arxiv.org/abs/2005.11650
Official code: https://github.com/nnzhan/MTGNN

This module implements the official ``gcn_true=True, buildA_true=False`` path.
The directed adjacency is used by two MixProp branches, one with ``A`` and one
with ``A.T``. Graph learning and node sub-sampling are deliberately outside the
current scope.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DilatedInception(nn.Module):
    """Official four-kernel dilated temporal inception block."""

    KERNELS = (2, 3, 6, 7)

    def __init__(self, input_channels: int, output_channels: int, dilation: int):
        super().__init__()
        input_channels = _positive_integer(input_channels, "input_channels")
        output_channels = _positive_integer(output_channels, "output_channels")
        dilation = _positive_integer(dilation, "dilation")
        if output_channels % len(self.KERNELS) != 0:
            raise ValueError("output_channels must be divisible by 4")
        branch_channels = output_channels // len(self.KERNELS)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(
                input_channels,
                branch_channels,
                kernel_size=(1, kernel),
                dilation=(1, dilation),
            )
            for kernel in self.KERNELS
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        outputs = [convolution(values) for convolution in self.convolutions]
        final_length = outputs[-1].shape[-1]
        outputs = [output[..., -final_length:] for output in outputs]
        return torch.cat(outputs, dim=1)


class MixProp(nn.Module):
    """Official multi-hop propagation with retention of the input signal."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        depth: int,
        dropout: float,
        alpha: float,
    ):
        super().__init__()
        input_channels = _positive_integer(input_channels, "input_channels")
        output_channels = _positive_integer(output_channels, "output_channels")
        self.depth = _positive_integer(depth, "depth")
        self.dropout = _probability(dropout, "dropout", upper_inclusive=False)
        self.alpha = _probability(alpha, "alpha", upper_inclusive=True)
        self.projection = nn.Conv2d(
            (self.depth + 1) * input_channels,
            output_channels,
            kernel_size=(1, 1),
        )

    def propagation_terms(
        self, values: torch.Tensor, adjacency: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Return the exact retained diffusion sequence before projection."""

        _validate_graph_input(values, adjacency)
        identity = torch.eye(
            adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device
        )
        graph = adjacency + identity
        degree = graph.sum(dim=1)
        normalized = graph / degree[:, None]

        propagated = values
        terms = [values]
        for _ in range(self.depth):
            propagated = self.alpha * values + (1.0 - self.alpha) * torch.einsum(
                "bcnt,mn->bcmt", propagated, normalized
            )
            terms.append(propagated)
        return tuple(terms)

    def forward(self, values: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        terms = self.propagation_terms(values, adjacency)
        return self.projection(torch.cat(terms, dim=1))


class NodeLayerNorm(nn.Module):
    """Layer normalization with the node-specific affine terms of MTGNN."""

    def __init__(self, channels: int, nodes: int, length: int):
        super().__init__()
        shape = (
            _positive_integer(channels, "channels"),
            _positive_integer(nodes, "nodes"),
            _positive_integer(length, "length"),
        )
        self.normalized_shape = shape
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if tuple(values.shape[1:]) != self.normalized_shape:
            raise ValueError("layer normalization received an unexpected shape")
        return F.layer_norm(
            values,
            self.normalized_shape,
            self.weight,
            self.bias,
            1e-5,
        )


class MTGNN(nn.Module):
    """Official MTGNN architecture restricted to a predefined directed graph."""

    def __init__(
        self,
        adjacency: np.ndarray | torch.Tensor,
        *,
        input_dim: int = 2,
        history: int = 12,
        horizon: int = 12,
        gcn_depth: int = 2,
        layers: int = 3,
        dropout: float = 0.3,
        dilation_exponential: int = 1,
        conv_channels: int = 32,
        residual_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        propalpha: float = 0.05,
    ):
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.history = _positive_integer(history, "history")
        self.horizon = _positive_integer(horizon, "horizon")
        self.gcn_depth = _positive_integer(gcn_depth, "gcn_depth")
        self.layers = _positive_integer(layers, "layers")
        self.dropout = _probability(dropout, "dropout", upper_inclusive=False)
        self.dilation_exponential = _positive_integer(
            dilation_exponential, "dilation_exponential"
        )
        conv_channels = _positive_integer(conv_channels, "conv_channels")
        if conv_channels % len(DilatedInception.KERNELS) != 0:
            raise ValueError("conv_channels must be divisible by 4")
        residual_channels = _positive_integer(
            residual_channels, "residual_channels"
        )
        skip_channels = _positive_integer(skip_channels, "skip_channels")
        end_channels = _positive_integer(end_channels, "end_channels")
        self.propalpha = _probability(
            propalpha, "propalpha", upper_inclusive=True
        )

        predefined = _predefined_adjacency(adjacency)
        self.num_nodes = predefined.shape[0]
        self.register_buffer("predefined_adjacency", predefined)

        self.receptive_field = _receptive_field(
            self.layers, self.dilation_exponential
        )
        input_length = max(self.history, self.receptive_field)
        self.start_convolution = nn.Conv2d(
            self.input_dim, residual_channels, kernel_size=(1, 1)
        )
        self.initial_skip = nn.Conv2d(
            self.input_dim,
            skip_channels,
            kernel_size=(1, input_length),
        )
        self.final_skip = nn.Conv2d(
            residual_channels,
            skip_channels,
            kernel_size=(1, input_length - self.receptive_field + 1),
        )

        self.filter_convolutions = nn.ModuleList()
        self.gate_convolutions = nn.ModuleList()
        self.skip_convolutions = nn.ModuleList()
        self.forward_propagations = nn.ModuleList()
        self.reverse_propagations = nn.ModuleList()
        self.normalizations = nn.ModuleList()

        dilation = 1
        for layer in range(1, self.layers + 1):
            layer_receptive_field = _receptive_field(
                layer, self.dilation_exponential
            )
            remaining_length = input_length - layer_receptive_field + 1
            self.filter_convolutions.append(
                DilatedInception(residual_channels, conv_channels, dilation)
            )
            self.gate_convolutions.append(
                DilatedInception(residual_channels, conv_channels, dilation)
            )
            self.skip_convolutions.append(
                nn.Conv2d(
                    conv_channels,
                    skip_channels,
                    kernel_size=(1, remaining_length),
                )
            )
            self.forward_propagations.append(
                MixProp(
                    conv_channels,
                    residual_channels,
                    self.gcn_depth,
                    self.dropout,
                    self.propalpha,
                )
            )
            self.reverse_propagations.append(
                MixProp(
                    conv_channels,
                    residual_channels,
                    self.gcn_depth,
                    self.dropout,
                    self.propalpha,
                )
            )
            self.normalizations.append(
                NodeLayerNorm(
                    residual_channels,
                    self.num_nodes,
                    remaining_length,
                )
            )
            dilation *= self.dilation_exponential

        self.end_convolution_1 = nn.Conv2d(
            skip_channels, end_channels, kernel_size=(1, 1)
        )
        self.end_convolution_2 = nn.Conv2d(
            end_channels, self.horizon, kernel_size=(1, 1)
        )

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
        skip = self.initial_skip(
            F.dropout(inputs, self.dropout, training=self.training)
        )
        adjacency = self.predefined_adjacency

        for layer in range(self.layers):
            residual = values
            filtered = torch.tanh(self.filter_convolutions[layer](values))
            gated = torch.sigmoid(self.gate_convolutions[layer](values))
            values = F.dropout(
                filtered * gated, self.dropout, training=self.training
            )
            skip = skip + self.skip_convolutions[layer](values)
            values = self.forward_propagations[layer](values, adjacency) + (
                self.reverse_propagations[layer](values, adjacency.transpose(0, 1))
            )
            values = values + residual[..., -values.shape[-1] :]
            values = self.normalizations[layer](values)

        skip = skip + self.final_skip(values)
        outputs = F.relu(skip)
        outputs = F.relu(self.end_convolution_1(outputs))
        return self.end_convolution_2(outputs)


def _predefined_adjacency(
    adjacency: np.ndarray | torch.Tensor,
) -> torch.Tensor:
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
    if not torch.isfinite(matrix).all():
        raise ValueError("adjacency must contain only finite values")
    if torch.any(matrix < 0):
        raise ValueError("MTGNN propagation requires non-negative weights")
    matrix.fill_diagonal_(0.0)
    return matrix


def _validate_graph_input(values: torch.Tensor, adjacency: torch.Tensor) -> None:
    if values.ndim != 4:
        raise ValueError("values must have shape [B, C, N, T]")
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if adjacency.shape[0] != values.shape[2]:
        raise ValueError("adjacency does not match the node axis")
    if not torch.isfinite(adjacency).all() or torch.any(adjacency < 0):
        raise ValueError("adjacency must contain finite non-negative values")


def _receptive_field(layers: int, dilation_exponential: int) -> int:
    kernel_span = max(DilatedInception.KERNELS) - 1
    if dilation_exponential == 1:
        return layers * kernel_span + 1
    return 1 + kernel_span * (
        dilation_exponential**layers - 1
    ) // (dilation_exponential - 1)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _probability(value: float, name: str, *, upper_inclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    number = float(value)
    upper_valid = number <= 1 if upper_inclusive else number < 1
    if not math.isfinite(number) or number < 0 or not upper_valid:
        bracket = "]" if upper_inclusive else ")"
        raise ValueError(f"{name} must be in [0, 1{bracket}")
    return number
