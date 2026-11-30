"""Graph primitives for the recent-component ASTGCN-r.

Paper: https://doi.org/10.1609/aaai.v33i01.3301922
Official PyTorch code: https://github.com/guoshnBJTU/ASTGCN-2019-pytorch

"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def binary_directed_adjacency(
    adjacency: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Return the finite, non-negative graph as a loop-free binary matrix."""

    array, device = _adjacency_array(adjacency)
    support = array > 0
    np.fill_diagonal(support, False)
    return torch.as_tensor(support, dtype=torch.float32, device=device)


def scaled_laplacian(
    adjacency: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Build ``2(D-A)/lambda_max - I`` for the directed binary graph.

    As in the official implementation, ``D`` contains row degrees and
    ``lambda_max`` is the eigenvalue with largest real part. NumPy's dense
    eigensolver replaces SciPy's sparse solver because the current graphs have
    at most 325 nodes and the calculation occurs once when a model is built.
    """

    array, device = _adjacency_array(adjacency)
    support = (array > 0).astype(np.float64, copy=False)
    np.fill_diagonal(support, 0.0)
    degree = support.sum(axis=1)
    laplacian = np.diag(degree) - support
    eigenvalues = np.linalg.eigvals(laplacian)
    largest_real = float(np.max(eigenvalues.real))
    if not np.isfinite(largest_real) or largest_real <= 0:
        raise ValueError(
            "scaled Laplacian requires a graph with a positive finite eigenvalue"
        )
    scaled = 2.0 * laplacian / largest_real - np.eye(
        support.shape[0], dtype=np.float64
    )
    if not np.isfinite(scaled).all():
        raise ValueError("scaled Laplacian must contain only finite values")
    return torch.as_tensor(scaled, dtype=torch.float32, device=device)


def chebyshev_polynomials(
    scaled_laplacian_matrix: np.ndarray | torch.Tensor,
    order: int,
) -> tuple[torch.Tensor, ...]:
    """Return ``T0`` through ``T(order-1)`` by the reference recurrence."""

    order = _positive_integer(order, "order")
    matrix = _square_matrix_tensor(
        scaled_laplacian_matrix,
        name="scaled_laplacian_matrix",
    )
    polynomials = [
        torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    ]
    if order == 1:
        return tuple(polynomials)
    polynomials.append(matrix)
    for _ in range(2, order):
        polynomials.append(
            2.0 * matrix @ polynomials[-1] - polynomials[-2]
        )
    return tuple(polynomials)


def directed_chebyshev_supports(
    adjacency: np.ndarray | torch.Tensor,
    order: int = 3,
) -> tuple[torch.Tensor, ...]:
    """Build the fixed directed supports consumed by ASTGCN-r."""

    return chebyshev_polynomials(scaled_laplacian(adjacency), order)


class SpatialAttention(nn.Module):
    """Official ASTGCN spatial attention for inputs shaped ``[B, N, F, T]``."""

    def __init__(self, input_channels: int, num_nodes: int, time_steps: int):
        super().__init__()
        self.input_channels = _positive_integer(
            input_channels, "input_channels"
        )
        self.num_nodes = _positive_integer(num_nodes, "num_nodes")
        self.time_steps = _positive_integer(time_steps, "time_steps")

        self.time_weights = nn.Parameter(torch.empty(self.time_steps))
        self.feature_time_weights = nn.Parameter(
            torch.empty(self.input_channels, self.time_steps)
        )
        self.feature_weights = nn.Parameter(torch.empty(self.input_channels))
        self.bias = nn.Parameter(
            torch.empty(1, self.num_nodes, self.num_nodes)
        )
        self.projection = nn.Parameter(
            torch.empty(self.num_nodes, self.num_nodes)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use the vector/matrix initialization published by the authors."""

        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return spatial scores ``[B, N, N]``, normalized on axis 1."""

        self._validate_input(values)
        left = (values @ self.time_weights) @ self.feature_time_weights
        right = (self.feature_weights @ values).transpose(-1, -2)
        scores = self.projection @ torch.sigmoid(left @ right + self.bias)
        return F.softmax(scores, dim=1)

    def _validate_input(self, values: torch.Tensor) -> None:
        if not isinstance(values, torch.Tensor) or values.ndim != 4:
            raise ValueError("values must have shape [B, N, F, T]")
        if values.shape[1:] != (
            self.num_nodes,
            self.input_channels,
            self.time_steps,
        ):
            raise ValueError(
                "values do not match the configured nodes, features and time"
            )


class TemporalAttention(nn.Module):
    """Official ASTGCN temporal attention for inputs shaped ``[B, N, F, T]``."""

    def __init__(self, input_channels: int, num_nodes: int, time_steps: int):
        super().__init__()
        self.input_channels = _positive_integer(
            input_channels, "input_channels"
        )
        self.num_nodes = _positive_integer(num_nodes, "num_nodes")
        self.time_steps = _positive_integer(time_steps, "time_steps")

        self.node_weights = nn.Parameter(torch.empty(self.num_nodes))
        self.feature_node_weights = nn.Parameter(
            torch.empty(self.input_channels, self.num_nodes)
        )
        self.feature_weights = nn.Parameter(torch.empty(self.input_channels))
        self.bias = nn.Parameter(
            torch.empty(1, self.time_steps, self.time_steps)
        )
        self.projection = nn.Parameter(
            torch.empty(self.time_steps, self.time_steps)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use the vector/matrix initialization published by the authors."""

        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Return temporal scores ``[B, T, T]``, normalized on axis 1."""

        self._validate_input(values)
        transposed = values.permute(0, 3, 2, 1)
        left = (transposed @ self.node_weights) @ self.feature_node_weights
        right = self.feature_weights @ values
        scores = self.projection @ torch.sigmoid(left @ right + self.bias)
        return F.softmax(scores, dim=1)

    def _validate_input(self, values: torch.Tensor) -> None:
        if not isinstance(values, torch.Tensor) or values.ndim != 4:
            raise ValueError("values must have shape [B, N, F, T]")
        if values.shape[1:] != (
            self.num_nodes,
            self.input_channels,
            self.time_steps,
        ):
            raise ValueError(
                "values do not match the configured nodes, features and time"
            )


class ChebyshevAttentionConvolution(nn.Module):
    """Chebyshev graph convolution reweighted by spatial attention."""

    def __init__(
        self,
        supports: tuple[torch.Tensor, ...],
        input_channels: int,
        output_channels: int,
    ):
        super().__init__()
        if not isinstance(supports, tuple) or not supports:
            raise ValueError("supports must be a non-empty tuple")
        matrices = tuple(
            _square_matrix_tensor(support, name="support")
            for support in supports
        )
        num_nodes = matrices[0].shape[0]
        if any(matrix.shape != (num_nodes, num_nodes) for matrix in matrices):
            raise ValueError("all supports must have the same shape")

        self.input_channels = _positive_integer(
            input_channels, "input_channels"
        )
        self.output_channels = _positive_integer(
            output_channels, "output_channels"
        )
        self.num_nodes = num_nodes
        self.order = len(matrices)
        self.register_buffer("supports", torch.stack(matrices))
        self.weights = nn.ParameterList(
            nn.Parameter(
                torch.empty(self.input_channels, self.output_channels)
            )
            for _ in matrices
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)

    def forward(
        self,
        values: torch.Tensor,
        spatial_attention: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``[B, N, F_out, T]`` using source-to-target messages."""

        if not isinstance(values, torch.Tensor) or values.ndim != 4:
            raise ValueError("values must have shape [B, N, F, T]")
        if values.shape[1] != self.num_nodes:
            raise ValueError("values do not match the configured nodes")
        if values.shape[2] != self.input_channels:
            raise ValueError("values do not match the configured input channels")
        if (
            not isinstance(spatial_attention, torch.Tensor)
            or spatial_attention.shape
            != (values.shape[0], self.num_nodes, self.num_nodes)
        ):
            raise ValueError("spatial_attention must have shape [B, N, N]")

        output = values.new_zeros(
            values.shape[0],
            self.num_nodes,
            self.output_channels,
            values.shape[3],
        )
        for support, weight in zip(self.supports, self.weights):
            attended_support = support * spatial_attention
            propagated = torch.einsum(
                "bij,bift->bjft", attended_support, values
            )
            output = output + torch.einsum(
                "bnft,fo->bnot", propagated, weight
            )
        return F.relu(output)


class ASTGCNBlock(nn.Module):
    """One spatial-attention, Chebyshev and temporal-convolution block."""

    def __init__(
        self,
        supports: tuple[torch.Tensor, ...],
        *,
        input_channels: int,
        time_steps: int,
        spatial_channels: int = 64,
        temporal_channels: int = 64,
    ):
        super().__init__()
        self.input_channels = _positive_integer(
            input_channels, "input_channels"
        )
        self.time_steps = _positive_integer(time_steps, "time_steps")
        self.spatial_channels = _positive_integer(
            spatial_channels, "spatial_channels"
        )
        self.temporal_channels = _positive_integer(
            temporal_channels, "temporal_channels"
        )

        graph_convolution = ChebyshevAttentionConvolution(
            supports,
            self.input_channels,
            self.spatial_channels,
        )
        self.num_nodes = graph_convolution.num_nodes
        self.temporal_attention = TemporalAttention(
            self.input_channels,
            self.num_nodes,
            self.time_steps,
        )
        self.spatial_attention = SpatialAttention(
            self.input_channels,
            self.num_nodes,
            self.time_steps,
        )
        self.graph_convolution = graph_convolution
        self.temporal_convolution = nn.Conv2d(
            self.spatial_channels,
            self.temporal_channels,
            kernel_size=(1, 3),
            padding=(0, 1),
        )
        self.residual_convolution = nn.Conv2d(
            self.input_channels,
            self.temporal_channels,
            kernel_size=(1, 1),
        )
        self.normalization = nn.LayerNorm(self.temporal_channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Preserve time and return ``[B, N, temporal_channels, T]``."""

        if not isinstance(values, torch.Tensor) or values.ndim != 4:
            raise ValueError("values must have shape [B, N, F, T]")
        if values.shape[1:] != (
            self.num_nodes,
            self.input_channels,
            self.time_steps,
        ):
            raise ValueError("values do not match the configured block shape")

        temporal_scores = self.temporal_attention(values)
        adjusted = (
            values.reshape(values.shape[0], -1, self.time_steps)
            @ temporal_scores
        ).reshape_as(values)
        spatial_scores = self.spatial_attention(adjusted)
        spatial_output = self.graph_convolution(values, spatial_scores)
        temporal_output = self.temporal_convolution(
            spatial_output.permute(0, 2, 1, 3)
        )
        residual = self.residual_convolution(values.permute(0, 2, 1, 3))
        output = F.relu(residual + temporal_output).permute(0, 3, 2, 1)
        return self.normalization(output).permute(0, 2, 3, 1)


class ASTGCN(nn.Module):
    """Recent-component ASTGCN-r with a fixed directed binary graph."""

    def __init__(
        self,
        adjacency: np.ndarray | torch.Tensor,
        *,
        input_dim: int = 1,
        history: int = 12,
        horizon: int = 12,
        blocks: int = 2,
        chebyshev_order: int = 3,
        spatial_channels: int = 64,
        temporal_channels: int = 64,
    ):
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.history = _positive_integer(history, "history")
        self.horizon = _positive_integer(horizon, "horizon")
        self.block_count = _positive_integer(blocks, "blocks")
        self.chebyshev_order = _positive_integer(
            chebyshev_order, "chebyshev_order"
        )
        self.spatial_channels = _positive_integer(
            spatial_channels, "spatial_channels"
        )
        self.temporal_channels = _positive_integer(
            temporal_channels, "temporal_channels"
        )

        supports = directed_chebyshev_supports(
            adjacency,
            self.chebyshev_order,
        )
        self.num_nodes = supports[0].shape[0]
        layers = [
            ASTGCNBlock(
                supports,
                input_channels=self.input_dim,
                time_steps=self.history,
                spatial_channels=self.spatial_channels,
                temporal_channels=self.temporal_channels,
            )
        ]
        layers.extend(
            ASTGCNBlock(
                supports,
                input_channels=self.temporal_channels,
                time_steps=self.history,
                spatial_channels=self.spatial_channels,
                temporal_channels=self.temporal_channels,
            )
            for _ in range(1, self.block_count)
        )
        self.blocks = nn.ModuleList(layers)
        self.final_convolution = nn.Conv2d(
            self.history,
            self.horizon,
            kernel_size=(1, self.temporal_channels),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Apply the initialization used by the official model builder."""

        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.uniform_(parameter)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predict ``[B, N, horizon]`` from ``[B, N, F, history]``."""

        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4:
            raise ValueError("inputs must have shape [B, N, F, history]")
        if inputs.shape[1:] != (
            self.num_nodes,
            self.input_dim,
            self.history,
        ):
            raise ValueError("inputs do not match the configured model shape")

        values = inputs
        for block in self.blocks:
            values = block(values)
        output = self.final_convolution(values.permute(0, 3, 1, 2))
        return output.squeeze(-1).permute(0, 2, 1)


def _adjacency_array(
    adjacency: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, torch.device]:
    if not isinstance(adjacency, (np.ndarray, torch.Tensor)):
        raise TypeError("adjacency must be a NumPy array or PyTorch tensor")
    device = (
        adjacency.device
        if isinstance(adjacency, torch.Tensor)
        else torch.device("cpu")
    )
    if isinstance(adjacency, torch.Tensor):
        array = adjacency.detach().cpu().numpy()
    else:
        array = np.asarray(adjacency)
    if array.dtype.kind not in "iuf":
        raise ValueError("adjacency must contain real numbers")
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if array.shape[0] == 0:
        raise ValueError("adjacency cannot be empty")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all() or np.any(array < 0):
        raise ValueError("adjacency must contain finite non-negative values")
    return array, device


def _square_matrix_tensor(
    matrix: np.ndarray | torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    if not isinstance(matrix, (np.ndarray, torch.Tensor)):
        raise TypeError(f"{name} must be a NumPy array or PyTorch tensor")
    if isinstance(matrix, torch.Tensor):
        if matrix.is_complex():
            raise ValueError(f"{name} must contain real numbers")
        tensor = matrix.detach().to(dtype=torch.float32).clone()
    else:
        array = np.asarray(matrix)
        if array.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain real numbers")
        tensor = torch.as_tensor(array, dtype=torch.float32).clone()
    if tensor.ndim != 2 or tensor.shape[0] != tensor.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
