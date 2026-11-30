"""PyTorch DCRNN following Li et al. (ICLR 2018).

Paper: https://arxiv.org/abs/1707.01926
Official code: https://github.com/liyaguang/DCRNN

"""

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn


def directed_random_walk_supports(
    adjacency: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return official forward and reverse transposed random-walk supports."""

    if isinstance(adjacency, torch.Tensor):
        matrix = adjacency.detach().to(dtype=torch.float32)
    else:
        adjacency = np.asarray(adjacency)
        if adjacency.dtype.kind not in "iuf":
            raise ValueError("adjacency must contain real numbers")
        matrix = torch.as_tensor(adjacency, dtype=torch.float32)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if matrix.shape[0] == 0:
        raise ValueError("adjacency cannot be empty")
    if not torch.isfinite(matrix).all():
        raise ValueError("adjacency must contain only finite values")
    if torch.any(matrix < 0):
        raise ValueError("DCRNN random walks require non-negative weights")

    forward = _random_walk(matrix).transpose(0, 1).contiguous()
    reverse = _random_walk(matrix.transpose(0, 1)).transpose(0, 1).contiguous()
    return forward, reverse


def diffusion_features(
    values: torch.Tensor,
    supports: Sequence[torch.Tensor],
    max_diffusion_step: int,
) -> torch.Tensor:
    """Build the official ordered diffusion basis for `[B, N, C]` values."""

    if values.ndim != 3:
        raise ValueError("values must have shape [B, N, C]")
    max_diffusion_step = _positive_integer(
        max_diffusion_step, "max_diffusion_step", allow_zero=True
    )

    terms = [values]
    for support in supports:
        if support.shape != (values.shape[1], values.shape[1]):
            raise ValueError("support shape does not match the number of nodes")
        x0 = values
        if max_diffusion_step == 0:
            continue
        x1 = torch.einsum("nm,bmc->bnc", support, x0)
        terms.append(x1)
        for _ in range(2, max_diffusion_step + 1):
            x2 = 2 * torch.einsum("nm,bmc->bnc", support, x1) - x0
            terms.append(x2)
            x0, x1 = x1, x2

    stacked = torch.stack(terms, dim=-1)
    return stacked.reshape(values.shape[0], values.shape[1], -1)


class DiffusionGraphConv(nn.Module):
    """Learned projection of the directed diffusion basis."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        num_supports: int,
        max_diffusion_step: int,
        bias_start: float,
    ):
        super().__init__()
        input_dim = _positive_integer(input_dim, "input_dim")
        output_dim = _positive_integer(output_dim, "output_dim")
        self.num_supports = _positive_integer(num_supports, "num_supports")
        self.max_diffusion_step = _positive_integer(
            max_diffusion_step, "max_diffusion_step", allow_zero=True
        )
        num_terms = 1 + self.num_supports * self.max_diffusion_step
        self.linear = nn.Linear(input_dim * num_terms, output_dim)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.constant_(self.linear.bias, bias_start)

    def forward(
        self, values: torch.Tensor, supports: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        if len(supports) != self.num_supports:
            raise ValueError(f"expected {self.num_supports} diffusion supports")
        return self.linear(
            diffusion_features(values, supports, self.max_diffusion_step)
        )


class DCGRUCell(nn.Module):
    """GRU whose gates and candidate use directed diffusion convolution."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        num_supports: int = 2,
        max_diffusion_step: int = 2,
    ):
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.hidden_dim = _positive_integer(hidden_dim, "hidden_dim")
        combined_dim = self.input_dim + self.hidden_dim
        self.gates = DiffusionGraphConv(
            combined_dim,
            2 * self.hidden_dim,
            num_supports=num_supports,
            max_diffusion_step=max_diffusion_step,
            bias_start=1.0,
        )
        self.candidate = DiffusionGraphConv(
            combined_dim,
            self.hidden_dim,
            num_supports=num_supports,
            max_diffusion_step=max_diffusion_step,
            bias_start=0.0,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        state: torch.Tensor,
        supports: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_dim:
            raise ValueError("DCGRU inputs have an invalid shape")
        expected_state = (*inputs.shape[:2], self.hidden_dim)
        if state.shape != expected_state:
            raise ValueError(f"DCGRU state must have shape {expected_state}")

        reset, update = torch.chunk(
            torch.sigmoid(self.gates(torch.cat((inputs, state), dim=-1), supports)),
            2,
            dim=-1,
        )
        candidate = torch.tanh(
            self.candidate(torch.cat((inputs, reset * state), dim=-1), supports)
        )
        return update * state + (1 - update) * candidate


class DCRNN(nn.Module):
    """Multi-layer sequence-to-sequence DCRNN."""

    def __init__(
        self,
        adjacency: np.ndarray | torch.Tensor,
        *,
        input_dim: int = 2,
        hidden_dim: int = 64,
        output_dim: int = 1,
        horizon: int = 12,
        num_layers: int = 2,
        max_diffusion_step: int = 2,
        cl_decay_steps: int = 2000,
        use_curriculum_learning: bool = True,
    ):
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.hidden_dim = _positive_integer(hidden_dim, "hidden_dim")
        self.output_dim = _positive_integer(output_dim, "output_dim")
        self.horizon = _positive_integer(horizon, "horizon")
        self.num_layers = _positive_integer(num_layers, "num_layers")
        self.max_diffusion_step = _positive_integer(
            max_diffusion_step, "max_diffusion_step", allow_zero=True
        )
        self.cl_decay_steps = _positive_integer(cl_decay_steps, "cl_decay_steps")
        if not isinstance(use_curriculum_learning, bool):
            raise ValueError("use_curriculum_learning must be a boolean")
        self.use_curriculum_learning = use_curriculum_learning

        forward, reverse = directed_random_walk_supports(adjacency)
        self.num_nodes = forward.shape[0]
        self.register_buffer("forward_support", forward)
        self.register_buffer("reverse_support", reverse)

        self.encoder_cells = nn.ModuleList(
            [
                DCGRUCell(
                    self.input_dim if layer == 0 else self.hidden_dim,
                    self.hidden_dim,
                    max_diffusion_step=self.max_diffusion_step,
                )
                for layer in range(self.num_layers)
            ]
        )
        self.decoder_cells = nn.ModuleList(
            [
                DCGRUCell(
                    self.output_dim if layer == 0 else self.hidden_dim,
                    self.hidden_dim,
                    max_diffusion_step=self.max_diffusion_step,
                )
                for layer in range(self.num_layers)
            ]
        )
        self.output_projection = nn.Linear(
            self.hidden_dim, self.output_dim, bias=False
        )
        nn.init.xavier_uniform_(self.output_projection.weight)

    @property
    def supports(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_support, self.reverse_support

    def forward(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        batches_seen: int | None = None,
    ) -> torch.Tensor:
        """Predict `[B, horizon, N, output_dim]` from `[B, L, N, input_dim]`."""

        self._validate_inputs(inputs, labels, batches_seen)
        batch_size = inputs.shape[0]
        states = [
            inputs.new_zeros(batch_size, self.num_nodes, self.hidden_dim)
            for _ in range(self.num_layers)
        ]

        for step in range(inputs.shape[1]):
            layer_input = inputs[:, step]
            for layer, cell in enumerate(self.encoder_cells):
                states[layer] = cell(layer_input, states[layer], self.supports)
                layer_input = states[layer]

        decoder_input = inputs.new_zeros(
            batch_size, self.num_nodes, self.output_dim
        )
        outputs = []
        for step in range(self.horizon):
            layer_input = decoder_input
            for layer, cell in enumerate(self.decoder_cells):
                states[layer] = cell(layer_input, states[layer], self.supports)
                layer_input = states[layer]
            prediction = self.output_projection(layer_input)
            outputs.append(prediction)

            decoder_input = prediction
            if self.training and step < self.horizon - 1:
                if not self.use_curriculum_learning:
                    decoder_input = labels[:, step]
                elif torch.rand((), device=inputs.device) < self.sampling_threshold(
                    batches_seen, self.cl_decay_steps
                ):
                    decoder_input = labels[:, step]

        return torch.stack(outputs, dim=1)

    @staticmethod
    def sampling_threshold(batches_seen: int, decay_steps: int) -> float:
        batches_seen = _positive_integer(
            batches_seen, "batches_seen", allow_zero=True
        )
        decay_steps = _positive_integer(decay_steps, "decay_steps")
        inverse_exp = math.exp(-batches_seen / decay_steps)
        return decay_steps * inverse_exp / (decay_steps * inverse_exp + 1)

    def _validate_inputs(
        self,
        inputs: torch.Tensor,
        labels: torch.Tensor | None,
        batches_seen: int | None,
    ) -> None:
        if inputs.ndim != 4:
            raise ValueError("inputs must have shape [B, L, N, F]")
        if inputs.shape[1] == 0:
            raise ValueError("inputs must contain at least one history step")
        if inputs.shape[2:] != (self.num_nodes, self.input_dim):
            raise ValueError("inputs do not match the model nodes and input_dim")
        if self.training:
            expected = (
                inputs.shape[0],
                self.horizon,
                self.num_nodes,
                self.output_dim,
            )
            if labels is None or labels.shape != expected:
                raise ValueError(f"training labels must have shape {expected}")
            if self.use_curriculum_learning and batches_seen is None:
                raise ValueError("batches_seen is required for curriculum learning")


def _random_walk(adjacency: torch.Tensor) -> torch.Tensor:
    degree = adjacency.sum(dim=1)
    inverse_degree = torch.zeros_like(degree)
    nonzero = degree > 0
    inverse_degree[nonzero] = degree[nonzero].reciprocal()
    return inverse_degree[:, None] * adjacency


def _positive_integer(value: int, name: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    return int(value)
