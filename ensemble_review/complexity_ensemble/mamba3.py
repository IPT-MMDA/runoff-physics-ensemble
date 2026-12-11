"""Portable Mamba-3 (SISO or MIMO), using real tensors for complex dynamics.

Equations: Lahoti et al. (ICLR 2026), arXiv:2603.15569, sections 3.1--3.4.
Parameterization checked against state-spaces/mamba modules/mamba3.py and
ops/cute/mamba3/mamba3_step_fn.py (selective_state_update_fused_ref_v2).
This independently implemented sequential reference backend supports autograd
on CPU/CUDA/MPS; it does not reproduce the paper's fused-kernel throughput.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .mamba import RMSNorm
from .mamba2 import Mamba2, delta_bias, positive_dimensions


def rotate_state_features(values: torch.Tensor, angles: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
    """Real representation of complex rotation, leaving nonrotary features fixed.

    values: [batch, time, rank, heads, state]; angles: [batch, time, heads, pairs].
    The official SISO and MIMO kernels use interleaved and split-half pairs,
    respectively. Both are equivalent complex representations under permutation.
    """
    count = angles.shape[-1]
    rotated, fixed = values[..., :2 * count], values[..., 2 * count:]
    if interleaved:
        pairs = rotated.reshape(*rotated.shape[:-1], count, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
    else:
        real, imag = rotated.chunk(2, dim=-1)
    cosine, sine = angles.cos().unsqueeze(2), angles.sin().unsqueeze(2)
    real, imag = real * cosine - imag * sine, real * sine + imag * cosine
    rotated = (torch.stack((real, imag), dim=-1).flatten(-2)
               if interleaved else torch.cat((real, imag), dim=-1))
    return torch.cat((rotated, fixed), dim=-1)


class Mamba3Block(nn.Module):
    """Exponential-trapezoidal recurrence, data-dependent RoPE and normalized B/C."""

    def __init__(self, hidden_dim: int, *, d_state: int = 16, head_dim: int = 8,
                 expand: int = 2, mimo_rank: int = 1, rope_fraction: float = .5) -> None:
        super().__init__()
        positive_dimensions(hidden_dim=hidden_dim, d_state=d_state, head_dim=head_dim,
                            expand=expand, mimo_rank=mimo_rank)
        self.d_inner, self.d_state, self.head_dim = hidden_dim * expand, d_state, head_dim
        if self.d_inner % head_dim:
            raise ValueError("Mamba-3 expanded hidden width must be divisible by head_dim")
        if rope_fraction not in (.5, 1.) or int(d_state * rope_fraction) < 2:
            raise ValueError("Mamba-3 needs at least one rotary pair; use state >= 4 with rope_fraction=0.5")
        self.nheads, self.mimo_rank = self.d_inner // head_dim, mimo_rank
        self.num_angles = int(d_state * rope_fraction) // 2
        projection_size = 2 * self.d_inner + 2 * d_state * mimo_rank + 3 * self.nheads + self.num_angles
        self.in_proj = nn.Linear(hidden_dim, projection_size, bias=False)
        self.dt_bias = delta_bias(self.nheads)
        self.B_norm, self.C_norm = RMSNorm(d_state), RMSNorm(d_state)
        self.B_bias = nn.Parameter(torch.ones(mimo_rank, self.nheads, d_state))
        self.C_bias = nn.Parameter(torch.ones(mimo_rank, self.nheads, d_state))
        if mimo_rank > 1:
            shape = (mimo_rank, self.nheads, head_dim)
            self.mimo_x = nn.Parameter(torch.ones(shape) / mimo_rank)
            self.mimo_z = nn.Parameter(torch.ones(shape))
            self.mimo_o = nn.Parameter(torch.ones(shape) / mimo_rank)
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.out_proj = nn.Linear(self.d_inner, hidden_dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, length, _ = inputs.shape
        rank = self.mimo_rank
        z, x, b, c, raw_dt, raw_a, raw_trap, raw_angles = self.in_proj(inputs).split(
            (self.d_inner, self.d_inner, rank * self.d_state, rank * self.d_state,
             self.nheads, self.nheads, self.nheads, self.num_angles), dim=-1)
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        dt = F.softplus(raw_dt.to(dtype) + self.dt_bias.to(dtype))
        # Positive heavy-tail activation from the reference; A <= -1e-4.
        a = -(raw_a.to(dtype).clamp_min(0)
              + (1 - raw_a.to(dtype).clamp_max(0)).reciprocal()).clamp_min(1e-4)
        alpha = torch.exp(a * dt)
        trap = torch.sigmoid(raw_trap.to(dtype))
        angles = (raw_angles.to(dtype).tanh().unsqueeze(2) * dt.unsqueeze(-1) * math.pi).cumsum(dim=1)
        b = self.B_norm(b.reshape(batch, length, rank, 1, self.d_state)).to(dtype) + self.B_bias.to(dtype)
        c = self.C_norm(c.reshape(batch, length, rank, 1, self.d_state)).to(dtype) + self.C_bias.to(dtype)
        b = rotate_state_features(b, angles, interleaved=rank == 1)
        c = rotate_state_features(c, angles, interleaved=rank == 1)
        x = x.reshape(batch, length, self.nheads, self.head_dim).to(dtype)
        z = z.reshape(batch, length, self.nheads, self.head_dim).to(dtype)
        state = x.new_zeros(batch, self.nheads, self.head_dim, self.d_state)
        previous_injection = torch.zeros_like(state)
        outputs = []
        for t in range(length):
            values = x[:, t, None]
            gates = z[:, t, None]
            if rank > 1:
                values = values * self.mimo_x.to(dtype)
                gates = gates * self.mimo_z.to(dtype)
            injection = torch.einsum("brhp,brhn->bhpn", values, b[:, t])
            state = (alpha[:, t, :, None, None] * state
                     + ((1 - trap[:, t]) * dt[:, t] * alpha[:, t])[:, :, None, None] * previous_injection
                     + (trap[:, t] * dt[:, t])[:, :, None, None] * injection)
            y = torch.einsum("bhpn,brhn->brhp", state, c[:, t]) + self.D[None, None, :, None] * values
            y = y * F.silu(gates)
            if rank > 1:
                y = y * self.mimo_o.to(dtype)
            outputs.append(y.sum(dim=1))
            previous_injection = injection
        y = torch.stack(outputs, dim=1).reshape(batch, length, self.d_inner)
        return self.out_proj(y.to(inputs.dtype))


class Mamba3(Mamba2):
    """Same sequence regression adapter as Mamba-2, with Mamba-3 blocks."""

    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = 16,
                 num_layers: int = 1, hidden_d_ff: int = 64, *, d_state: int = 16,
                 head_dim: int = 8, expand: int = 2, mimo_rank: int = 1) -> None:
        nn.Module.__init__(self)
        self._initialize(in_dim, out_dim, hidden_dim, num_layers, hidden_d_ff,
                         Mamba3Block, dict(d_state=d_state, head_dim=head_dim,
                                          expand=expand, mimo_rank=mimo_rank))
