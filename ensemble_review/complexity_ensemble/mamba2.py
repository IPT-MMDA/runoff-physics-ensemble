"""Portable Mamba-2 regressor with the SSD recurrence evaluated sequentially.

Equations/parameterization: Dao & Gu (ICML 2024), arXiv:2405.21060;
reference: state-spaces/mamba, modules/mamba2_simple.py. This independently
implemented PyTorch backend has no fused kernels or inference cache. Compact
defaults (state=16, head dimension=8) suit this project's small regressors.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .mamba import RMSNorm


def positive_dimensions(**dimensions: int) -> None:
    for name, value in dimensions.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def delta_bias(heads: int) -> nn.Parameter:
    delta = torch.exp(torch.rand(heads) * math.log(100) + math.log(.001))
    return nn.Parameter(delta + torch.log(-torch.expm1(-delta)))


class Mamba2Block(nn.Module):
    """One-group Mamba-2: scalar decay per head, shared input-dependent B/C."""

    def __init__(self, hidden_dim: int, *, d_state: int = 16, head_dim: int = 8,
                 d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        positive_dimensions(hidden_dim=hidden_dim, d_state=d_state, head_dim=head_dim,
                            d_conv=d_conv, expand=expand)
        self.d_inner, self.d_state, self.head_dim = hidden_dim * expand, d_state, head_dim
        if self.d_inner % head_dim:
            raise ValueError("Mamba-2 expanded hidden width must be divisible by head_dim")
        self.nheads = self.d_inner // head_dim
        self.in_proj = nn.Linear(hidden_dim, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        channels = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(channels, channels, d_conv, groups=channels, padding=d_conv - 1)
        self.dt_bias = delta_bias(self.nheads)
        self.A_log = nn.Parameter(torch.empty(self.nheads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, hidden_dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, length, _ = inputs.shape
        z, xbc, raw_dt = self.in_proj(inputs).split(
            (self.d_inner, self.d_inner + 2 * self.d_state, self.nheads), dim=-1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :length].transpose(1, 2))
        x, b, c = xbc.split((self.d_inner, self.d_state, self.d_state), dim=-1)
        dtype = torch.float64 if inputs.dtype == torch.float64 else torch.float32
        x = x.reshape(batch, length, self.nheads, self.head_dim).to(dtype)
        b, c = b.to(dtype), c.to(dtype)
        dt = F.softplus(raw_dt.to(dtype) + self.dt_bias.to(dtype))
        decay = torch.exp(-self.A_log.to(dtype).exp() * dt)
        state = x.new_zeros(batch, self.nheads, self.head_dim, self.d_state)
        outputs = []
        for t in range(length):
            state = (decay[:, t, :, None, None] * state
                     + dt[:, t, :, None, None] * x[:, t, :, :, None] * b[:, t, None, None, :])
            outputs.append((state * c[:, t, None, None, :]).sum(-1) + self.D[:, None] * x[:, t])
        y = torch.stack(outputs, dim=1).reshape(batch, length, self.d_inner).to(z.dtype)
        # Mamba2Simple uses norm_before_gate=False: gate first, then normalize.
        return self.out_proj(self.norm(y * F.silu(z)))


class Mamba2(nn.Module):
    """Pre-normalized residual blocks and the same regression head as Mamba-1."""

    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = 16,
                 num_layers: int = 1, hidden_d_ff: int = 64, *, d_state: int = 16,
                 head_dim: int = 8, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        self._initialize(in_dim, out_dim, hidden_dim, num_layers, hidden_d_ff,
                         Mamba2Block, dict(d_state=d_state, head_dim=head_dim, d_conv=d_conv, expand=expand))

    def _initialize(self, in_dim, out_dim, hidden_dim, num_layers, hidden_d_ff, block_type, block_kwargs):
        positive_dimensions(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim,
                            num_layers=num_layers, hidden_d_ff=hidden_d_ff)
        self.linear_emb = nn.Linear(in_dim, hidden_dim)
        self.norms = nn.ModuleList(RMSNorm(hidden_dim) for _ in range(num_layers))
        self.layers = nn.ModuleList(block_type(hidden_dim, **block_kwargs) for _ in range(num_layers))
        self.norm = RMSNorm(hidden_dim)
        self.linear_out = nn.Sequential(nn.Linear(hidden_dim, hidden_d_ff), nn.SiLU(),
                                        nn.Linear(hidden_d_ff, out_dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.linear_emb.in_features or inputs.shape[1] < 1:
            raise ValueError(f"{type(self).__name__} expects [batch, nonempty sequence, {self.linear_emb.in_features}]")
        hidden = self.linear_emb(inputs)
        for norm, layer in zip(self.norms, self.layers):
            hidden = hidden + layer(norm(hidden))
        return self.linear_out(self.norm(hidden))
