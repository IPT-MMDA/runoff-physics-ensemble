"""Portable Mamba-1 with an explicit differentiable selective scan.

Block equations and delta initialization follow state-spaces/mamba's
mamba_ssm/modules/mamba_simple.py. No custom CUDA extensions are required.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * torch.rsqrt(inputs.square().mean(-1, keepdim=True) + 1e-5) * self.weight


class MambaBlock(nn.Module):
    """Mamba-1 mixer; depthwise convolution sees only current/past tokens."""

    def __init__(self, hidden_dim: int, *, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2) -> None:
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (hidden_dim, d_state, d_conv, expand)):
            raise ValueError("Mamba dimensions must be positive integers")
        self.d_inner = hidden_dim * expand
        self.d_state = d_state
        self.dt_rank = math.ceil(hidden_dim / 16)
        self.in_proj = nn.Linear(hidden_dim, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * math.log(100) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, hidden_dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, z = self.in_proj(inputs).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :inputs.shape[1]].transpose(1, 2))
        dt, b, c = self.x_proj(x).split((self.dt_rank, self.d_state, self.d_state), dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        a = -self.A_log.exp()
        state = x.new_zeros(x.shape[0], self.d_inner, self.d_state)
        outputs = []
        for index in range(x.shape[1]):
            delta = dt[:, index, :, None]
            state = (delta * a).exp() * state + delta * b[:, index, None, :] * x[:, index, :, None]
            outputs.append((state * c[:, index, None, :]).sum(-1))
        y = torch.stack(outputs, dim=1) + self.D * x
        return self.out_proj(y * F.silu(z))


class Mamba(nn.Module):
    """Sequence regressor with pre-normalized residual Mamba-1 blocks.

    ``hidden_d_ff`` controls the regression head, matching the project's
    PINNMamba configuration interface. SSM defaults are state=16, conv=4,
    expansion=2; callers can override these via the Python API.
    """

    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = 16,
                 num_layers: int = 1, hidden_d_ff: int = 64, *, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (in_dim, out_dim, hidden_dim, num_layers, hidden_d_ff)):
            raise ValueError("Mamba dimensions must be positive integers")
        self.linear_emb = nn.Linear(in_dim, hidden_dim)
        self.norms = nn.ModuleList(RMSNorm(hidden_dim) for _ in range(num_layers))
        self.layers = nn.ModuleList(MambaBlock(hidden_dim, d_state=d_state, d_conv=d_conv,
                                               expand=expand) for _ in range(num_layers))
        self.norm = RMSNorm(hidden_dim)
        self.linear_out = nn.Sequential(nn.Linear(hidden_dim, hidden_d_ff), nn.SiLU(),
                                        nn.Linear(hidden_d_ff, out_dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.linear_emb.in_features or inputs.shape[1] < 1:
            raise ValueError(f"Mamba expects [batch, nonempty sequence, {self.linear_emb.in_features}]")
        hidden = self.linear_emb(inputs)
        for norm, layer in zip(self.norms, self.layers):
            hidden = hidden + layer(norm(hidden))
        return self.linear_out(self.norm(hidden))
