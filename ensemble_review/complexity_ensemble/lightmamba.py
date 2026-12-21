"""LightMamba adapted to the pipeline's sequence-to-one regression contract.

Jia et al., Hydrology Research (2024), doi:10.2166/nh.2024.063 describe
window normalization and parallel Mamba paths over disjoint hidden channels,
followed by an MLP that mixes those channels. This is a paper-based adaptation,
not the authors' implementation or a reproduction of their 10.2K experiment.
"""
from __future__ import annotations

import torch
from torch import nn

from .mamba import MambaBlock, RMSNorm


class MultiPathMamba(nn.Module):
    """Normalize and scan each hidden-channel group independently (Algorithm 2)."""

    def __init__(self, hidden_dim: int, *, num_paths: int = 2, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        if (type(hidden_dim) is not int or type(num_paths) is not int
                or num_paths < 1 or hidden_dim < num_paths or hidden_dim % num_paths):
            raise ValueError("LightMamba hidden_dim must be divisible by num_paths and at least num_paths")
        self.path_dim = hidden_dim // num_paths
        self.norms = nn.ModuleList(RMSNorm(self.path_dim) for _ in range(num_paths))
        self.paths = nn.ModuleList(
            MambaBlock(self.path_dim, d_state=d_state, d_conv=d_conv, expand=expand)
            for _ in range(num_paths)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            path(norm(group))
            for group, norm, path in zip(inputs.split(self.path_dim, dim=-1), self.norms, self.paths)
        ], dim=-1)


class LightMamba(nn.Module):
    """Forecast from a complete history window, optionally with static context.

    Normalize dynamic features over the supplied history only. Unlike the
    paper's univariate output denormalization, the head receives window means
    and scales alongside the encoded history: input standardization and target
    scaling differ in this pipeline. This preserves level/scale information
    without assuming that any input feature has the target's units. Static
    context bypasses window normalization (constant attributes would vanish).

    The result is [batch, out_dim]. Window normalization uses the whole supplied
    history; this model does not expose causal predictions at intermediate steps.
    """

    def __init__(self, in_dim: int, out_dim: int = 1, hidden_dim: int = 16,
                 num_layers: int = 1, hidden_d_ff: int = 64, *, num_paths: int = 2,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 context_dim: int = 0) -> None:
        super().__init__()
        if any(type(v) is not int or v < 1
               for v in (in_dim, out_dim, hidden_dim, num_layers, hidden_d_ff)):
            raise ValueError("LightMamba dimensions must be positive integers")
        if type(context_dim) is not int or context_dim < 0:
            raise ValueError("LightMamba context_dim must be a nonnegative integer")
        self.in_dim = in_dim
        self.context_dim = context_dim
        self.linear_emb = nn.Linear(in_dim, hidden_dim)
        self.mixers = nn.ModuleList(
            MultiPathMamba(hidden_dim, num_paths=num_paths, d_state=d_state,
                           d_conv=d_conv, expand=expand)
            for _ in range(num_layers)
        )
        self.ff_norms = nn.ModuleList(RMSNorm(hidden_dim) for _ in range(num_layers))
        self.feed_forwards = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden_dim, hidden_d_ff), nn.GELU(),
                          nn.Linear(hidden_d_ff, hidden_dim))
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(hidden_dim)
        self.linear_out = nn.Sequential(
            nn.Linear(hidden_dim + 2 * in_dim + context_dim, hidden_d_ff), nn.SiLU(),
            nn.Linear(hidden_d_ff, out_dim),
        )

    def forward(self, inputs: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.in_dim or inputs.shape[1] < 1:
            raise ValueError(f"LightMamba expects [batch, nonempty sequence, {self.in_dim}]")
        if self.context_dim:
            if context is None or context.shape != (inputs.shape[0], self.context_dim):
                raise ValueError(f"LightMamba context must have shape [batch, {self.context_dim}]")
        elif context is not None:
            raise ValueError("LightMamba was configured without context")
        mean = inputs.mean(dim=1, keepdim=True)
        scale = ((inputs - mean).square().mean(dim=1, keepdim=True) + 1e-5).sqrt()
        hidden = self.linear_emb((inputs - mean) / scale)
        for mixer, norm, feed_forward in zip(self.mixers, self.ff_norms, self.feed_forwards):
            hidden = hidden + mixer(hidden)
            hidden = hidden + feed_forward(norm(hidden))
        features = [self.norm(hidden[:, -1]), mean[:, 0], scale[:, 0]]
        if context is not None:
            features.append(context)
        return self.linear_out(torch.cat(features, dim=-1))
