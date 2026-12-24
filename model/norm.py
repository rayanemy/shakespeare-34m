"""Normalization layers."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import TransformerConfig


class RMSNorm(nn.Module):
    """Root mean square normalization (Zhang & Sennrich, 2019).

    Unlike LayerNorm, it does not subtract the mean and has no bias: one multiply instead of two
    statistics, with the same training stability in practice.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # float32 even under mixed precision: small squares underflow in bfloat16
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized.type_as(x) * self.weight


def build_norm(config: TransformerConfig) -> nn.Module:
    if config.norm == "rmsnorm":
        return RMSNorm(config.d_model)
    if config.norm == "layernorm":
        return nn.LayerNorm(config.d_model)
    raise ValueError(f"Unknown norm: {config.norm}")
