"""Position-wise feed-forward network used inside each decoder block."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig


class FeedForward(nn.Module):
    """GPT-2 style feed-forward network with GELU activations."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff, bias=config.bias),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SwiGLU(nn.Module):
    """Gated feed-forward network (Shazeer, 2020), as used in LLaMA.

    One projection decides how much of the other one goes through: silu(x W_gate) * (x W_up).
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


def build_feedforward(config: TransformerConfig) -> nn.Module:
    if config.ffn == "swiglu":
        return SwiGLU(config)
    if config.ffn == "gelu":
        return FeedForward(config)
    raise ValueError(f"Unknown feed-forward type: {config.ffn}")
