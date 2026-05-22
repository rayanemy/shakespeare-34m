"""Position-wise feed-forward network used inside each decoder block."""

from __future__ import annotations

import torch.nn as nn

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

    def forward(self, x):
        return self.net(x)

