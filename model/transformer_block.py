"""Single pre-norm decoder block."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .config import TransformerConfig
from .feedforward import FeedForward
from .norm import build_norm


class DecoderBlock(nn.Module):
    """Masked self-attention followed by a position-wise feed-forward network."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = build_norm(config)
        self.attn = MultiHeadAttention(config)
        self.ln2 = build_norm(config)
        self.ff = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_output, attention_weights = self.attn(
                self.ln1(x),
                mask,
                return_attention=True,
            )
            x = x + attn_output
            x = x + self.ff(self.ln2(x))
            return x, attention_weights

        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x

