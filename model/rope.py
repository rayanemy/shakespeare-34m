"""Rotary position embeddings (Su et al., 2021, RoFormer)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Rotate each pair of query/key channels by an angle that grows with the position.

    The dot product between a query at position i and a key at position j then depends only on
    i - j, so attention sees relative distances without any learned position table.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE needs an even head dimension.")
        frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Rotate x of shape (batch, heads, seq_len, head_dim), whose first token is at start_pos."""
        seq_len = x.size(-2)
        if start_pos + seq_len > self.cos.size(0):
            raise ValueError(f"Position {start_pos + seq_len} exceeds the maximum of {self.cos.size(0)}.")
        cos = self.cos[start_pos : start_pos + seq_len]
        sin = self.sin[start_pos : start_pos + seq_len]
        half = x.size(-1) // 2
        x1, x2 = x[..., :half].float(), x[..., half:].float()
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.type_as(x)
