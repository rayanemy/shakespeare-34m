"""Attention layers implemented directly from transformer equations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig
from .rope import RotaryEmbedding


class ScaledDotProductAttention(nn.Module):
    """Compute softmax(QK^T / sqrt(d_k))V as described in Vaswani et al. §3.2.1."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            mask = mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        output = torch.matmul(weights, v)
        return output, weights


class MultiHeadAttention(nn.Module):
    """Multi-head masked self-attention written from the core matrix operations."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        self.W_q = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_k = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_v = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.W_o = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.attn = ScaledDotProductAttention(dropout=config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.rope = (
            RotaryEmbedding(self.d_k, config.seq_len, config.rope_base) if config.positions == "rope" else None
        )
        self.last_attention_weights: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = x.shape

        # Vaswani et al. §3.2.2: project once, then split into parallel heads.
        q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)

        attended, attention_weights = self.attn(q, k, v, mask)
        self.last_attention_weights = attention_weights.detach()

        # Concatenate heads and apply the final output projection from §3.2.2.
        output = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        output = self.dropout(self.W_o(output))

        if return_attention:
            return output, attention_weights
        return output
