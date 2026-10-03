"""Attention layers implemented directly from transformer equations."""

from __future__ import annotations

import math
from dataclasses import dataclass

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


@dataclass
class KVCache:
    """Keys and values of the tokens already processed by one attention layer.

    During generation, each new token only needs its own query: the keys and values of the
    previous tokens never change, so they are kept instead of being recomputed at every step.
    """

    max_len: int
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    length: int = 0

    def __len__(self) -> int:
        return self.length

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new keys and values, and return those of every token so far."""
        if self.keys is None:
            # room for the whole context is reserved once, so a new token never copies the previous ones
            shape = (*keys.shape[:2], self.max_len, keys.size(-1))
            self.keys, self.values = keys.new_empty(shape), values.new_empty(shape)
        end = self.length + keys.size(-2)
        if end > self.max_len:
            raise ValueError(f"The cache holds {self.max_len} tokens, not {end}.")
        self.keys[:, :, self.length : end] = keys
        self.values[:, :, self.length : end] = values
        self.length = end
        return self.keys[:, :, :end], self.values[:, :, :end]


def causal_mask(query_len: int, key_len: int, device: torch.device) -> torch.Tensor:
    """Query i, the (key_len - query_len + i)-th token overall, may only see keys up to itself."""
    offset = key_len - query_len
    rows = torch.arange(query_len, device=device).unsqueeze(1) + offset
    return torch.arange(key_len, device=device).unsqueeze(0) <= rows


class MultiHeadAttention(nn.Module):
    """Multi-head masked self-attention written from the core matrix operations."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        self.fused = config.fused_attention
        self.dropout_p = config.dropout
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
        cache: KVCache | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = x.shape
        start_pos = len(cache) if cache is not None else 0

        # Vaswani et al. §3.2.2: project once, then split into parallel heads.
        q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        if self.rope is not None:
            q, k = self.rope(q, start_pos), self.rope(k, start_pos)
        if cache is not None:
            k, v = cache.append(k, v)

        if return_attention or not self.fused:
            if mask is None or cache is not None:
                mask = causal_mask(seq_len, k.size(-2), x.device)
            attended, attention_weights = self.attn(q, k, v, mask)
            self.last_attention_weights = attention_weights.detach()
        else:
            # same equation as ScaledDotProductAttention, in pytorch's fused kernel: it never stores the
            # full attention matrix, which saves memory and time on long sequences
            dropout = self.dropout_p if self.training else 0.0
            if start_pos == 0 and mask is None:
                attended = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)
            elif start_pos > 0 and seq_len == 1:
                # a single new token may look at every token before it, so it needs no mask
                attended = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
            else:
                if mask is None or start_pos > 0:
                    mask = causal_mask(seq_len, k.size(-2), x.device)
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.bool(), dropout_p=dropout)
            attention_weights = None

        # Concatenate heads and apply the final output projection from §3.2.2.
        output = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        output = self.dropout(self.W_o(output))

        if return_attention:
            return output, attention_weights
        return output
