"""Token and positional embedding layers."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import TransformerConfig


class TransformerEmbedding(nn.Module):
    """Learned token embeddings plus GPT-style learned positional embeddings."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.max_seq_len = config.seq_len
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured maximum {self.max_seq_len}."
            )
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        token_embeddings = self.token_emb(x)
        position_embeddings = self.pos_emb(positions)
        return self.dropout(token_embeddings + position_embeddings)

