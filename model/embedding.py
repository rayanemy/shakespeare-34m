"""Token and positional embedding layers."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import TransformerConfig


class TransformerEmbedding(nn.Module):
    """Learned token embeddings, plus GPT-style learned positions unless the model uses RoPE."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.max_seq_len = config.seq_len
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        # with rotary embeddings, positions are applied inside attention instead
        self.pos_emb = nn.Embedding(config.seq_len, config.d_model) if config.positions == "learned" else None
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        _, seq_len = x.shape
        if start_pos + seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {start_pos + seq_len} exceeds configured maximum {self.max_seq_len}."
            )
        embeddings = self.token_emb(x)
        if self.pos_emb is not None:
            positions = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(0)
            embeddings = embeddings + self.pos_emb(positions)
        return self.dropout(embeddings)
