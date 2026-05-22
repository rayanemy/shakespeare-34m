"""Configuration dataclass for decoder-only transformer models."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TransformerConfig:
    vocab_size: int = 5000
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    seq_len: int = 256
    dropout: float = 0.1
    bias: bool = False
    pad_token_id: int = 0

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "TransformerConfig":
        return cls(**values)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

