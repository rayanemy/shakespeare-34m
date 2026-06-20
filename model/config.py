"""Configuration dataclass for decoder-only transformer models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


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
    # the defaults rebuild the original gpt-2 style layers, so older checkpoints still load
    norm: str = "layernorm"  # or "rmsnorm"
    positions: str = "learned"  # or "rope"
    ffn: str = "gelu"  # or "swiglu"
    rope_base: float = 10000.0
    fused_attention: bool = True

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "TransformerConfig":
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
