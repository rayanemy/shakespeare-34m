"""Decoder-only transformer for autoregressive language modeling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import KVCache
from .config import TransformerConfig
from .embedding import TransformerEmbedding
from .norm import build_norm
from .transformer_block import DecoderBlock


class DecoderTransformer(nn.Module):
    """Stacked pre-norm decoder blocks with tied input/output embeddings."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = TransformerEmbedding(config)
        self.blocks = nn.ModuleList([DecoderBlock(config) for _ in range(config.n_layers)])
        self.ln_f = build_norm(config)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # gpt-2 §2.3: layers writing into the residual stream start 1/sqrt(2 * n_layers) smaller,
        # so the stream does not grow with depth
        for name, parameter in self.named_parameters():
            if name.endswith(("W_o.weight", "net.3.weight", "down.weight")):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))
        self.head.weight = self.embedding.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def _build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool))

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        *,
        return_attentions: bool = False,
        caches: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
    ]:
        # without a mask, attention applies the causal one itself, which lets the fused kernel skip building it
        if mask is not None:
            mask = mask.to(x.device)
        start_pos = len(caches[0]) if caches else 0

        hidden = self.embedding(x, start_pos)
        attentions: list[torch.Tensor] = []

        for index, block in enumerate(self.blocks):
            cache = caches[index] if caches else None
            if return_attentions:
                hidden, attention_weights = block(hidden, mask, return_attention=True, cache=cache)
                attentions.append(attention_weights)
            else:
                hidden = block(hidden, mask, cache=cache)

        hidden = self.ln_f(hidden)
        logits = self.head(hidden)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.config.pad_token_id,
            )

        if return_attentions:
            return logits, loss, attentions
        return logits, loss

    def new_caches(self) -> list[KVCache]:
        """One empty key/value cache per layer, for generation."""
        return [KVCache(self.config.seq_len) for _ in self.blocks]

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
