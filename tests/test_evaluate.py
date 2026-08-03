import math

import numpy as np
import torch
import torch.nn as nn

from data.dataset import Source, TokenStream
from evaluate import bits_per_character
from model.config import TransformerConfig
from model.transformer import DecoderTransformer


class UniformModel(nn.Module):
    """Gives every token the same probability, so its loss is exactly log(vocab_size) per token."""

    def __init__(self, vocab_size: int, seq_len: int) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.config = TransformerConfig(vocab_size=vocab_size, seq_len=seq_len)

    def forward(self, x, targets=None):
        return torch.zeros(*x.shape, self.vocab_size), None


def test_uniform_model_scores_log2_of_the_vocabulary_per_character():
    tokens = torch.randint(0, 16, (100,))

    score = bits_per_character(UniformModel(16, seq_len=8), tokens, characters=99)

    assert math.isclose(score, 4.0, rel_tol=1e-6)


def test_every_token_is_scored_once_whatever_the_stride():
    torch.manual_seed(0)
    config = TransformerConfig(vocab_size=20, d_model=16, n_heads=2, n_layers=1, d_ff=32, seq_len=32, dropout=0.0)
    model = DecoderTransformer(config).eval()
    tokens = torch.randint(0, 20, (30,))

    # the text fits in one window, so the overlap must not change anything
    assert math.isclose(
        bits_per_character(model, tokens, 29, stride=4),
        bits_per_character(model, tokens, 29, stride=32),
        rel_tol=1e-5,
    )


def test_token_stream_targets_are_the_next_tokens():
    tokens = np.arange(1000, dtype=np.uint16)
    stream = TokenStream([Source(tokens, 1.0)], seq_len=16, seed=0)

    inputs, targets = stream.batch(4, torch.device("cpu"))

    assert inputs.shape == targets.shape == (4, 16)
    assert torch.equal(targets, inputs + 1)


def test_token_stream_draws_sources_in_proportion_to_their_weights():
    common, rare = np.zeros(500, dtype=np.uint16), np.ones(500, dtype=np.uint16)
    stream = TokenStream([Source(common, 0.9), Source(rare, 0.1)], seq_len=8, seed=0)

    inputs, _ = stream.batch(2000, torch.device("cpu"))

    share_of_rare = inputs[:, 0].float().mean().item()
    assert 0.07 < share_of_rare < 0.13
