import torch

from model.attention import MultiHeadAttention
from model.config import TransformerConfig

# This file contains the following tests:
# 1. test_attention_output_shape: The output shape of the attention layer is correct.
# 2. test_attention_respects_causal_mask: The attention respects the causal mask.
# 3. test_attention_weights_sum_to_one: The attention weights sum to one across the appropriate dimension.
# 4. test_attention_weights_zero_above_diagonal: The attention weights are zero for positions above the diagonal in the causal mask.

# Note : We ensure that future tokens do not attend to past tokens by using a causal mask. 
# The tests check that the attention mechanism correctly applies this mask and produces the expected output shapes and weight distributions.

def make_attention() -> MultiHeadAttention:
    config = TransformerConfig(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        seq_len=8,
        dropout=0.0,
    )
    attention = MultiHeadAttention(config)
    attention.eval()
    return attention


def test_attention_output_shape():
    attention = make_attention()
    x = torch.randn(2, 5, 16)
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))

    output = attention(x, mask)

    assert output.shape == (2, 5, 16)


def test_attention_respects_causal_mask():
    attention = make_attention()
    x = torch.randn(1, 5, 16)

    full_mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    prefix_mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))

    full_output = attention(x, full_mask)
    prefix_output = attention(x[:, :3, :], prefix_mask)

    assert torch.allclose(full_output[:, :3, :], prefix_output, atol=1e-5)


def test_attention_weights_sum_to_one():
    attention = make_attention()
    x = torch.randn(2, 4, 16)
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))

    _, weights = attention(x, mask, return_attention=True)

    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_attention_weights_zero_above_diagonal():
    attention = make_attention()
    x = torch.randn(1, 4, 16)
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))

    _, weights = attention(x, mask, return_attention=True)
    upper_triangle = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)

    assert torch.allclose(weights[0, 0][upper_triangle], torch.zeros_like(weights[0, 0][upper_triangle]))

