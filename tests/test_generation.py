from types import SimpleNamespace

import torch
import torch.nn as nn

from data.tokenizer import CharTokenizer
from generate import generate, generate_token_ids, sample_next_token

# This file contains the following tests:
# 1. test_greedy_generation_is_deterministic: Greedy generation produces the same output for the same seed.
# 2. test_top_k_samples_only_from_top_k_candidates: Top-k sampling only samples from the top-k candidates.
# 3. test_generated_sequence_length_matches_max_tokens: The generated sequence length matches the specified max_tokens.
# 4. test_temperature_zero_matches_greedy: Temperature sampling with temperature=0 produces the same output as greedy sampling.

class DummyModel(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, pad_token_id: int) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.config = SimpleNamespace(seq_len=seq_len, pad_token_id=pad_token_id)

    def forward(self, x, targets=None, mask=None):
        batch_size, seq_len = x.shape
        logits = torch.full((batch_size, seq_len, self.vocab_size), -10.0, device=x.device)
        ranking = torch.linspace(self.vocab_size, 1, self.vocab_size, device=x.device)
        logits[:, -1, :] = ranking
        return logits, None


def make_components():
    tokenizer = CharTokenizer()
    tokenizer.build_vocab("abcde ")
    model = DummyModel(
        vocab_size=tokenizer.total_vocab_size,
        seq_len=8,
        pad_token_id=tokenizer.pad_token_id,
    )
    return model, tokenizer


def test_greedy_generation_is_deterministic():
    model, tokenizer = make_components()

    first = generate(model, tokenizer, "a", max_tokens=4, strategy="greedy", seed=7)
    second = generate(model, tokenizer, "a", max_tokens=4, strategy="greedy", seed=99)

    assert first == second


def test_top_k_samples_only_from_top_k_candidates():
    logits = torch.tensor([[9.0, 8.0, 7.0, 1.0, 0.5]])
    generator = torch.Generator().manual_seed(123)

    sampled, candidates = sample_next_token(
        logits,
        strategy="top_k",
        temperature=1.0,
        k=3,
        generator=generator,
        return_candidates=True,
    )

    assert sampled.item() in candidates[0].tolist()


def test_generated_sequence_length_matches_max_tokens():
    model, tokenizer = make_components()
    prompt_ids = tokenizer.encode("ab")

    token_ids = generate_token_ids(model, prompt_ids, max_tokens=5, strategy="greedy")

    assert len(token_ids) == len(prompt_ids) + 5


def test_temperature_zero_matches_greedy():
    logits = torch.tensor([[1.0, 4.0, 2.0]])
    greedy = sample_next_token(logits, strategy="greedy")
    temperature_zero = sample_next_token(logits, strategy="temperature", temperature=0.0)

    assert torch.equal(greedy, temperature_zero)

