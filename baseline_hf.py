"""Score OpenAI's GPT-2 models on the same held-out text, with the same function as our models.

    python baseline_hf.py --split test --models gpt2 gpt2-medium gpt2-large gpt2-xl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from evaluate import bits_per_character
from train import detect_device, read_corpus, split_corpus


class HuggingFaceAdapter(nn.Module):
    """Gives a Hugging Face model the interface that bits_per_character expects."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        self.config = SimpleNamespace(seq_len=model.config.n_positions)

    def forward(self, x: torch.Tensor, targets=None):
        return self.model(x).logits, None


def score_gpt2(name: str, text: str, device: torch.device) -> dict[str, float]:
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(name)
    model = GPT2LMHeadModel.from_pretrained(name).to(device).eval()
    tokens = torch.tensor(tokenizer(text)["input_ids"])
    # gpt-2 marks the start of a document with its end-of-text token, like our models
    score = bits_per_character(HuggingFaceAdapter(model), tokens, len(text), start_token=tokenizer.eos_token_id)
    return {"parameters": model.num_parameters(), "bits_per_character": score}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="data/corpus/shakespeare.txt")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--models", nargs="+", default=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"])
    parser.add_argument("--output", type=Path, default=Path("results/gpt2_baselines.json"))
    args = parser.parse_args()

    _, val_text, test_text = split_corpus(read_corpus(args.corpus), val_fraction=0.05, test_fraction=0.05)
    text = test_text if args.split == "test" else val_text
    device = detect_device()
    results = {}
    for name in args.models:
        results[name] = score_gpt2(name, text, device)
        print(f"{name}: {results[name]['bits_per_character']:.4f} bits per character on the {args.split} text")
    # validation and test scores share one file, and scoring one model keeps the others' scores
    saved = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    saved.setdefault(args.split, {}).update(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(saved, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
