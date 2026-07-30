"""Score a checkpoint in bits per character on held-out text.

    python evaluate.py --model checkpoints/early_modern_best.pt --split test

Perplexity depends on the tokenizer: a model with bigger tokens has fewer, harder predictions to
make. Bits per character divide the same total loss by the number of characters instead, so
models with different tokenizers, and GPT-2, can be compared directly.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from model.transformer import DecoderTransformer


@torch.no_grad()
def bits_per_character(
    model: DecoderTransformer,
    tokens: torch.Tensor,
    characters: int,
    *,
    start_token: int | None = None,
    stride: int | None = None,
) -> float:
    """Total loss in bits divided by the number of characters in the text.

    The text is read through windows of seq_len tokens that overlap by half, so that every token
    is predicted with at least seq_len / 2 tokens of context, and each token is counted once.
    """
    model.eval()
    device = next(model.parameters()).device
    if start_token is not None:
        # a document separator first, so that the first real token is predicted too
        tokens = torch.cat((torch.tensor([start_token]), tokens))
    context = model.config.seq_len
    stride = stride or context // 2

    total_nats = 0.0
    scored = 1  # index of the first token not predicted yet
    for start in range(0, len(tokens) - 1, stride):
        window = tokens[start : start + context + 1].to(device)
        logits, _ = model(window[None, :-1])
        targets = window[1:].clone()
        # skip the targets that the previous window already predicted
        targets[: scored - start - 1] = -100
        total_nats += F.cross_entropy(logits[0].float(), targets, ignore_index=-100, reduction="sum").item()
        scored = start + len(window)
        if scored >= len(tokens):
            break
    return total_nats / characters / math.log(2)


def main() -> None:
    from generate import load_artifacts
    from train import detect_device, read_corpus, split_corpus

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", nargs="+", required=True, help="One or more saved checkpoints.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    args = parser.parse_args()

    device = detect_device()
    for path in args.model:
        model, tokenizer, checkpoint = load_artifacts(path, device)
        data = checkpoint["data_config"]
        _, val_text, test_text = split_corpus(
            read_corpus(data["corpus"]),
            val_fraction=float(data.get("val_fraction", 0.05)),
            test_fraction=float(data.get("test_fraction", 0.05)),
        )
        text = val_text if args.split == "val" else test_text
        score = bits_per_character(model, torch.tensor(tokenizer.encode(text)), len(text))
        print(f"{path}: {score:.4f} bits per character on the {args.split} text")


if __name__ == "__main__":
    main()
