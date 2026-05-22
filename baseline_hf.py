"""Evaluate a pretrained GPT-2 baseline on the same held-out test split."""

from __future__ import annotations

import argparse
import logging
import math

import torch

from train import detect_device, load_checkpoint_file, read_corpus, split_corpus

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
except ModuleNotFoundError:  # pragma: no cover - optional runtime dependency
    GPT2LMHeadModel = None
    GPT2Tokenizer = None


LOGGER = logging.getLogger(__name__)


def evaluate_hf_baseline(
    test_text: str,
    *,
    model_name: str = "gpt2",
    device: torch.device | None = None,
) -> float:
    """Score the test split with a pretrained HuggingFace model for comparison."""
    if GPT2LMHeadModel is None or GPT2Tokenizer is None:
        raise ImportError(
            "transformers is required for the HuggingFace baseline. Install requirements.txt."
        )

    device = device or detect_device()
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    model.eval()

    encodings = tokenizer(
        test_text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    encodings = {key: value.to(device) for key, value in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings, labels=encodings["input_ids"])

    perplexity = math.exp(outputs.loss.item())
    LOGGER.info(
        "%s perplexity=%.2f params=%.0fM",
        model_name,
        perplexity,
        model.num_parameters() / 1e6,
    )
    return perplexity


def parse_args() -> argparse.Namespace:
    """Read which baseline model and corpus metadata should be used."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="gpt2", help="HuggingFace model name.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional training checkpoint used to recover the corpus split metadata.",
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Optional text file. Required if --checkpoint is not provided.",
    )
    return parser.parse_args()


def main() -> None:
    """Recover the test split and run the pretrained baseline on it."""
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    corpus_path = args.corpus
    val_fraction = 0.1
    test_fraction = 0.1

    if args.checkpoint:
        checkpoint = load_checkpoint_file(args.checkpoint, "cpu")
        metadata = checkpoint.get("metadata", {})
        corpus_path = corpus_path or metadata.get("corpus_path")
        val_fraction = float(metadata.get("val_fraction", val_fraction))
        test_fraction = float(metadata.get("test_fraction", test_fraction))

    if corpus_path is None:
        raise ValueError("Provide either --corpus or --checkpoint.")

    raw_text = read_corpus(corpus_path)
    _, _, test_text = split_corpus(
        raw_text,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )
    evaluate_hf_baseline(test_text, model_name=args.model_name)


if __name__ == "__main__":
    main()
