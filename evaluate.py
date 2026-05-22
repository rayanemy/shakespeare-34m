"""Evaluate a trained checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import torch

from data.batcher import SequenceBatcher
from data.tokenizer import BPETokenizer, CharTokenizer
from model.config import TransformerConfig
from model.transformer import DecoderTransformer
from train import detect_device, load_checkpoint_file, read_corpus, split_corpus


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Read which checkpoint and corpus should be used for evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a saved checkpoint.")
    parser.add_argument(
        "--corpus",
        default=None,
        help="Optional corpus override. Defaults to the checkpoint metadata path.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Enable readable logs for the evaluation script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_tokenizer(class_name: str, state: dict[str, Any]):
    """Restore the tokenizer so test text is encoded exactly like training data."""
    if class_name == "CharTokenizer":
        return CharTokenizer.from_dict(state)
    if class_name == "BPETokenizer":
        return BPETokenizer.from_dict(state)
    raise ValueError(f"Unsupported tokenizer class: {class_name}")


@torch.no_grad()
def evaluate_checkpoint(
    model: DecoderTransformer,
    batcher: SequenceBatcher,
    device: torch.device,
) -> tuple[float, float]:
    """Measure checkpoint quality on the provided batches using loss and perplexity."""
    model.eval()
    losses: list[float] = []
    for batch in batcher:
        input_ids = batch.input_ids.to(device)
        targets = batch.targets.to(device)
        mask = batch.mask.to(device)
        _, loss = model(input_ids, targets=targets, mask=mask)
        if loss is not None:
            losses.append(loss.item())

    average_loss = sum(losses) / max(len(losses), 1)
    perplexity = math.exp(average_loss) if losses else float("inf")
    return average_loss, perplexity


def main() -> None:
    """Rebuild the saved model and score it on the held-out test split."""
    args = parse_args()
    configure_logging()

    device = detect_device()
    checkpoint = load_checkpoint_file(args.model, device)
    tokenizer = load_tokenizer(
        checkpoint["tokenizer_class"],
        checkpoint["tokenizer_state"],
    )

    model_config = TransformerConfig.from_dict(checkpoint["model_config"])
    model = DecoderTransformer(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metadata = checkpoint.get("metadata", {})
    corpus_path = args.corpus or metadata.get("corpus_path")
    if corpus_path is None:
        raise ValueError("No corpus path provided and none was stored in the checkpoint metadata.")

    raw_text = read_corpus(corpus_path)
    _, _, test_text = split_corpus(
        raw_text,
        val_fraction=float(metadata.get("val_fraction", 0.1)),
        test_fraction=float(metadata.get("test_fraction", 0.1)),
    )
    test_tokens = tokenizer.encode(test_text)
    batch_size = int(checkpoint.get("training_config", {}).get("batch_size", 64))
    batcher = SequenceBatcher(
        test_tokens,
        seq_len=model_config.seq_len,
        batch_size=batch_size,
        pad_token_id=tokenizer.pad_token_id,
        shuffle=False,
    )

    loss, perplexity = evaluate_checkpoint(model, batcher, device)
    LOGGER.info("loss=%.4f perplexity=%.4f", loss, perplexity)


if __name__ == "__main__":
    main()
