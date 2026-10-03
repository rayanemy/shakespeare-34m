"""Hand-written training loop for decoder-only transformers.

    python train.py --config configs/pretrain.yaml
    python train.py --config configs/early_modern.yaml   # continues from the pretrained checkpoint
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from data.dataset import Source, TokenStream, load_tokens
from data.tokenizer import BPETokenizer, ByteBPETokenizer, CharTokenizer, tokenizer_from_dict
from evaluate import bits_per_character
from model.config import TransformerConfig
from model.transformer import DecoderTransformer

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError: # optional runtime dependency
    SummaryWriter = None


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Reads the CLI inputs that define which training run to execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--checkpoint-dir",
        default="checkpoints",
        help="Directory used for model checkpoints.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional override for the run name used in logs and checkpoints.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Number of optimizer steps between TensorBoard step logs.",
    )
    parser.add_argument("--results-dir", default="results", help="Where to save the learning curves.")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    """Seed the random generators so that runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_device() -> torch.device:
    """Best available compute device for the current machine."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_corpus(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_checkpoint_file(path: str | Path, device: torch.device | str = "cpu"):
    """Load a full checkpoint, including the metadata needed to resume or evaluate."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # for older PyTorch versions
        return torch.load(path, map_location=device)


def split_corpus(
    text: str,
    *,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> tuple[str, str, str]:
    """Split the corpus into train, validation, and test text slices."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be non-negative and sum to less than 1.")

    if len(text) < 3:
        return text, "", ""

    train_end = int(len(text) * (1.0 - val_fraction - test_fraction))
    val_end = int(len(text) * (1.0 - test_fraction))
    train_text = text[:train_end]
    val_text = text[train_end:val_end]
    test_text = text[val_end:]
    return train_text, val_text, test_text


def build_tokenizer(tokenizer_name: str, train_text: str, data_config: dict[str, Any]):
    """Create and fit the tokenizer that will turn text into model tokens."""
    if tokenizer_name.endswith(".json"):
        state = json.loads(Path(tokenizer_name).read_text(encoding="utf-8"))
        return tokenizer_from_dict(state["type"], state)
    tokenizer_name = tokenizer_name.lower()
    if tokenizer_name == "char":
        tokenizer = CharTokenizer()
        tokenizer.build_vocab(train_text)
        return tokenizer
    if tokenizer_name == "bpe":
        vocab_size = int(data_config.get("vocab_size", 5000))
        tokenizer = BPETokenizer(vocab_size=vocab_size)
        tokenizer.train(train_text)
        return tokenizer
    if tokenizer_name == "byte_bpe":
        tokenizer = ByteBPETokenizer(vocab_size=int(data_config.get("vocab_size", 16384)))
        tokenizer.train(train_text)
        return tokenizer
    raise ValueError(f"Unsupported tokenizer type: {tokenizer_name}")


def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Here we compute the learning rate schedule for the current optimizer step."""
    if max_steps <= 0:
        return min_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if max_steps == warmup_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    *,
    model: DecoderTransformer,
    optimizer: torch.optim.Optimizer | None,
    tokenizer,
    model_config: TransformerConfig,
    training_config: dict[str, Any],
    data_config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Saves the model with its tokenizer and settings, and the optimizer's state when training may resume."""
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config.to_dict(),
        "training_config": training_config,
        "data_config": data_config,
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_state": tokenizer.to_dict(),
        "metadata": metadata,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def corpus_splits(data_config: dict[str, Any]) -> tuple[str, str, str]:
    """Train, validation and test text of a single-file corpus, split like the original TinyShakespeare runs."""
    return split_corpus(
        read_corpus(data_config["corpus"]),
        val_fraction=float(data_config.get("val_fraction", 0.05)),
        test_fraction=float(data_config.get("test_fraction", 0.05)),
    )


class Splits:
    """Training stream, plus validation and test tokens with the number of characters they cover."""

    def __init__(self, data_config: dict[str, Any], tokenizer, seq_len: int, seed: int) -> None:
        if "corpus" in data_config:
            train_text, val_text, test_text = corpus_splits(data_config)
            sources = [Source(np.array(tokenizer.encode(train_text), dtype=np.uint16), 1.0)]
            self.val = (np.array(tokenizer.encode(val_text), dtype=np.uint16), len(val_text))
            self.test = (np.array(tokenizer.encode(test_text), dtype=np.uint16), len(test_text))
        else:
            # token files written by data/prepare.py, which records how many characters each one covers
            sources = [Source(load_tokens(item["tokens"]), float(item["weight"])) for item in data_config["train"]]
            characters = json.loads((Path(data_config["val"]).parent / "meta.json").read_text(encoding="utf-8"))
            self.val = (load_tokens(data_config["val"]), characters[Path(data_config["val"]).stem]["characters"])
            self.test = (load_tokens(data_config["test"]), characters[Path(data_config["test"]).stem]["characters"])
        self.train = TokenStream(sources, seq_len, seed)


def build_optimizer(model: DecoderTransformer, training: dict[str, Any], device: torch.device) -> torch.optim.Optimizer:
    """AdamW, with weight decay on the weight matrices only: decaying norms and biases only hurts."""
    matrices = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    others = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": matrices, "weight_decay": float(training.get("weight_decay", 0.1))},
        {"params": others, "weight_decay": 0.0},
    ]
    betas = tuple(training.get("betas", (0.9, 0.95)))
    return torch.optim.AdamW(groups, lr=float(training["max_lr"]), betas=betas, fused=device.type == "cuda")


def validation_score(model: DecoderTransformer, tokens: np.ndarray, characters: int, tokenizer) -> float:
    ids = torch.from_numpy(np.asarray(tokens, dtype=np.int64))
    # byte-level models saw an end-of-text token between documents, so the text starts after one
    separator = tokenizer.eos_token_id if isinstance(tokenizer, ByteBPETokenizer) else None
    return bits_per_character(model, ids, characters, start_token=separator)


def main() -> None:
    """Coordinates the full training loop from config loading to final evaluation."""
    args = parse_args()
    configure_logging()
    if SummaryWriter is None:
        raise ImportError("TensorBoard is required for training: pip install -r requirements.txt")

    raw_config = load_yaml(args.config)
    model_section = dict(raw_config.get("model", {}))
    training = dict(raw_config.get("training", {}))
    data_section = dict(raw_config.get("data", {}))
    seed = int(data_section.get("seed", 42))
    set_seed(seed)
    run_name = args.run_name or Path(args.config).stem
    device = detect_device()
    LOGGER.info("Using device: %s", device)

    init_from = training.get("init_from")
    if init_from:
        # continue an earlier run: same tokenizer and architecture, new data and schedule
        previous = load_checkpoint_file(init_from, "cpu")
        tokenizer = tokenizer_from_dict(previous["tokenizer_class"], previous["tokenizer_state"])
        model_config = TransformerConfig.from_dict({**previous["model_config"], **model_section})
    else:
        train_text = corpus_splits(data_section)[0] if "corpus" in data_section else ""
        tokenizer = build_tokenizer(str(data_section.get("tokenizer", "char")), train_text, data_section)
        model_config = TransformerConfig(
            vocab_size=tokenizer.total_vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            **model_section,
        )
    model = DecoderTransformer(model_config).to(device)
    if init_from:
        model.load_state_dict(previous["model_state_dict"])
    splits = Splits(data_section, tokenizer, model_config.seq_len, seed)

    batch_size = int(training.get("batch_size", 8))
    grad_accum = int(training.get("grad_accum", 1))
    max_steps = int(training["max_steps"])
    warmup_steps = int(training.get("warmup_steps", 100))
    max_lr = float(training["max_lr"])
    min_lr = float(training.get("min_lr", max_lr / 10))
    grad_clip = float(training.get("grad_clip", 1.0))
    eval_interval = int(training.get("eval_interval", 100))
    patience = int(training.get("patience", 0))
    # bfloat16 keeps float32's range, so unlike float16 it needs no loss scaling
    autocast_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    optimizer = build_optimizer(model, training, device)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results_dir) / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(Path("runs") / run_name))
    LOGGER.info("%s: %.1fM parameters", run_name, model.count_parameters() / 1e6)

    # the best checkpoint is for using the model, so it leaves out the optimizer (twice the model's size)
    def checkpoint(path: Path, step: int, best: float, *, with_optimizer: bool) -> None:
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer if with_optimizer else None,
            tokenizer=tokenizer,
            model_config=model_config,
            training_config=training,
            data_config=data_section,
            metadata={"step": step, "run_name": run_name, "best_val_bpc": best, "seed": seed},
        )

    history: list[dict[str, float]] = []
    best_bpc, evals_without_improvement = float("inf"), 0
    tokens_per_step = batch_size * grad_accum * model_config.seq_len
    started = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        lr = get_lr(step - 1, warmup_steps, max_steps, max_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        step_loss = 0.0
        for _ in range(grad_accum):
            inputs, targets = splits.train.batch(batch_size, device)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                _, loss = model(inputs, targets=targets)
            (loss / grad_accum).backward()
            step_loss += loss.item() / grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0:
            elapsed = time.time() - started
            writer.add_scalar("train/loss", step_loss, step)
            writer.add_scalar("train/learning_rate", lr, step)
            writer.add_scalar("train/grad_norm", float(grad_norm), step)
            writer.add_scalar("train/tokens_per_second", step * tokens_per_step / elapsed, step)
            speed = step * tokens_per_step / elapsed
            LOGGER.info("step %d/%d loss %.4f lr %.2e %.0f tokens/s", step, max_steps, step_loss, lr, speed)

        if step % eval_interval == 0 or step == max_steps:
            val_bpc = validation_score(model, *splits.val, tokenizer)
            writer.add_scalar("val/bits_per_character", val_bpc, step)
            history.append(
                {
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_loss": step_loss,
                    "val_bpc": val_bpc,
                    "minutes": (time.time() - started) / 60,
                }
            )
            (results_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
            LOGGER.info("step %d: validation %.4f bits per character", step, val_bpc)
            if val_bpc < best_bpc:
                best_bpc, evals_without_improvement = val_bpc, 0
                checkpoint(checkpoint_dir / f"{run_name}_best.pt", step, best_bpc, with_optimizer=False)
            else:
                evals_without_improvement += 1
                if patience and evals_without_improvement >= patience:
                    LOGGER.info("Stopping: no improvement in %d evaluations.", patience)
                    break

    checkpoint(checkpoint_dir / f"{run_name}_last.pt", step, best_bpc, with_optimizer=True)
    best = load_checkpoint_file(checkpoint_dir / f"{run_name}_best.pt", device)
    model.load_state_dict(best["model_state_dict"])
    test_bpc = validation_score(model, *splits.test, tokenizer)
    summary = {
        "parameters": model.count_parameters(),
        "tokens_seen": step * tokens_per_step,
        "best_val_bpc": best_bpc,
        "test_bpc": test_bpc,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    writer.add_scalar("test/bits_per_character", test_bpc, 0)
    writer.close()
    LOGGER.info("best validation %.4f, test %.4f bits per character", best_bpc, test_bpc)


if __name__ == "__main__":
    main()
