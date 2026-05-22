"""Hand-written training loop for decoder-only transformers."""

from __future__ import annotations

import argparse
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

from data.batcher import SequenceBatcher
from data.tokenizer import BPETokenizer, CharTokenizer
from model.config import TransformerConfig
from model.transformer import DecoderTransformer

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:  # pragma: no cover - optional runtime dependency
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
        default=50,
        help="Number of optimizer steps between TensorBoard step logs.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int) -> None:
    """Seed the random generators so that runs are reproducible."""
    random.seed(seed)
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
    except TypeError:  # pragma: no cover - older PyTorch versions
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
    raise ValueError(f"Unsupported tokenizer type: {tokenizer_name}")


def create_batcher(
    tokens: list[int],
    *,
    seq_len: int,
    batch_size: int,
    pad_token_id: int,
    shuffle: bool,
) -> SequenceBatcher:
    """Wrap token ids in a batcher that yields training or evaluation sequences."""
    return SequenceBatcher(
        tokens=tokens,
        seq_len=seq_len,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
        shuffle=shuffle,
    )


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


@torch.no_grad()
def evaluate_model(
    model: DecoderTransformer,
    batcher: SequenceBatcher,
    device: torch.device,
) -> tuple[float, float]:
    """Run one full evaluation pass and summarize it as loss and perplexity."""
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


def save_checkpoint(
    path: Path,
    *,
    model: DecoderTransformer,
    optimizer: torch.optim.Optimizer,
    tokenizer,
    model_config: TransformerConfig,
    training_config: dict[str, Any],
    data_config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Saves the model together with the state needed to reproduce the run."""
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "training_config": training_config,
        "data_config": data_config,
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_state": tokenizer.to_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)


def main() -> None:
    """Coordinates the full training loop from config loading to final evaluation."""
    args = parse_args()
    configure_logging()

    if SummaryWriter is None:
        raise ImportError(
            "TensorBoard is required for training. Install dependencies from requirements.txt."
        )

    raw_config = load_yaml(args.config)
    model_section = dict(raw_config.get("model", {}))
    training_section = dict(raw_config.get("training", {}))
    data_section = dict(raw_config.get("data", {}))

    seed = int(data_section.get("seed", 42))
    set_seed(seed)

    run_name = args.run_name or Path(args.config).stem
    device = detect_device()
    LOGGER.info("Using device: %s", device)

    corpus_path = data_section.get("corpus")
    if corpus_path is None:
        raise ValueError("Config is missing data.corpus.")

    raw_text = read_corpus(corpus_path)
    val_fraction = float(data_section.get("val_fraction", 0.1))
    test_fraction = float(data_section.get("test_fraction", 0.1))
    train_text, val_text, test_text = split_corpus(
        raw_text,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )

    tokenizer_name = str(data_section.get("tokenizer", "char"))
    tokenizer = build_tokenizer(tokenizer_name, train_text, data_section)

    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)
    test_tokens = tokenizer.encode(test_text)

    model_config = TransformerConfig(
        vocab_size=tokenizer.total_vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        **model_section,
    )
    model = DecoderTransformer(model_config).to(device)

    batch_size = int(training_section.get("batch_size", 64))
    train_batcher = create_batcher(
        train_tokens,
        seq_len=model_config.seq_len,
        batch_size=batch_size,
        pad_token_id=tokenizer.pad_token_id,
        shuffle=True,
    )
    val_batcher = create_batcher(
        val_tokens,
        seq_len=model_config.seq_len,
        batch_size=batch_size,
        pad_token_id=tokenizer.pad_token_id,
        shuffle=False,
    )
    test_batcher = create_batcher(
        test_tokens,
        seq_len=model_config.seq_len,
        batch_size=batch_size,
        pad_token_id=tokenizer.pad_token_id,
        shuffle=False,
    )

    max_lr = float(training_section.get("max_lr", 3e-4))
    min_lr = float(training_section.get("min_lr", max_lr / 10.0))
    warmup_steps = int(training_section.get("warmup_steps", 200))
    epochs = int(training_section.get("epochs", 30))
    grad_clip = float(training_section.get("grad_clip", 1.0))
    patience = int(training_section.get("patience", 5))
    weight_decay = float(training_section.get("weight_decay", 0.01))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        weight_decay=weight_decay,
    )

    total_steps = max(epochs * len(train_batcher), 1)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    Path("runs").mkdir(parents=True, exist_ok=True)

    tokenizer_path = checkpoint_dir / f"{run_name}_tokenizer.json"
    tokenizer.save(tokenizer_path)

    writer = SummaryWriter(log_dir=str(Path("runs") / run_name))
    writer.add_scalar("model/parameters", model.count_parameters(), 0)

    best_val_loss = float("inf")
    best_checkpoint_path = checkpoint_dir / f"{run_name}_best.pt"
    epochs_without_improvement = 0
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        epoch_losses: list[float] = []

        progress = tqdm(
            train_batcher,
            total=len(train_batcher),
            desc=f"epoch {epoch}/{epochs}",
        )

        for batch in progress:
            lr = get_lr(global_step, warmup_steps, total_steps, max_lr, min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr

            input_ids = batch.input_ids.to(device)
            targets = batch.targets.to(device)
            mask = batch.mask.to(device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(input_ids, targets=targets, mask=mask)
            if loss is None:
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            global_step += 1
            epoch_losses.append(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

            if global_step % args.log_interval == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/learning_rate", lr, global_step)
                writer.add_scalar("train/grad_norm", float(grad_norm), global_step)

        avg_train_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        val_loss, val_perplexity = evaluate_model(model, val_batcher, device)

        writer.add_scalar("train/epoch_loss", avg_train_loss, epoch)
        writer.add_scalar("train/epoch_perplexity", math.exp(avg_train_loss), epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/perplexity", val_perplexity, epoch)

        LOGGER.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_ppl=%.4f duration=%.2fs",
            epoch,
            avg_train_loss,
            val_loss,
            val_perplexity,
            time.time() - epoch_start,
        )

        metadata = {
            "epoch": epoch,
            "global_step": global_step,
            "run_name": run_name,
            "corpus_path": corpus_path,
            "tokenizer_path": str(tokenizer_path),
            "val_fraction": val_fraction,
            "test_fraction": test_fraction,
            "seed": seed,
            "best_val_loss": min(best_val_loss, val_loss),
        }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                tokenizer=tokenizer,
                model_config=model_config,
                training_config=training_section,
                data_config=data_section,
                metadata=metadata,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            LOGGER.info("Early stopping triggered after %d epochs.", epoch)
            break

    save_checkpoint(
        checkpoint_dir / f"{run_name}_last.pt",
        model=model,
        optimizer=optimizer,
        tokenizer=tokenizer,
        model_config=model_config,
        training_config=training_section,
        data_config=data_section,
        metadata={
            "epoch": epoch,
            "global_step": global_step,
            "run_name": run_name,
            "corpus_path": corpus_path,
            "tokenizer_path": str(tokenizer_path),
            "val_fraction": val_fraction,
            "test_fraction": test_fraction,
            "seed": seed,
            "best_val_loss": best_val_loss,
        },
    )

    if best_checkpoint_path.exists():
        best_checkpoint = load_checkpoint_file(best_checkpoint_path, device)
        model.load_state_dict(best_checkpoint["model_state_dict"])

    test_loss, test_perplexity = evaluate_model(model, test_batcher, device)
    LOGGER.info("test_loss=%.4f test_ppl=%.4f", test_loss, test_perplexity)
    writer.add_scalar("test/loss", test_loss, 0)
    writer.add_scalar("test/perplexity", test_perplexity, 0)
    writer.close()


if __name__ == "__main__":
    main()
