"""Draw the README charts from the saved results, for GitHub's light and dark modes.

    python scripts/charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
THEMES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "ours": "#257de0", "gpt2": "#f47230", "before": "#a8a8a8"},
    "dark": {"surface": "#0d1117", "text": "#efefef", "muted": "#9c9c9c", "grid": "#262c36",
             "ours": "#338ced", "gpt2": "#e76624", "before": "#5f6670"},
}
GPT2_NAMES = {"gpt2": "GPT-2 (124M)", "gpt2-medium": "GPT-2 Medium (355M)", "gpt2-large": "GPT-2 Large (774M)"}


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def style(axes, theme: dict, grid: str) -> None:
    axes.set_facecolor(theme["surface"])
    axes.set_axisbelow(True)
    axes.grid(axis=grid, color=theme["grid"], linewidth=1)
    axes.tick_params(colors=theme["muted"], length=0, labelsize=11)
    for side in axes.spines.values():
        side.set_visible(False)


def title(axes, theme: dict, text: str, detail: str) -> None:
    axes.text(0, 1.14, text, transform=axes.transAxes, color=theme["text"], fontsize=15, fontweight="bold")
    axes.text(0, 1.05, detail, transform=axes.transAxes, color=theme["muted"], fontsize=11)


def draw_results(theme: dict) -> plt.Figure:
    """Every model on the held-out plays, best at the top."""
    gpt2 = read("gpt2_baselines.json")["test"]
    original = read("original_models.json")["test"]
    rows = [(GPT2_NAMES[name], score["bits_per_character"], "gpt2") for name, score in gpt2.items()]
    for name, score in original.items():
        size = name.split("_")[0]
        rows.append((f"Original {size} ({score['parameters'] / 1e6:.0f}M)", score["bits_per_character"], "before"))
    for run, label in (("pretrain", "This model, pretrained"), ("early_modern", "This model, specialized")):
        summary = read(f"{run}/summary.json")
        rows.append((f"{label} ({summary['parameters'] / 1e6:.0f}M)", summary["test_bpc"], "ours"))
    rows.sort(key=lambda row: row[1])

    figure, axes = plt.subplots(figsize=(8.2, 0.5 * len(rows) + 1.3))
    style(axes, theme, grid="x")
    labels, scores, kinds = zip(*rows)
    axes.barh(labels, scores, height=0.6, color=[theme[kind] for kind in kinds])
    for row, score in enumerate(scores):
        axes.text(score + 0.02, row, f"{score:.2f}", va="center", color=theme["text"], fontsize=11, fontweight="bold")
    axes.invert_yaxis()
    axes.set_xlim(0, max(scores) * 1.12)
    axes.set_xticks([])
    axes.tick_params(axis="y", colors=theme["text"], labelsize=11.5)
    title(axes, theme, "Bits per character on held-out Shakespeare", "Lower is better")
    return figure


def draw_training(theme: dict) -> plt.Figure:
    """Validation score while training, against GPT-2 on the same text."""
    figure, axes = plt.subplots(figsize=(8.2, 4))
    style(axes, theme, grid="y")
    tokens, scores = [], []
    for run in ("pretrain", "early_modern"):
        offset = tokens[-1] if tokens else 0.0
        history = read(f"{run}/history.json")
        tokens += [offset + row["tokens"] / 1e6 for row in history]
        scores += [row["val_bpc"] for row in history]
        if run == "pretrain":
            switch = tokens[-1]
    right = tokens[-1] + 75
    axes.plot(tokens, scores, color=theme["ours"], linewidth=2)
    axes.vlines(switch, 1.2, 1.52, color=theme["muted"], linewidth=1, linestyle=(0, (3, 3)))
    axes.text(switch - 8, 1.24, "pretraining", ha="right", color=theme["muted"], fontsize=10)
    axes.text(switch + 8, 1.24, "specialization", ha="left", color=theme["muted"], fontsize=10)
    # names sit where the curve is not: medium's under its line on the left, the others above theirs on the right
    for name, score in read("gpt2_baselines.json")["val"].items():
        level = score["bits_per_character"]
        axes.axhline(level, color=theme["gpt2"], linewidth=1.2)
        if name == "gpt2-medium":
            axes.text(right * 0.02, level - 0.025, GPT2_NAMES[name], va="top", color=theme["gpt2"], fontsize=10)
        else:
            axes.text(right - 6, level + 0.02, GPT2_NAMES[name], ha="right", color=theme["gpt2"], fontsize=10)
    axes.set_xlim(0, right)
    axes.set_ylim(1.2, 2.8)
    axes.set_xlabel("Training tokens (millions)", color=theme["muted"], fontsize=11)
    title(axes, theme, "Validation score while training", "Bits per character on held-out Shakespeare, lower is better")
    return figure


def draw_pipeline(theme: dict) -> plt.Figure:
    """Where the data comes from, and what happens to it."""
    meta = json.loads((ROOT / "data" / "corpus" / "tokens" / "meta.json").read_text(encoding="utf-8"))
    pretrain = read("pretrain/summary.json")
    figure = plt.figure(figsize=(8.4, 2.9))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, 8.4), ylim=(0, 2.9))
    axes.axis("off")
    width, height = 1.42, 0.86

    def box(x: float, y: float, name: str, detail: str, color: str) -> None:
        corner = (x - width / 2, y - height / 2)
        shape = "round,pad=0,rounding_size=0.08"
        axes.add_patch(FancyBboxPatch(corner, width, height, boxstyle=shape, facecolor=theme["surface"],
                                      edgecolor=color, linewidth=1.8))
        axes.text(x, y + 0.2, name, ha="center", va="center", color=theme["text"], fontsize=12, fontweight="bold")
        axes.text(x, y - 0.14, detail, ha="center", va="center", color=theme["muted"], fontsize=10.5, linespacing=1.2)

    def arrow(start: tuple[float, float], end: tuple[float, float], color: str) -> None:
        style = {"arrowstyle": "-|>", "color": color, "linewidth": 1.6, "mutation_scale": 13}
        axes.annotate("", xy=end, xytext=start, arrowprops={**style, "shrinkA": 0, "shrinkB": 1})

    books, old_tokens = meta["early_modern_cleaning"]["books"], meta["early_modern"]["tokens"] / 1e6
    sources = (
        ("Web pages", f"FineWeb-Edu\n{meta['web']['tokens'] / 1e6:.0f}M tokens"),
        ("Old books", f"{books} Gutenberg texts\n{old_tokens:.0f}M tokens"),
        ("TinyShakespeare", "training plays\nonly"),
    )
    for row, (name, detail) in enumerate(sources):
        y = 2.35 - row * 0.92
        box(0.85, y, name, detail, theme["muted"])
        arrow((0.85 + width / 2, y), (2.55 - width / 2, 1.43), theme["muted"])
    seen = pretrain["tokens_seen"] / 1e6
    steps = (
        (2.55, "Cleaning", "drops duplicates\nand leaked text", theme["ours"]),
        (4.2, "Tokenizer", "byte-level BPE\n16,388 tokens", theme["ours"]),
        (5.85, "Pretraining", f"{pretrain['parameters'] / 1e6:.0f}M parameters\n{seen:.0f}M tokens", theme["ours"]),
        (7.5, "Specialization", "Early Modern\nEnglish", theme["ours"]),
    )
    for (x, name, detail, color), following in zip(steps, steps[1:] + ((None,),)):
        box(x, 1.43, name, detail, color)
        if following[0] is not None:
            arrow((x + width / 2, 1.43), (following[0] - width / 2, 1.43), color)
    return figure


def main() -> None:
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    for name, draw in (("pipeline", draw_pipeline), ("results", draw_results), ("training", draw_training)):
        for mode, theme in THEMES.items():
            figure = draw(theme)
            path = ROOT / "docs" / f"{name}_{mode}.png"
            figure.savefig(path, dpi=160, facecolor=theme["surface"], bbox_inches="tight", pad_inches=0.2)
            plt.close(figure)
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
