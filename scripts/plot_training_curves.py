"""Re-plot an Ultralytics results.csv as one fully labeled figure (ai/CLAUDE.md §5, B4).

2x3 panels against the epoch number: box, class and DFL loss (train vs validation), precision,
recall, and mAP50 with mAP50-95. Every panel has a title, axis labels and a legend, and a dashed
line marks the best epoch. "Best" follows how Ultralytics picks ``best.pt``: the highest fitness,
which is mAP50-95 in the pinned release (``--map50-weight`` covers releases that also mix in mAP50).

    python scripts/plot_training_curves.py --csv results/training/results.csv \
        --out results/training/curves_labeled.png

With ``--compare`` it draws validation mAP50 of several runs in one panel instead (at most 3):

    python scripts/plot_training_curves.py --out results/training/runs_compared.png --compare \
        "First run=results/training/run1_auto_lr/results.csv" "Final run=results/training/results.csv"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# (title, y label, [(csv column, legend label, color), ...], limit y to 0-1)
PANELS: list[tuple[str, str, list[tuple[str, str, str]], bool]] = [
    ("Box loss", "Loss", [("train/box_loss", "Train", BLUE), ("val/box_loss", "Validation", ORANGE)], False),
    ("Classification loss", "Loss", [("train/cls_loss", "Train", BLUE), ("val/cls_loss", "Validation", ORANGE)], False),
    ("DFL loss (box edges)", "Loss", [("train/dfl_loss", "Train", BLUE), ("val/dfl_loss", "Validation", ORANGE)],
     False),
    ("Precision (validation)", "Precision", [("metrics/precision(B)", "Precision", BLUE)], True),
    ("Recall (validation)", "Recall", [("metrics/recall(B)", "Recall", BLUE)], True),
    ("Mean average precision (validation)", "mAP",
     [("metrics/mAP50(B)", "mAP50", BLUE), ("metrics/mAP50-95(B)", "mAP50-95", ORANGE)], True),
]


def load_results(csv: Path) -> pd.DataFrame:
    """Read results.csv (older releases pad the column names) and check the needed columns."""
    df = pd.read_csv(csv)
    df.columns = df.columns.str.strip()
    missing = [c for c in ["epoch", *(col for p in PANELS for col, _, _ in p[2])] if c not in df.columns]
    if missing:
        sys.exit(f"error: {csv} lacks columns {missing}")
    if df.empty:
        sys.exit(f"error: {csv} has no epochs")
    return df


def best_epoch(df: pd.DataFrame, map50_weight: float = 0.0) -> int:
    """Epoch with the highest fitness = w * mAP50 + (1 - w) * mAP50-95."""
    fitness = map50_weight * df["metrics/mAP50(B)"] + (1 - map50_weight) * df["metrics/mAP50-95(B)"]
    return int(df.loc[fitness.idxmax(), "epoch"])


def plot(df: pd.DataFrame, best: int, out: Path, title: str) -> None:
    """Draw the 2x3 figure and save it."""
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), layout="constrained")
    for ax, (name, ylabel, series, unit) in zip(axes.flat, PANELS, strict=True):
        for col, label, color in series:
            ax.plot(df["epoch"], df[col], color=color, lw=2, label=label, solid_capstyle="round", zorder=3)
            at_best = df.loc[df["epoch"] == best, col]
            ax.plot([best], at_best, "o", ms=8, color=color, mec="white", mew=2, zorder=4)
            if unit:  # one selective label: the value at the best epoch
                ax.annotate(f"{at_best.iloc[0]:.2f}", (best, at_best.iloc[0]), xytext=(9, 7),
                            textcoords="offset points", ha="left", color=INK, fontsize=10, fontweight="bold",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=5)
        ax.axvline(best, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2, label=f"Best epoch ({best})")
        ax.set_title(name, loc="left", fontsize=12, fontweight="bold", color=INK, pad=24)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        if unit:
            ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=1, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        # above the plot area, so it can never cover a line
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=3, labelcolor=MUTED,
                  fontsize=9, columnspacing=1.2, handlelength=1.8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_comparison(runs: list[tuple[str, pd.DataFrame]], out: Path) -> None:
    """Draw validation mAP50 per epoch for up to three runs, marking each run's best epoch."""
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS})
    fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
    for (label, df), color in zip(runs, (ORANGE, MUTED, BLUE), strict=False):
        best, col = best_epoch(df), "metrics/mAP50(B)"
        value = df.loc[df["epoch"] == best, col].iloc[0]
        ax.plot(df["epoch"], df[col], color=color, lw=2, zorder=3,
                label=f"{label}\nsaved epoch {best}: {value:.3f}")
        ax.plot([best], [value], "o", ms=9, color=color, mec="white", mew=2, zorder=4)
    ax.set_title("Validation mAP50 per epoch, by training run", loc="left", fontsize=13, fontweight="bold",
                 color=INK, pad=44)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP50")
    ax.set_ylim(0, 0.8)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, labelcolor=MUTED, fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=Path("results/training/results.csv"), help="Ultralytics results.csv")
    ap.add_argument("--out", type=Path, default=Path("results/training/curves_labeled.png"), help="output PNG")
    ap.add_argument("--title", default="YOLOv8s training on colorid-objects v1", help="figure title")
    ap.add_argument("--map50-weight", type=float, default=0.0, help="weight of mAP50 in the best-epoch fitness (0-1)")
    ap.add_argument("--compare", nargs="+", metavar="LABEL=CSV", help="compare 2 or 3 runs instead (see above)")
    a = ap.parse_args(argv)
    if a.compare:
        pairs = [item.partition("=") for item in a.compare]
        if not 2 <= len(pairs) <= 3 or any(not Path(csv).is_file() for _, _, csv in pairs):
            sys.exit("error: --compare needs 2 or 3 LABEL=CSV items whose CSV files exist")
        plot_comparison([(label, load_results(Path(csv))) for label, _, csv in pairs], a.out)
        print(f"wrote {a.out.as_posix()}")
        return 0
    if not a.csv.is_file():
        sys.exit(f"error: results file not found: {a.csv}")
    df = load_results(a.csv)
    best = best_epoch(df, a.map50_weight)
    plot(df, best, a.out, f"{a.title} ({len(df)} epochs)")
    row = df.loc[df["epoch"] == best].iloc[0]
    print(f"epochs: {len(df)}  best epoch: {best}  mAP50={row['metrics/mAP50(B)']:.4f}  "
          f"mAP50-95={row['metrics/mAP50-95(B)']:.4f}")
    print(f"wrote {a.out.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
