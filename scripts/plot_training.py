import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, default=Path("runs/baseline_seed42"), nargs="?")
    args = parser.parse_args()
    with (args.run / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No completed epochs to plot")
    epochs = [int(r["epoch"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split in ("train", "val"):
        axes[0].plot(epochs, [float(r[f"{split}_loss"]) for r in rows], label=split)
        axes[1].plot(epochs, [float(r[f"{split}_f1"]) for r in rows], label=split)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Changed-class F1")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(args.run / "learning_curves.png", dpi=160)
    print(args.run / "learning_curves.png")
