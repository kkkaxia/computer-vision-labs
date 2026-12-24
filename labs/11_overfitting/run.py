"""Lab 11: overfitting on purpose, then ways to fight it. Needs pip install -e ".[train]", about 6 minutes on a CPU.

python labs/11_overfitting/run.py           # train everything and draw
python labs/11_overfitting/run.py --draw    # only redraw the figure from results.json
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import matplotlib.pyplot as plt
import numpy as np

from cvlabs import fashion, report
from cvlabs import style as kz

HERE = Path(__file__).parent
SEEDS = (1, 2, 3)
BIG = (256, 256)
VARIANTS = {  # name: (model, training pictures, epochs, patience)
    "start: 1000 pictures": (lambda: fashion.dense(BIG), 1000, 40, None),
    "250 pictures": (lambda: fashion.dense(BIG), 250, 40, None),
    "4000 pictures": (lambda: fashion.dense(BIG), 4000, 40, None),
    "dropout 0.2": (lambda: fashion.dense(BIG, dropout=0.2), 1000, 40, None),
    "dropout 0.5": (lambda: fashion.dense(BIG, dropout=0.5), 1000, 40, None),
    "dropout 0.8": (lambda: fashion.dense(BIG, dropout=0.8), 1000, 40, None),
    "stop early, patience 2": (lambda: fashion.dense(BIG), 1000, 40, 2),
    "stop early, patience 10": (lambda: fashion.dense(BIG), 1000, 40, 10),
    "small model, 32 neurons": (lambda: fashion.dense((32,)), 1000, 40, None),
    "L2 penalty 0.001": (lambda: fashion.dense(BIG, l2=0.001), 1000, 40, None),
    "random shifts and turns": (lambda: fashion.dense(BIG, augment=True), 1000, 40, None),
}


def main() -> None:
    kz.use()
    if "--draw" in sys.argv:
        draw(report.load(HERE))
        return
    train, validation, _ = fashion.load()  # the test set is not touched in this lab
    results, curves = {}, {}
    for name, (build, pictures, epochs, patience) in VARIANTS.items():
        sample = train.first(pictures)
        runs = []
        for seed in SEEDS:
            keras.utils.set_random_seed(seed)
            model = build()
            history = fashion.fit(model, sample, validation, epochs, patience=patience)
            # Measured after training, with dropout and augmentation switched off, on the weights that are kept.
            _, fitted = model.evaluate(sample.x, sample.y, batch_size=1024, verbose=0)
            _, held_out = model.evaluate(validation.x, validation.y, batch_size=1024, verbose=0)
            runs.append((fitted, held_out, len(history["loss"])))
            curves.setdefault(name, history)
        fitted, held_out, length = np.mean(runs, axis=0)
        results[name] = {
            "train_accuracy": fitted,
            "validation_accuracy": held_out,
            "validation_spread": float(np.ptp([r[1] for r in runs])),
            "epochs": length,
        }
        print(name, {k: round(float(v), 3) for k, v in results[name].items()}, flush=True)
    start = curves["start: 1000 pictures"]
    saved = {"seeds": len(SEEDS), "variants": results, "start_loss": start["loss"], "start_new_loss": start["val_loss"]}
    report.save(HERE, saved)
    draw(saved)


def draw(saved: dict) -> None:
    """Left: loss of the starting model by epoch. Right: accuracy of every variant."""
    results, known, new = saved["variants"], saved["start_loss"], saved["start_new_loss"]
    fig = plt.figure(figsize=(12.5, 5.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.42)
    ax = fig.add_subplot(grid[0])
    epochs = range(1, len(known) + 1)
    ax.plot(epochs, known, color=kz.QUIET)
    ax.plot(epochs, new, color=kz.SERIES[1])
    best = int(np.argmin(new))
    ax.plot(best + 1, new[best], "o", color=kz.SERIES[1], markeredgecolor=kz.PAPER, markersize=9)
    ax.annotate(f"best epoch: {best + 1}", (best + 1, new[best]), xytext=(4, -20), textcoords="offset points")
    ax.annotate("new pictures", (18, 1.0), ha="center")
    ax.annotate("training pictures", (20, 0.2), ha="left")
    ax.set(xlabel="epoch", ylabel="loss (lower is better)", ylim=(0, max(*known, *new) * 1.05))
    ax.grid(axis="y")
    first = ax

    ax = fig.add_subplot(grid[1])
    order = sorted(results, key=lambda name: results[name]["validation_accuracy"])
    for row, name in enumerate(order):
        fitted, held_out = results[name]["train_accuracy"] * 100, results[name]["validation_accuracy"] * 100
        ax.plot([held_out, fitted], [row, row], color=kz.QUIET, linewidth=3, zorder=1)
        ax.plot(fitted, row, "o", color=kz.QUIET, markersize=8)
        ax.plot(held_out, row, "o", color=kz.SERIES[1], markersize=8)
        ax.annotate(f"{held_out:.1f}", (held_out, row), xytext=(-9, 0), textcoords="offset points", ha="right",
                    va="center_baseline", fontfamily=kz.MONO, fontsize=9)  # fmt: skip
    ax.set_yticks(range(len(order)), order, color=kz.INK)
    ax.set(xlabel="accuracy, %: new pictures (orange) and training pictures (gray)", xlim=(63, 101.5))
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    gain = results["4000 pictures"]["validation_accuracy"] - results["start: 1000 pictures"]["validation_accuracy"]
    kz.heading(
        fig,
        "More pictures help more than any trick against overfitting",
        f"Going from 1000 to 4000 pictures adds {gain * 100:.1f} percentage points. Mean of {saved['seeds']} runs.",
        x=first.get_position().x0,
        y=0.92,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    main()
