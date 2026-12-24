"""Lab 9: classifying clothes from Fashion-MNIST. Needs pip install -e ".[train]", takes about 10 minutes on a CPU.

python labs/09_classification/run.py
"""

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import keras
import matplotlib.pyplot as plt
import numpy as np

from cvlabs import fashion, report
from cvlabs import style as kz

HERE = Path(__file__).parent
VARIANTS = {  # name: (model, epochs)
    "dense 128, 3 epochs": (lambda: fashion.dense((128,)), 3),
    "dense 128, 10 epochs": (lambda: fashion.dense((128,)), 10),
    "dense 128, 25 epochs": (lambda: fashion.dense((128,)), 25),
    "dense 16, 10 epochs": (lambda: fashion.dense((16,)), 10),
    "dense 512, 10 epochs": (lambda: fashion.dense((512,)), 10),
    "dense 128 + 64, 10 epochs": (lambda: fashion.dense((128, 64)), 10),
    "convolutional, 10 epochs": (fashion.convolutional, 10),
}
BASELINE = "dense 128, 10 epochs"


def main() -> None:
    kz.use()
    train, validation, test = fashion.load()
    results, models = {}, {}
    for name, (build, epochs) in VARIANTS.items():
        keras.utils.set_random_seed(42)
        model = build()
        curves = fashion.fit(model, train, validation, epochs)
        results[name] = {
            "parameters": model.count_params(),
            "train_accuracy": curves["accuracy"][-1],
            "validation_accuracy": curves["val_accuracy"][-1],
        }
        models[name] = model
        print(name, results[name], flush=True)

    # The variants are compared on validation pictures. The test set is used once, for the baseline and the winner.
    best = max(results, key=lambda name: results[name]["validation_accuracy"])
    final = {}
    for name in (BASELINE, best):
        probabilities = fashion.predict(models[name], test)
        predicted = probabilities.argmax(axis=1)
        matrix = fashion.confusion(test.y, predicted)
        wrong = predicted != test.y
        final[name] = {
            "test_accuracy": float(1 - wrong.mean()),
            "recall_by_class": dict(zip(fashion.CLASSES, fashion.recall(matrix).tolist(), strict=True)),
            "confident_mistakes": int((probabilities.max(axis=1)[wrong] > 0.9).sum()),
            "mistakes": int(wrong.sum()),
        }
    draw(final, matrix, test, probabilities)
    report.save(HERE, {"validation": results, "chosen": best, "test": final})


def draw(final: dict, matrix: np.ndarray, test: fashion.Split, probabilities: np.ndarray) -> None:
    """Recall by class for both models, and confident mistakes of the better one."""
    (_, before), (_, after) = final.items()
    order = sorted(fashion.CLASSES, key=lambda c: after["recall_by_class"][c])
    fig = plt.figure(figsize=(12.5, 5.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.14)
    ax = fig.add_subplot(grid[0])
    for row, name in enumerate(order):
        x0, x1 = before["recall_by_class"][name] * 100, after["recall_by_class"][name] * 100
        ax.plot([x0, x1], [row, row], color=kz.QUIET, linewidth=3, zorder=1)
        ax.plot(x0, row, "o", color=kz.SERIES[0], markersize=8)
        ax.plot(x1, row, "o", color=kz.SERIES[1], markersize=8)
    ax.set_yticks(range(10), order, color=kz.INK)
    ax.set(xlabel="recognised in the test set, %", xlim=(50, 101))
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    shirt = before["recall_by_class"][order[0]] * 100, after["recall_by_class"][order[0]] * 100
    left, right = sorted(shirt)
    names = ("dense", "convolutional") if shirt[0] <= shirt[1] else ("convolutional", "dense")
    ax.annotate(names[0], (left, 0), xytext=(-9, 0), textcoords="offset points", ha="right", va="center_baseline")
    ax.annotate(names[1], (right, 0), xytext=(9, 0), textcoords="offset points", va="center_baseline")
    first = ax

    predicted, sure = probabilities.argmax(axis=1), probabilities.max(axis=1)
    worst = np.flatnonzero(predicted != test.y)
    worst = worst[np.argsort(-sure[worst])][:9]
    cells = grid[1].subgridspec(3, 3, wspace=0.06, hspace=0.42)
    for i, index in enumerate(worst):
        ax = fig.add_subplot(cells[i // 3, i % 3])
        ax.imshow(1 - test.x[index], cmap="gray", vmin=0, vmax=1)
        kz.frame(ax)
        ax.set_title(f"{fashion.CLASSES[predicted[index]]}?", fontsize=10, color=kz.ACCENT, pad=3, loc="left")
        ax.set_xlabel(f"labelled {fashion.CLASSES[test.y[index]]}", fontsize=9, color=kz.MUTED, labelpad=2)
    kz.heading(
        fig,
        "Shirts stay the hardest class, also for the convolutional network",
        f"Test accuracy {before['test_accuracy']:.1%} (dense) and {after['test_accuracy']:.1%} (convolutional). "
        "Right: mistakes the better model was most sure of.",
        x=first.get_position().x0,
        y=0.92,
    )
    kz.save(fig, HERE / "figure.png")


if __name__ == "__main__":
    main()
