"""Lab 5: naming shapes by their outline and textures by their histogram.

python labs/05_shapes/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from cvlabs import filters, intensity, morphology, report, shapes, synthetic, textures
from cvlabs import style as kz

HERE = Path(__file__).parent
NOISE = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]
CLEANING = {
    "median 5x5": lambda x: morphology.threshold(filters.median(x, 5), 127, dark_objects=True),
    "opening and closing 5x5": lambda x: morphology.clean(morphology.threshold(x, 127, dark_objects=True), 5),
    "no cleaning": lambda x: morphology.threshold(x, 127, dark_objects=True),
}


def upright_name(shape: shapes.Shape) -> str:
    """Name from the upright bounding box, as in the first version of the lab."""
    _, _, width, height = shape.box
    return shapes.name_shape(shape.corners, shape.circularity, 1.0 if 0.9 <= width / height <= 1.1 else 2.0)


def named_correctly(mask: np.ndarray, truth: list[synthetic.Drawn], name=lambda shape: shape.name) -> int:
    found = [shapes.describe(c) for c in shapes.find_contours(mask, 200)]
    return sum(name(shape) == synthetic.nearest(truth, shape.center).name for shape in found)


def accuracy(boards: int = 40) -> dict:
    """Share of shapes named correctly on random boards, 15 shapes each."""
    rng = np.random.default_rng(5)
    clean = [synthetic.board(rng) for _ in range(boards)]
    total = sum(len(truth) for _, truth in clean)
    masks = [(CLEANING["no cleaning"](picture), truth) for picture, truth in clean]
    by_noise = {name: [] for name in CLEANING}
    for share in NOISE:
        noisy = [(filters.add_salt_and_pepper(picture, share, rng), truth) for picture, truth in clean]
        for name, method in CLEANING.items():
            by_noise[name].append(sum(named_correctly(method(p), truth) for p, truth in noisy) / total)
    return {
        "shapes": total,
        "rotated_rectangle": sum(named_correctly(m, truth) for m, truth in masks) / total,
        "upright_box": sum(named_correctly(m, truth, upright_name) for m, truth in masks) / total,
        "noise_share": NOISE,
        "by_cleaning": by_noise,
    }


def texture_accuracy(size: int = 64) -> dict[str, dict[str, float]]:
    """Reference histogram from the left half of each texture, tiles for the test from the right half."""
    samples = {"brick": data.brick(), "grass": data.grass(), "gravel": data.gravel()}
    results = {}
    for method in (textures.brightness_histogram, textures.pattern_histogram):
        known = {name: method(image[:, :256]) for name, image in samples.items()}
        scores = {}
        for light, (gain, bias) in {"same light": (1.0, 0), "other light": (0.8, 30)}.items():
            hits = [
                max(known, key=lambda k: textures.similarity(known[k], method(tile))) == name  # noqa: B023
                for name, image in samples.items()
                for tile in textures.tiles(intensity.linear(image[:, 256:], gain, bias), size)
            ]
            scores[light] = float(np.mean(hits))
        results[method.__name__] = scores
    return results


def main() -> None:
    kz.use()
    results = {"shapes": accuracy(), "textures": texture_accuracy()}
    rng = np.random.default_rng(11)
    picture, _ = synthetic.board(rng)
    noisy = filters.add_salt_and_pepper(picture, 0.1, rng)

    fig = plt.figure(figsize=(12.5, 5.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.16)
    ax = fig.add_subplot(grid[0])
    kz.picture(ax, noisy, "10% noise, outlines after a 5x5 median")
    for contour in shapes.find_contours(CLEANING["median 5x5"](noisy), 200):
        shape = shapes.describe(contour)
        x, y, width, height = shape.box
        side = "bottom" if y < 60 else "top"  # keeps the labels of the first row away from the tag
        kz.box(ax, x - 3, y - 3, width + 6, height + 6, shape.name, size=7.5, label_side=side)
    first = ax

    ax = fig.add_subplot(grid[1])
    for values, color in zip(results["shapes"]["by_cleaning"].values(), [*kz.SERIES[:2], kz.QUIET], strict=True):
        ax.plot([n * 100 for n in NOISE], [v * 100 for v in values], color=color, marker="o", markersize=5)
    ax.annotate("median 5x5", (20, 97), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.annotate("opening and\nclosing 5x5", (10, 45), xytext=(-6, -26), textcoords="offset points", ha="right")
    ax.annotate("no cleaning", (20, 73), xytext=(6, 8), textcoords="offset points")
    ax.set(xlabel="damaged pixels, %", ylabel="shapes named correctly, %", ylim=(0, 108), xlim=(-1, 31))
    ax.grid(axis="y")
    kz.heading(
        fig,
        "Under salt-and-pepper noise, a median before the threshold beats morphology after it",
        f"{results['shapes']['shapes']} random shapes with known names. Rules: corners, circularity, side ratio.",
        x=first.get_position().x0,
        y=0.9,
    )
    kz.save(fig, HERE / "figure.png")
    report.save(HERE, results)


if __name__ == "__main__":
    main()
