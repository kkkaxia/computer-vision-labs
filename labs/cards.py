"""Draws the pictures for the table in the main README: one per lab, all of the same size.

python labs/cards.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from skimage import data

from cvlabs import detection, edges, filters, geometry, intensity, keypoints, matting, pixels, report, shapes, synthetic
from cvlabs import style as kz
from cvlabs.morphology import threshold

LABS = Path(__file__).parent
OUT = LABS.parent / "docs" / "cards"
WIDTH, HEIGHT = 900, 600


def fill(image: np.ndarray, focus: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Scale and trim a picture so that it fills a card; focus is the point (x, y) to keep in view."""
    rows, cols = image.shape[:2]
    scale = max(WIDTH / cols, HEIGHT / rows)
    big = cv2.resize(image, (round(cols * scale), round(rows * scale)), interpolation=cv2.INTER_CUBIC)
    left = int(np.clip(focus[0] * big.shape[1] - WIDTH / 2, 0, big.shape[1] - WIDTH))
    top = int(np.clip(focus[1] * big.shape[0] - HEIGHT / 2, 0, big.shape[0] - HEIGHT))
    return big[top : top + HEIGHT, left : left + WIDTH]


def before_after(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Left half of one picture next to the right half of the other, with a thin line between them."""
    before, after = (fill(x if x.ndim == 3 else np.dstack([x] * 3)) for x in (before, after))
    joined = np.hstack([before[:, : WIDTH // 2], after[:, WIDTH // 2 :]])
    joined[:, WIDTH // 2 - 2 : WIDTH // 2 + 2] = (246, 241, 230)
    return joined


def card(name: str, image: np.ndarray, draw=None) -> None:
    fig = plt.figure(figsize=(WIDTH / 150, HEIGHT / 150))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, cmap="gray")
    ax.set_axis_off()
    if draw:
        draw(ax)
    ax.set(xlim=(0, image.shape[1]), ylim=(image.shape[0], 0))
    fig.savefig(OUT / f"{name}.jpg", dpi=150, pil_kwargs={"quality": 88})
    plt.close(fig)


def main() -> None:
    kz.use()
    OUT.mkdir(parents=True, exist_ok=True)
    cup = data.coffee()
    card("01_pixels", before_after(cup, pixels.swap_channels(cup)))

    hazy = intensity.add_haze(pixels.to_gray(cup), 0.75)
    card("02_intensity", before_after(hazy, intensity.equalize(hazy)))

    noisy = filters.add_salt_and_pepper(cup, 0.2, np.random.default_rng(3))
    card("03_filters", before_after(noisy, filters.median(noisy, 5)))

    copy = geometry.rotate(cup, 30, 0.9)
    first, second = keypoints.orb(pixels.to_gray(cup)), keypoints.orb(pixels.to_gray(copy))
    pairs, _ = keypoints.match(first, second)
    a, b = first.points[pairs[:, 0]], second.points[pairs[:, 1]]
    good = keypoints.correct(a, b, geometry.rotation_matrix(cup, 30, 0.9))
    left = 145  # both views are trimmed to 300 columns, so that the pair fits a card
    seen = ((a[:, 0] > left) & (a[:, 0] < left + 300)) & ((b[:, 0] > left) & (b[:, 0] < left + 300))

    def lines(ax):
        for color, group in ((kz.AMBER, seen & good), ("#5ec8ff", seen & ~good)):
            for start, end in zip(a[group][:50] - (left, 0), b[group][:50] - (left - 300, 0), strict=True):
                ax.plot(*zip(start, end, strict=True), color=color, linewidth=0.8)

    card("04_keypoints", np.hstack([cup[:, left : left + 300], copy[:, left : left + 300]]), lines)

    board, _ = synthetic.board(np.random.default_rng(11), rows=2, cols=3, cell=200)
    dirty = filters.add_salt_and_pepper(board, 0.08, np.random.default_rng(1))

    def names(ax):
        for contour in shapes.find_contours(threshold(filters.median(dirty, 5), 127, dark_objects=True), 200):
            shape = shapes.describe(contour)
            x, y, width, height = shape.box
            kz.box(ax, x, y, width, height, shape.name, size=7)

    card("05_shapes", dirty, names)

    coins = fill(np.dstack([data.coins()] * 3), (0.62, 0.3))
    found = edges.circles(pixels.to_gray(coins), 30, distance=70, radius=(28, 78))
    card(
        "06_edges",
        coins,
        lambda ax: [ax.add_patch(Circle(c[:2], c[2], fill=False, ec=kz.AMBER, lw=1.8)) for c in found],
    )

    photo = data.stereo_motorcycle()[0]
    colors = (plt.get_cmap("inferno")(matting.depth(photo))[..., :3] * 255).astype(np.uint8)
    card("08_cutout", before_after(photo, colors))

    street = cv2.cvtColor(cv2.imread(str(LABS.parent / "data" / "singapore_buses.jpg")), cv2.COLOR_BGR2RGB)[40:466]

    def boxes(ax):
        seen = detection.Detector("s")(street, 0.6)
        for (x1, y1, x2, y2), score, label in zip(seen.boxes, seen.scores, seen.labels, strict=True):
            kz.box(ax, x1, y1, x2 - x1, y2 - y1, f"{detection.CLASSES[label]} {score:.2f}", size=6)

    card("10_detection", street, boxes)
    training_cards()


def training_cards() -> None:
    """Cards of labs 9 and 11 come from the saved results, so no network has to be trained again."""
    chosen = report.load(LABS / "09_classification")
    recall = chosen["test"][chosen["chosen"]]["recall_by_class"]
    results = report.load(LABS / "11_overfitting")["variants"]
    start, more = results["start: 1000 pictures"], results["4000 pictures"]
    for name, draw in (
        ("09_classification", lambda ax: _bars(ax, recall)),
        ("11_overfitting", lambda ax: _gap(ax, start, more)),
    ):
        fig, ax = plt.subplots(figsize=(WIDTH / 150, HEIGHT / 150))
        draw(ax)
        fig.savefig(OUT / f"{name}.jpg", dpi=150, pil_kwargs={"quality": 92})
        plt.close(fig)


def _bars(ax, recall: dict[str, float]) -> None:
    order = sorted(recall, key=recall.get, reverse=True)
    kz.hbar(ax, order, [recall[name] * 100 for name in order], highlight=order[-1:], fmt="{:.0f}%")
    ax.set_title("recognised by class", loc="left", fontsize=11, color=kz.MUTED)
    ax.figure.subplots_adjust(left=0.2, right=0.97, top=0.9, bottom=0.03)


def _gap(ax, start: dict, more: dict) -> None:
    for x, run in enumerate((start, more)):
        fitted, new = run["train_accuracy"] * 100, run["validation_accuracy"] * 100
        ax.plot([x, x], [new, fitted], color=kz.QUIET, linewidth=6, solid_capstyle="butt")
        ax.plot(x, fitted, "o", color=kz.SERIES[0], markersize=13)
        ax.plot(x, new, "o", color=kz.SERIES[1], markersize=13)
        for value in (fitted, new):
            ax.annotate(f"{value:.1f}%", (x, value), xytext=(13, 0), textcoords="offset points", va="center_baseline")
    ax.annotate("training", (0, start["train_accuracy"] * 100), xytext=(-13, 0), textcoords="offset points", ha="right",
                va="center_baseline", color=kz.MUTED)  # fmt: skip
    ax.annotate("new pictures", (0, start["validation_accuracy"] * 100), xytext=(-13, 0), textcoords="offset points",
                ha="right", va="center_baseline", color=kz.MUTED)  # fmt: skip
    ax.set(xlim=(-0.75, 1.6), ylim=(76, 101), yticks=[])
    ax.set_xticks([0, 1], ["1000 pictures", "4000 pictures"], color=kz.INK)
    ax.spines["left"].set_visible(False)
    ax.figure.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.12)


if __name__ == "__main__":
    main()
