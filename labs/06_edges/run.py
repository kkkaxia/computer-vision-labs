"""Lab 6: edges, straight lines and counting coins.

python labs/06_edges/run.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from skimage import data

from cvlabs import edges, filters, morphology, report, shapes, synthetic
from cvlabs import style as kz
from cvlabs.pixels import to_gray

HERE = Path(__file__).parent
COINS = 24  # counted by eye
VOTES = list(range(10, 65, 5))


def main() -> None:
    kz.use()
    photo = cv2.resize(data.coins(), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    counts = {v: len(edges.circles(photo, v, distance=60, radius=(24, 60))) for v in VOTES}
    found = edges.circles(photo, 25, distance=60, radius=(24, 60))

    smooth = filters.median(photo, 7)
    level = morphology.otsu(smooth)
    mask = morphology.closed(morphology.threshold(smooth, level), 9)
    outlines = shapes.find_contours(mask, 800)

    fig = plt.figure(figsize=(12.5, 3.75))
    grid = fig.add_gridspec(1, 4, width_ratios=[1.27, 1.27, 0.12, 1.15], wspace=0.06)
    first = fig.add_subplot(grid[0])
    kz.picture(first, photo, f"hough transform: {len(found)}")
    for x, y, radius in found:
        first.add_patch(Circle((x, y), radius, fill=False, edgecolor=kz.AMBER, linewidth=2))
    ax = fig.add_subplot(grid[1])
    kz.picture(ax, photo, f"one threshold and contours: {len(outlines)}", dark=False)
    largest = max(outlines, key=cv2.contourArea)
    for outline in outlines:
        points = np.vstack([outline[:, 0], outline[:1, 0]])
        ax.plot(*points.T, color="#5ec8ff" if outline is largest else kz.AMBER, linewidth=2)

    ax = fig.add_subplot(grid[3])
    ax.axhline(COINS, color=kz.MUTED, linewidth=1)
    ax.plot(VOTES, [counts[v] for v in VOTES], color=kz.SERIES[1], marker="o", markersize=5)
    ax.annotate(f"{COINS} coins", (60, COINS), xytext=(0, 5), textcoords="offset points", ha="right", color=kz.INK)
    ax.set(xlabel="votes needed (param2)", ylabel="circles found", ylim=(0, 72))
    ax.grid(axis="y")
    kz.heading(
        fig,
        "Uneven light breaks a single threshold, while voting for circles finds every coin",
        "Blue outline: the bright corner and three coins merged into one region. "
        "Only 20 to 30 votes give the correct number.",
        x=first.get_position().x0,
        y=0.95,
    )
    kz.save(fig, HERE / "figure.png")

    gray = to_gray(data.coffee())
    noisy = filters.add_salt_and_pepper(gray, 0.04, np.random.default_rng(0))
    reference = edges.canny(gray, 50, 150)
    variants = {
        "noisy": edges.canny(noisy, 50, 150),
        "noisy, median 5x5 first": edges.canny(filters.median(noisy, 5), 50, 150),
    }
    board = edges.canny(synthetic.chessboard()[0], 50, 150)
    report.save(
        HERE,
        {
            "coins": {"truth": COINS, "hough_by_votes": counts, "threshold_and_contours": len(outlines), "otsu": level},
            "canny_precision_recall": {name: edges.agreement(found, reference) for name, found in variants.items()},
            "chessboard_segments_by_votes": {votes: len(edges.segments(board, votes)) for votes in (40, 80, 120)},
        },
    )


if __name__ == "__main__":
    main()
