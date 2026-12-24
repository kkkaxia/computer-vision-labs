"""Lab 4: corners, ORB keypoints and matching after rotation and scaling.

python labs/04_keypoints/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch
from skimage import data

from cvlabs import geometry, keypoints, report, synthetic
from cvlabs import style as kz
from cvlabs.pixels import to_gray

HERE = Path(__file__).parent
ANGLES = [0, 15, 30, 45, 60, 75, 90, 120, 150, 180]
SCALES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]


def compare(photo: np.ndarray, angle: float, scale: float) -> dict:
    """Match the photo with its rotated and scaled copy. The transform is known, so every match can be checked."""
    first = keypoints.orb(to_gray(photo))
    copy = geometry.rotate(photo, angle, scale)
    second = keypoints.orb(to_gray(copy))
    pairs, _ = keypoints.match(first, second)
    a, b = first.points[pairs[:, 0]], second.points[pairs[:, 1]]
    good = keypoints.correct(a, b, geometry.rotation_matrix(photo, angle, scale))
    return {"copy": copy, "a": a, "b": b, "good": good}


def corners() -> dict[str, float]:
    """Corners of a tilted chessboard: how many are found and how far they are from the truth."""
    view, truth = synthetic.chessboard()
    found = keypoints.shi_tomasi(view, count=0, quality=0.2, distance=10)
    error = lambda points: np.linalg.norm(truth[:, None] - points[None], axis=2).min(axis=1)  # noqa: E731
    whole, exact = error(found), error(keypoints.refine(view, found))
    return {
        "true_corners": len(truth),
        "found_within_2px": int((whole <= 2).sum()),
        "mean_error_px": float(whole[whole <= 2].mean()),
        "mean_error_px_refined": float(exact[whole <= 2].mean()),
    }


def main() -> None:
    kz.use()
    photo = data.coffee()
    turned = {a: compare(photo, a, 1.0) for a in ANGLES}
    scaled = {s: compare(photo, 30, s) for s in SCALES}

    fig = plt.figure(figsize=(12.5, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.7, 1], wspace=0.05, hspace=0.24)
    view = scaled[0.4]
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    kz.picture(left, photo, "photo")
    kz.picture(right, view["copy"], "rotated by 30 degrees, scale 0.4")
    for color, group in ((kz.AMBER, view["good"]), ("#5ec8ff", ~view["good"])):
        for a, b in zip(view["a"][group][:28], view["b"][group][:28], strict=True):
            fig.add_artist(
                ConnectionPatch(b, a, "data", "data", axesA=right, axesB=left, color=color, lw=0.9, alpha=0.9)
            )
        left.plot(*view["a"][group][:28].T, "o", color=color, markersize=3.5)
        right.plot(*view["b"][group][:28].T, "o", color=color, markersize=3.5)

    below = grid[1, :].subgridspec(1, 2, wspace=0.16)
    for i, (results, label) in enumerate(
        [(turned, "rotation, degrees"), (scaled, "scale of the copy (rotated by 30 degrees)")]
    ):
        ax = fig.add_subplot(below[i])
        xs = list(results)
        ax.plot(xs, [len(r["good"]) for r in results.values()], color=kz.QUIET, marker="o", markersize=5)
        ax.plot(xs, [r["good"].sum() for r in results.values()], color=kz.SERIES[1], marker="o", markersize=5)
        ax.set(xlabel=label, ylim=(0, 540))
        ax.grid(axis="y")
        if i:
            ax.invert_xaxis()
            ax.set_xticks([1, 0.8, 0.6, 0.4])
            ax.set_yticklabels([])
            ax.annotate("all matches", (0.4, 146), xytext=(0, 9), textcoords="offset points", ha="center", color=kz.INK)
            ax.annotate("correct", (0.5, 131), xytext=(-6, -18), textcoords="offset points", ha="right", color=kz.INK)
        else:
            ax.set_ylabel("matches")
            ax.set_xticks([0, 45, 90, 135, 180])
    share = {s: scaled[s]["good"].mean() for s in SCALES}
    kz.heading(
        fig,
        "The number of matches hides how many of them are wrong",
        "ORB, 500 points. Orange lines are correct, blue ones are not. "
        f"At scale 0.4 there are {len(view['good'])} matches, but only {share[0.4]:.0%} show the same place.",
        x=left.get_position().x0,
        y=0.925,
    )
    kz.save(fig, HERE / "figure.png")

    summary = lambda rows: {k: {"matches": len(r["good"]), "correct": int(r["good"].sum())} for k, r in rows.items()}  # noqa: E731
    report.save(HERE, {"rotation": summary(turned), "scale_at_30_degrees": summary(scaled), "chessboard": corners()})


if __name__ == "__main__":
    main()
