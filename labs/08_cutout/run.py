"""Lab 8: cutting out objects, montage, depth from one photo and the portrait effect.

python labs/08_cutout/run.py    # downloads two networks (32 MB) once
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from cvlabs import matting, report
from cvlabs import style as kz

HERE = Path(__file__).parent


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation: do both maps put the pixels in the same order from near to far?"""
    rank = lambda x: np.argsort(np.argsort(x, kind="stable"))  # noqa: E731
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main() -> None:
    kz.use()
    photo, _, disparity = data.stereo_motorcycle()  # disparity: shift between two cameras, larger = nearer
    cup, scene = data.coffee(), data.rocket()

    mask = matting.alpha(photo)
    closeness = matting.depth(photo)
    measured = np.isfinite(disparity) & (disparity > 0)
    truth = np.full(disparity.shape, np.nan)
    truth[measured] = (disparity[measured] - disparity[measured].min()) / np.ptp(disparity[measured])
    correlation = rank_correlation(closeness[measured], disparity[measured])

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.1), gridspec_kw={"wspace": 0.05, "hspace": 0.16})
    kz.picture(axes[0, 0], photo, "photo")
    kz.picture(axes[0, 1], closeness, "depth guessed from this photo", cmap="inferno", vmin=0, vmax=1)
    kz.picture(axes[0, 2], truth, "depth measured with two cameras", cmap="inferno", vmin=0, vmax=1)
    axes[0, 2].set_facecolor("black")
    kz.picture(axes[1, 0], matting.portrait(photo, mask, closeness), "portrait effect")
    kz.picture(axes[1, 1], (mask * 255).astype(np.uint8), "mask of the object")
    montage = matting.paste(photo, mask, scene, height=0.55, bottom=0.98)
    kz.picture(axes[1, 2], montage, "montage with remains of the shelf", dark=False)
    kz.heading(
        fig,
        "Depth guessed from one photo puts the scene in nearly the same order as two cameras do",
        f"Rank correlation {correlation:.2f}. The background is blurred more, the further away it is.",
        x=axes[0, 0].get_position().x0,
        y=0.93,
    )
    kz.save(fig, HERE / "figure.png")

    cup_mask = matting.alpha(cup)
    unsure = lambda m: float(((m > 0.1) & (m < 0.9)).mean())  # noqa: E731
    report.save(
        HERE,
        {
            "depth_rank_correlation": correlation,
            "measured_pixels": float(measured.mean()),
            "uncertain_mask_pixels": {"cup on a plain table": unsure(cup_mask), "motorcycle in a garage": unsure(mask)},
        },
    )


if __name__ == "__main__":
    main()
