"""Lab 3: blur, noise removal, sharpening and cleaning of binary pictures.

python labs/03_filters/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from cvlabs import filters, morphology, report
from cvlabs import style as kz
from cvlabs.pixels import crop

HERE = Path(__file__).parent
SHARES = [0.02, 0.05, 0.1, 0.16, 0.2, 0.3, 0.4, 0.5]  # share of damaged pixels
METHODS = {
    "median 3x3": lambda x: filters.median(x, 3),
    "median 5x5": lambda x: filters.median(x, 5),
    "gaussian 5x5": lambda x: filters.gaussian(x, 5),
}


def noise_curves(photo: np.ndarray) -> dict[str, list[float]]:
    """PSNR of every method for growing noise. The same damaged picture goes to all of them."""
    rng = np.random.default_rng(3)
    curves = {name: [] for name in ["no filter", *METHODS]}
    for share in SHARES:
        noisy = filters.add_salt_and_pepper(photo, share, rng)
        curves["no filter"].append(filters.psnr(photo, noisy))
        for name, method in METHODS.items():
            curves[name].append(filters.psnr(photo, method(noisy)))
    return curves


def cleaning(rng: np.random.Generator) -> dict[str, dict[str, float]]:
    """Order of morphological operations on a noisy binary picture with a known answer."""
    truth = np.where(data.horse(), 0, 255).astype(np.uint8)
    noisy = filters.add_salt_and_pepper(truth, 0.1, rng)
    variants = {
        "noisy": noisy,
        "opening, then closing": morphology.clean(noisy, 3),
        "closing, then opening": morphology.opened(morphology.closed(noisy, 3), 3),
        "median 5x5": filters.median(noisy, 5),
    }
    return {
        name: {"objects": morphology.count_objects(mask), "overlap": morphology.overlap(mask, truth)}
        for name, mask in variants.items()
    }


def main() -> None:
    kz.use()
    photo = data.coffee()
    curves = noise_curves(photo)
    noisy = filters.add_salt_and_pepper(photo, 0.16, np.random.default_rng(3))

    fig = plt.figure(figsize=(12.5, 5.2))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.28, 2.1], wspace=0.06, hspace=0.16)
    detail = lambda image: crop(image, 190, 170, 196, 240)  # noqa: E731
    for i, (name, image) in enumerate(
        [("16% noise", noisy), *((name, method(noisy)) for name, method in METHODS.items())]
    ):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        kz.picture(ax, detail(image), name, dark=name != "16% noise")
    ax = fig.add_subplot(grid[:, 3])
    labels = {
        "median 3x3": (2, (4, 8)),
        "median 5x5": (6, (4, 8)),
        "gaussian 5x5": (4, (6, 8)),
        "no filter": (4, (6, 8)),
    }
    for (name, values), color in zip(curves.items(), [kz.QUIET, *kz.SERIES], strict=False):
        ax.plot([s * 100 for s in SHARES], values, color=color, marker="o", markersize=5)
        i, offset = labels[name]
        ax.annotate(name, (SHARES[i] * 100, values[i]), xytext=offset, textcoords="offset points", color=kz.INK)
    ax.set(xlabel="damaged pixels, %", ylabel="PSNR, dB (higher is better)", xlim=(0, 52), ylim=(5, 32))
    ax.grid(axis="y")
    kz.heading(
        fig,
        "The larger median wins only when the noise is heavy",
        "Salt-and-pepper noise. Up to 20% of damaged pixels the 3x3 median keeps more detail, "
        "the Gaussian filter only smears the dots.",
        x=fig.axes[0].get_position().x0,
        y=0.93,
    )
    kz.save(fig, HERE / "figure.png")

    blurred = filters.gaussian(photo, 7)
    report.save(
        HERE,
        {
            "noise_share": SHARES,
            "psnr": curves,
            "sharpening_psnr": {
                "blurred 7x7": filters.psnr(photo, blurred),
                "sharpened with 3x3 kernel": filters.psnr(photo, filters.sharpen(blurred)),
                "unsharp mask": filters.psnr(photo, filters.unsharp_mask(blurred)),
            },
            "cleaning": cleaning(np.random.default_rng(3)),
        },
    )


if __name__ == "__main__":
    main()
