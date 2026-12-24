"""Lab 1: a picture as an array of numbers.

python labs/01_pixels/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from skimage import data

from cvlabs import pixels, report
from cvlabs import style as kz

HERE = Path(__file__).parent
ACCENT = (181, 71, 15)


def main() -> None:
    kz.use()
    photo = data.coffee()
    panels = {
        "original": photo,
        "crop [100:300, 150:450]": pixels.crop(photo, 100, 150, 200, 300),
        "20 px border": pixels.add_border(photo, 20, ACCENT),
        "red and blue swapped": pixels.swap_channels(photo),
        "gray": pixels.to_gray(photo),
        "negative": pixels.negative(photo),
        "red channel": pixels.keep_channel(photo, 0),
        "blue channel": pixels.keep_channel(photo, 2),
    }
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5), gridspec_kw={"wspace": 0.06, "hspace": 0.2})
    for ax, (name, image) in zip(axes.flat, panels.items(), strict=True):
        kz.picture(ax, image, name, dark=name != "red and blue swapped")
    kz.heading(
        fig,
        "A file opened with the wrong channel order gives no error, only wrong colours",
        "OpenCV stores pixels as blue, green, red. Most other tools expect red, green, blue.",
        x=axes[0, 0].get_position().x0,
        y=0.94,
    )
    kz.save(fig, HERE / "figure.png")

    rows, cols, channels = photo.shape
    report.save(
        HERE, {"rows": rows, "columns": cols, "channels": channels, "mean_rgb": photo.mean(axis=(0, 1)).tolist()}
    )


if __name__ == "__main__":
    main()
