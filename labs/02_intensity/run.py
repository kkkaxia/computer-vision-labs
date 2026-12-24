"""Lab 2: brightness, contrast, histogram equalisation and rotation.

python labs/02_intensity/run.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data

from cvlabs import geometry, intensity, report
from cvlabs import style as kz
from cvlabs.pixels import to_gray

HERE = Path(__file__).parent
ACCENT = (217, 86, 11)


def main() -> None:
    kz.use()
    photo = data.coffee()
    gray = to_gray(photo)

    wrapped = photo + np.uint8(80)  # uint8 arithmetic starts again from 0 after 255
    brighter = intensity.linear(photo, bias=80)
    absolute = cv2.convertScaleAbs(photo, alpha=1.35, beta=-40)
    mirrored = (absolute != intensity.linear(photo, 1.35, -40)).any(axis=2)
    marked = np.dstack([gray] * 3)
    marked[mirrored] = ACCENT
    hazy = intensity.add_haze(gray, 0.75)
    restored = intensity.equalize(hazy)

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 5), gridspec_kw={"wspace": 0.06, "hspace": 0.2})
    for ax, (name, image, correct) in zip(
        axes.flat,
        [
            ("photo + 80, uint8", wrapped, False),
            ("+ 80 with limits", brighter, True),
            ("hazy, contrast 25%", hazy, True),
            ("rotated by 45 degrees", geometry.rotate(photo, 45), True),
            ("convertscaleabs(1.35, -40)", absolute, False),
            (f"pixels it got wrong: {mirrored.mean():.0%}", marked, False),
            ("hazy, equalised", restored, True),
            ("thumbnail 200 px", geometry.thumbnail(photo, 200), True),
        ],
        strict=True,
    ):
        kz.picture(ax, image, name, dark=correct)
    kz.heading(
        fig,
        "Two one-line operations that damage a photo without any error",
        "Adding to uint8 wraps values above 255 to black. convertScaleAbs with a negative bias brightens dark pixels.",
        x=axes[0, 0].get_position().x0,
        y=0.94,
    )
    kz.save(fig, HERE / "figure.png")

    report.save(
        HERE,
        {
            "pixels_wrapped_by_plus_80": float((wrapped != brighter).any(axis=2).mean()),
            "pixels_wrong_after_convertScaleAbs": float(mirrored.mean()),
            "tonal_range": {
                "photo": intensity.tonal_range(gray),
                "photo_equalised": intensity.tonal_range(intensity.equalize(gray)),
                "hazy": intensity.tonal_range(hazy),
                "hazy_equalised": intensity.tonal_range(restored),
            },
        },
    )


if __name__ == "__main__":
    main()
