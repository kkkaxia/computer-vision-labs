"""Draws threshold.gif: what happens to the boxes on one labelled photo when the confidence threshold goes up.

python labs/10_detection/animate.py
"""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from cvlabs import detection, pixels
from cvlabs import style as kz

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data"
PHOTO, NUMBER = "golders_green_road.jpg", 142472  # file and number of the photo in COCO
THRESHOLDS = np.arange(2, 91) / 100
FIRST, STEP, LAST = 1400, 80, 2600  # how long the first, a middle and the last frame stay, in milliseconds
VIEW = (190, 640, 450, 310)  # left, right, bottom, top: the part of the photo with the street
CORRECT, WRONG, MISSED = kz.SERIES[2], kz.SERIES[1], "#5ec8ff"


def frame(photo: np.ndarray, found: detection.Detections, truth: detection.Detections, threshold: float) -> Image.Image:
    kept = found.above(threshold)
    hit = detection.match(kept, truth)
    missed = truth.pick(~detection.match(truth, kept.pick(hit)))

    fig = Figure(figsize=(9, 4.5), dpi=100)  # not pyplot, which doubles the size on some screens
    canvas = FigureCanvasAgg(fig)
    fig.text(
        0.025, 0.925, "A higher threshold removes wrong boxes and correct ones", fontsize=17, fontweight="semibold"
    )
    ax = fig.add_axes((0.025, 0.27, 0.95, 0.95 * 9 / 4.5 * 140 / 450))
    kz.picture(ax, photo, interpolation="bicubic")
    for x1, y1, x2, y2 in missed.boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=MISSED, linewidth=1.8, linestyle=":"))
    detection.draw(ax, kept.pick(hit), color=CORRECT, size=8, names=False)
    detection.draw(ax, kept.pick(~hit), color=WRONG, size=8, names=False)
    ax.set(xlim=VIEW[:2], ylim=VIEW[2:])

    fig.text(0.025, 0.165, "confidence threshold", fontsize=11, color=kz.MUTED)
    fig.text(0.025, 0.05, f"{threshold:.2f}", fontsize=24, fontfamily=kz.MONO)
    bar = fig.add_axes((0.135, 0.05, 0.3, 0.09))
    bar.plot([0, 1], [0, 0], color=kz.QUIET, linewidth=4, solid_capstyle="round")
    bar.plot([0, threshold], [0, 0], color=kz.INK, linewidth=4, solid_capstyle="round")
    bar.plot(threshold, 0, "o", color=kz.INK, markersize=11)
    bar.set(xlim=(-0.03, 1.03), ylim=(-1, 1))
    bar.set_axis_off()
    counts = (("correct", hit.sum(), CORRECT), ("wrong", (~hit).sum(), WRONG), ("missed", len(missed), MISSED))
    for i, (name, count, color) in enumerate(counts):
        x = 0.52 + i * 0.165
        fig.patches.append(Rectangle((x, 0.06), 0.012, 0.13, transform=fig.transFigure, facecolor=color))
        fig.text(x + 0.024, 0.05, f"{count}", fontsize=24, fontfamily=kz.MONO)
        fig.text(x + 0.024, 0.165, name, fontsize=11, color=kz.MUTED)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy())


def main() -> None:
    kz.use()
    photo = pixels.read(DATA / PHOTO)
    truth, _ = detection.read_labels(DATA / "coco_people_and_cars.csv")[NUMBER]
    # The network runs once: suppression starts from the best box, so a higher threshold only cuts the end of the list.
    found = detection.Detector("s")(photo, THRESHOLDS[0]).only("person", "car")
    frames = [frame(photo, found, truth, threshold) for threshold in THRESHOLDS]
    palette = frames[0].quantize(256, method=Image.Quantize.MEDIANCUT, kmeans=3)
    small = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in frames]
    times = [FIRST, *[STEP] * (len(small) - 2), LAST]
    small[0].save(
        HERE / "threshold.gif", save_all=True, append_images=small[1:], duration=times, loop=0, optimize=False
    )
    print(f"{len(small)} frames, {sum(times) / 1000:.1f} s, {(HERE / 'threshold.gif').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
