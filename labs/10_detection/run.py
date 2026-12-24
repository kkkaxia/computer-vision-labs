"""Lab 10: detecting people and cars, and choosing the confidence threshold on labelled photos.

python labs/10_detection/run.py            # downloads 300 photos (about 50 MB) once
python labs/10_detection/run.py --quick    # only the two photos from data/, no evaluation
"""

import csv
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from cvlabs import detection, report
from cvlabs import style as kz
from cvlabs.weights import CACHE

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data"
THRESHOLDS = (0.05, 0.25, 0.7)
PHOTOS = {  # objects labelled by people in COCO
    "singapore_buses": {"person": 5, "car": 4},
    "golders_green_road": {"person": 6, "car": 4},
}


def read(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def labelled_photos() -> dict[int, tuple[detection.Detections, detection.Detections]]:
    """Single objects and crowds for every photo of the evaluation set."""
    rows = defaultdict(list)
    with (DATA / "coco_people_and_cars.csv").open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            x, y, width, height = (float(r[k]) for k in ("x", "y", "width", "height"))
            box = (x, y, x + width, y + height)
            rows[int(r["image"])].append((box, detection.CLASSES.index(r["label"]), r["crowd"] == "1"))
    return {image: (_group(items, False), _group(items, True)) for image, items in rows.items()}


def _group(items: list, crowd: bool) -> detection.Detections:
    chosen = [(box, label) for box, label, is_crowd in items if is_crowd == crowd]
    boxes = np.array([box for box, _ in chosen], np.float32).reshape(-1, 4)
    return detection.Detections(boxes, np.ones(len(chosen), np.float32), np.array([k for _, k in chosen], np.int64))


def download(images: list[int]) -> Path:
    folder = CACHE / "coco_val2017"
    folder.mkdir(parents=True, exist_ok=True)

    def one(image: int) -> None:
        path = folder / f"{image:012d}.jpg"
        if not path.exists():
            urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{path.name}", path)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, images))
    return folder


def evaluate(detector: detection.Detector, *, swap_channels: bool = False) -> dict:
    """Precision and recall for people and cars on all labelled photos."""
    truth = labelled_photos()
    folder = download(list(truth))
    scores, hits, objects = [], [], 0
    for image, (single, crowds) in truth.items():
        photo = read(folder / f"{image:012d}.jpg")
        found = detector(photo[:, :, ::-1] if swap_channels else photo, 0.01, 0.65).only("person", "car")
        hit = detection.match(found, single)
        judged = hit | ~detection.in_crowd(found, crowds)
        scores.append(found.scores[judged])
        hits.append(hit[judged])
        objects += len(single)
    scores, hits = np.concatenate(scores), np.concatenate(hits)
    precision, recall = detection.precision_recall(scores, hits, objects)
    at = {t: int((scores >= t).sum()) - 1 for t in THRESHOLDS}
    return {
        "precision": precision,
        "recall": recall,
        "summary": {
            "photos": len(truth),
            "objects": objects,
            "ap50": detection.average_precision(precision, recall),
            "by_threshold": {t: {"precision": precision[i], "recall": recall[i]} for t, i in at.items()},
        },
    }


def draw(ax, photo: np.ndarray, found: detection.Detections, label: str) -> None:
    kz.picture(ax, photo, label)
    for (x1, y1, x2, y2), score, name in zip(found.boxes, found.scores, found.labels, strict=True):
        text = f"{detection.CLASSES[name]} {score:.2f}"
        kz.box(ax, x1, y1, x2 - x1, y2 - y1, text, size=7, label_side="top" if y1 > 24 else "bottom")
    ax.set(xlim=(0, photo.shape[1]), ylim=(photo.shape[0], 0))


def main() -> None:
    kz.use()
    detectors = {size: detection.Detector(size) for size in ("nano", "s")}
    counts = {}
    for name, labelled in PHOTOS.items():
        photo = read(DATA / f"{name}.jpg")
        counts[name] = {"labelled": labelled}
        for size, detector in detectors.items():
            counts[name][size] = {t: dict(detector(photo, t).only("person", "car").count()) for t in THRESHOLDS}
    if "--quick" in sys.argv:
        print(counts)
        return

    results = {size: evaluate(detector) for size, detector in detectors.items()}
    swapped = evaluate(detectors["nano"], swap_channels=True)["summary"]

    photo = read(DATA / "singapore_buses.jpg")
    fig = plt.figure(figsize=(12.5, 5.1))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.42, 1], wspace=0.17)
    first = fig.add_subplot(grid[0])
    draw(first, photo, detectors["s"](photo, 0.6), "yolox-s, confidence at least 0.6")

    ax = fig.add_subplot(grid[1])
    for (size, result), color in zip(results.items(), (kz.SERIES[0], kz.SERIES[1]), strict=True):
        ax.plot(result["recall"] * 100, result["precision"] * 100, color=color)
        for threshold, point in result["summary"]["by_threshold"].items():
            x, y = point["recall"] * 100, point["precision"] * 100
            ax.plot(x, y, "o", color=color, markeredgecolor=kz.PAPER, markersize=9)
            offset = (-10, -15) if (size, threshold) == ("nano", 0.7) else (8, 4)
            ax.annotate(
                f"{threshold}", (x, y), xytext=offset, textcoords="offset points", fontfamily=kz.MONO, fontsize=9
            )
    ax.annotate("YOLOX-nano", (50, 50), xytext=(-8, -8), textcoords="offset points", ha="right", color=kz.INK)
    ax.annotate("YOLOX-s", (74, 57), xytext=(10, 2), textcoords="offset points", color=kz.INK)
    ax.set(xlabel="recall: found objects, %", ylabel="precision: correct detections, %", xlim=(0, 100), ylim=(0, 103))
    ax.grid(axis="y")
    summary = results["s"]["summary"]
    kz.heading(
        fig,
        "The confidence threshold trades missed objects for false alarms",
        f"{summary['objects']} people and cars on {summary['photos']} labelled photos. "
        "Dots mark thresholds 0.05, 0.25 and 0.7.",
        x=first.get_position().x0,
        y=0.92,
    )
    kz.save(fig, HERE / "figure.png")
    report.save(
        HERE,
        {
            "photos": counts,
            "evaluation": {size: result["summary"] for size, result in results.items()}
            | {"nano, red and blue swapped": swapped},
        },
    )


if __name__ == "__main__":
    main()
