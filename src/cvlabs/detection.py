"""Lab 10: object detection, from the raw output of the network to boxes that can be scored."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from cvlabs import style as kz
from cvlabs.pixels import Image
from cvlabs.weights import fetch

Boxes = NDArray[np.float32]  # N rows of (x1, y1, x2, y2)

# fmt: off
CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)
# fmt: on


@dataclass(frozen=True)
class Detections:
    """Boxes in pixels of the original picture, sorted from the most confident."""

    boxes: Boxes
    scores: NDArray[np.float32]
    labels: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.boxes)

    def pick(self, keep: NDArray[np.bool_]) -> Detections:
        return Detections(self.boxes[keep], self.scores[keep], self.labels[keep])

    def above(self, confidence: float) -> Detections:
        return self.pick(self.scores >= confidence)

    def only(self, *names: str) -> Detections:
        return self.pick(np.isin(self.labels, [CLASSES.index(n) for n in names]))

    def count(self) -> Counter[str]:
        return Counter(CLASSES[i] for i in self.labels)


def iou(a: Boxes, b: Boxes) -> NDArray[np.float32]:
    """Intersection over union of every box in a with every box in b."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    union = area(a)[:, None] + area(b)[None] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def suppress(boxes: Boxes, scores: NDArray[np.float32], limit: float = 0.45) -> NDArray[np.int64]:
    """Non-maximum suppression: keep the best box, drop others that overlap it too much, repeat."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(best)
        order = rest[iou(boxes[best], boxes[rest])[0] <= limit] if rest.size else rest
    return np.array(keep, np.int64)


class Detector:
    """YOLOX trained on COCO (80 classes, Apache-2.0). Sizes: "nano" (0.9 M parameters) and "s" (9 M)."""

    _INPUT = {"nano": 416, "s": 640}

    def __init__(self, size: str = "nano") -> None:
        self.side = self._INPUT[size]
        self.session = ort.InferenceSession(fetch(f"yolox_{size}"), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.grid, self.stride = self._cells()

    def __call__(self, image: Image, confidence: float = 0.25, overlap: float = 0.45) -> Detections:
        batch, ratio = self.prepare(image)
        return self.decode(self.raw(batch), ratio, confidence, overlap)

    def _cells(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Position and size of every grid cell; the network predicts boxes relative to them."""
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.side // stride
            ys, xs = np.mgrid[:n, :n]
            grids.append(np.stack([xs, ys], axis=-1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def prepare(self, image: Image) -> tuple[NDArray[np.float32], float]:
        """Fit the picture into a gray square without changing its proportions. The network expects BGR."""
        rows, cols = image.shape[:2]
        ratio = min(self.side / rows, self.side / cols)
        small = cv2.resize(image, (int(cols * ratio), int(rows * ratio)), interpolation=cv2.INTER_LINEAR)
        square = np.full((self.side, self.side, 3), 114, np.uint8)
        square[: small.shape[0], : small.shape[1]] = small[:, :, ::-1]
        return square.transpose(2, 0, 1)[None].astype(np.float32), ratio

    def raw(self, batch: NDArray[np.float32]) -> NDArray[np.float32]:
        """One row per grid cell: box (4 numbers), chance that there is any object, then a score for each class."""
        return self.session.run(None, {self.input_name: batch})[0][0]

    def decode(self, raw: NDArray[np.float32], ratio: float, confidence: float, overlap: float) -> Detections:
        """Turn offsets into pixels, multiply objectness by class score, then suppress duplicates class by class."""
        scores = raw[:, 4:5] * raw[:, 5:]
        labels, best = scores.argmax(axis=1), scores.max(axis=1)
        likely = best >= confidence
        center = (raw[likely, :2] + self.grid[likely]) * self.stride[likely]
        half = np.exp(raw[likely, 2:4]) * self.stride[likely] / 2
        boxes = np.hstack([center - half, center + half]) / ratio
        labels, best = labels[likely], best[likely]
        kept = [index[suppress(boxes[index], best[index], overlap)] for index in _groups(labels)]
        keep = np.concatenate(kept) if kept else np.empty(0, np.int64)
        keep = keep[np.argsort(-best[keep], kind="stable")]
        return Detections(boxes[keep].astype(np.float32), best[keep], labels[keep])


def _groups(labels: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    return [np.flatnonzero(labels == label) for label in np.unique(labels)]


def read_labels(path: Path) -> dict[int, tuple[Detections, Detections]]:
    """Objects labelled by people: single ones and crowds, by the number of the photo."""
    rows = defaultdict(list)
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            x, y, width, height = (float(r[k]) for k in ("x", "y", "width", "height"))
            box = (x, y, x + width, y + height)
            rows[int(r["image"])].append((box, CLASSES.index(r["label"]), r["crowd"] == "1"))
    return {photo: (_labelled(items, False), _labelled(items, True)) for photo, items in rows.items()}


def _labelled(items: list, crowd: bool) -> Detections:
    chosen = [(box, label) for box, label, is_crowd in items if is_crowd == crowd]
    boxes = np.array([box for box, _ in chosen], np.float32).reshape(-1, 4)
    return Detections(boxes, np.ones(len(chosen), np.float32), np.array([k for _, k in chosen], np.int64))


def match(found: Detections, truth: Detections, limit: float = 0.5) -> NDArray[np.bool_]:
    """For each detection: does it hit a labelled object of the same class that is not taken yet?

    Detections are checked from the most confident, so a duplicate counts as a false alarm.
    """
    hit = np.zeros(len(found), bool)
    taken = np.zeros(len(truth), bool)
    overlaps = iou(found.boxes, truth.boxes)
    for i in range(len(found)):
        candidates = np.where((truth.labels == found.labels[i]) & ~taken, overlaps[i], 0)
        if candidates.size and candidates.max() >= limit:
            taken[candidates.argmax()] = hit[i] = True
    return hit


def in_crowd(found: Detections, crowds: Detections) -> NDArray[np.bool_]:
    """Detections lying mostly inside a region labelled only as a crowd of the same class.

    Nobody drew the single objects there, so such detections can be neither right nor wrong.
    """
    top_left = np.maximum(found.boxes[:, None, :2], crowds.boxes[None, :, :2])
    bottom_right = np.minimum(found.boxes[:, None, 2:], crowds.boxes[None, :, 2:])
    shared = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    own = np.prod(found.boxes[:, 2:] - found.boxes[:, :2], axis=1)[:, None]
    same = found.labels[:, None] == crowds.labels[None]
    return ((shared > 0.5 * own) & same).any(axis=1)


def precision_recall(
    scores: NDArray[np.float32], hits: NDArray[np.bool_], objects: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Precision and recall when the detections are accepted one by one, from the most confident."""
    order = np.argsort(-scores, kind="stable")
    found = np.cumsum(hits[order])
    return found / np.arange(1, len(found) + 1), found / objects


def average_precision(precision: NDArray[np.float64], recall: NDArray[np.float64]) -> float:
    """Area under the precision-recall curve, read at 101 recall levels as in the COCO benchmark."""
    best = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.linspace(0, 1, 101)
    index = np.searchsorted(recall, levels)
    return float(np.mean([best[i] if i < len(best) else 0.0 for i in index]))


def draw(ax, found: Detections, *, color: str = kz.ACCENT, size: float = 7, names: bool = True) -> None:
    """Draw the boxes on a picture that is already on the axes, with the class and confidence of each."""
    for (x1, y1, x2, y2), score, label in zip(found.boxes, found.scores, found.labels, strict=True):
        text = f"{CLASSES[label]} {score:.2f}" if names else None
        side = "top" if y1 > 24 else "bottom"
        kz.box(ax, x1, y1, x2 - x1, y2 - y1, text, color=color, size=size, label_side=side)
