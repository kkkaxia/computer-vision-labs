"""Test pictures with a known answer: shapes with their names and a chessboard with its corners."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cvlabs.pixels import Image

NAMES = ("triangle", "square", "rectangle", "circle")


@dataclass(frozen=True)
class Drawn:
    name: str
    center: tuple[int, int]
    size: int
    angle: float


def _outline(shape: Drawn) -> np.ndarray:
    """Corner points of a polygon, rotated around its centre."""
    s = shape.size
    corners = {
        "triangle": [(0, -s), (0.87 * s, 0.5 * s), (-0.87 * s, 0.5 * s)],
        "square": [(-0.75 * s, -0.75 * s), (0.75 * s, -0.75 * s), (0.75 * s, 0.75 * s), (-0.75 * s, 0.75 * s)],
        "rectangle": [(-s, -0.5 * s), (s, -0.5 * s), (s, 0.5 * s), (-s, 0.5 * s)],
    }[shape.name]
    turn = np.deg2rad(shape.angle)
    spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return np.rint(np.array(corners) @ spin.T + shape.center).astype(np.int32)


def board(rng: np.random.Generator, rows: int = 3, cols: int = 5, cell: int = 160) -> tuple[Image, list[Drawn]]:
    """White board with one dark shape per cell, in random order, size and rotation. Returns the truth as well."""
    picture = np.full((rows * cell, cols * cell), 255, np.uint8)
    drawn = []
    for i in range(rows * cols):
        row, col = divmod(i, cols)
        shape = Drawn(
            name=str(rng.choice(NAMES)),
            center=(col * cell + cell // 2, row * cell + cell // 2),
            size=int(rng.integers(40, 62)),
            angle=float(rng.uniform(0, 360)),
        )
        gray = int(rng.integers(20, 90))
        if shape.name == "circle":
            cv2.circle(picture, shape.center, shape.size, gray, -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(picture, [_outline(shape)], gray, cv2.LINE_AA)
        drawn.append(shape)
    return picture, drawn


def nearest(shapes: list[Drawn], point: tuple[float, float]) -> Drawn:
    """The drawn shape whose centre lies closest to the point."""
    return min(shapes, key=lambda s: (s.center[0] - point[0]) ** 2 + (s.center[1] - point[1]) ** 2)


def chessboard() -> tuple[Image, np.ndarray]:
    """Chessboard seen at an angle, slightly blurred, and the true positions of its 49 inner corners."""
    squares = np.kron(np.indices((8, 8)).sum(axis=0) % 2, np.ones((50, 50))) * 200 + 30
    flat = cv2.copyMakeBorder(squares.astype(np.uint8), 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=130)
    corners = np.float32([(50 * x + 49.5, 50 * y + 49.5) for y in range(1, 8) for x in range(1, 8)])
    source = np.float32([[0, 0], [499, 0], [499, 499], [0, 499]])
    target = np.float32([[60, 40], [440, 10], [480, 480], [15, 420]])
    tilt = cv2.getPerspectiveTransform(source, target)
    view = cv2.warpPerspective(flat, tilt, (500, 500), borderValue=130)
    return cv2.GaussianBlur(view, (5, 5), 0), cv2.perspectiveTransform(corners[None], tilt)[0]
