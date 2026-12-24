"""Lab 5: contours, shape features and a rule-based classifier."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from cvlabs.pixels import Image

Contour = NDArray[np.int32]


@dataclass(frozen=True)
class Shape:
    """Measurements of one contour, in pixels."""

    name: str
    area: float
    perimeter: float
    circularity: float  # 4 pi area / perimeter^2, 1.0 for a perfect circle
    corners: int  # vertices left after simplifying the outline
    aspect: float  # longer side / shorter side of the tightest rotated rectangle
    center: tuple[float, float]
    box: tuple[int, int, int, int]  # x, y, width, height


def find_contours(mask: Image, min_area: float = 0) -> list[Contour]:
    """Outer contours of the white regions, without those smaller than min_area."""
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in found if cv2.contourArea(c) >= min_area]


def name_shape(corners: int, circularity: float, aspect: float) -> str:
    if corners == 3:
        return "triangle"
    if corners == 4:
        return "square" if aspect <= 1.1 else "rectangle"
    return "circle" if circularity > 0.85 else "other"


def describe(contour: Contour) -> Shape:
    """Measure a contour and name its shape.

    The side ratio comes from the rotated rectangle. The upright bounding box would call a rectangle
    turned by 45 degrees a square, because its box really is one.
    """
    area, perimeter = cv2.contourArea(contour), cv2.arcLength(contour, True)
    circularity = 4 * np.pi * area / perimeter**2 if perimeter else 0.0
    corners = len(cv2.approxPolyDP(contour, 0.03 * perimeter, True))
    (cx, cy), (side_a, side_b), _ = cv2.minAreaRect(contour)
    shorter, longer = sorted((side_a, side_b))
    aspect = longer / shorter if shorter else float("inf")
    return Shape(
        name=name_shape(corners, circularity, aspect),
        area=area,
        perimeter=perimeter,
        circularity=circularity,
        corners=corners,
        aspect=aspect,
        center=(cx, cy),
        box=tuple(cv2.boundingRect(contour)),
    )
