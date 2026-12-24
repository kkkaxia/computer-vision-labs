"""Labs 4 to 6 on pictures whose correct answer is known."""

import cv2
import numpy as np
import pytest
from skimage import data

from cvlabs import edges, geometry, keypoints, morphology, shapes, synthetic, textures
from cvlabs.pixels import to_gray


def test_all_chessboard_corners_are_found():
    view, truth = synthetic.chessboard()
    found = keypoints.refine(view, keypoints.shi_tomasi(view, count=0, quality=0.2, distance=10))
    error = np.linalg.norm(truth[:, None] - found[None], axis=2).min(axis=1)
    assert len(truth) == 49
    assert error.max() < 0.5


def test_harris_ignores_flat_areas_and_straight_edges():
    square = np.zeros((60, 60), np.uint8)
    square[20:, 20:] = 255
    marked = keypoints.harris(square)
    assert marked[17:23, 17:23].any()
    assert not marked[40:50, 17:23].any() and not marked[:10, :10].any()


def test_orb_survives_rotation():
    photo = data.coffee()
    first, second = keypoints.orb(to_gray(photo)), keypoints.orb(to_gray(geometry.rotate(photo, 30)))
    pairs, distances = keypoints.match(first, second)
    good = keypoints.correct(first.points[pairs[:, 0]], second.points[pairs[:, 1]], geometry.rotation_matrix(photo, 30))
    assert (np.diff(distances) >= 0).all()
    assert good.mean() > 0.9


def test_pictures_without_texture_have_no_keypoints():
    assert len(keypoints.orb(np.full((100, 100), 128, np.uint8)).points) == 0


def test_every_shape_on_random_boards_is_named():
    rng = np.random.default_rng(0)
    for _ in range(5):
        picture, truth = synthetic.board(rng)
        found = [
            shapes.describe(c) for c in shapes.find_contours(morphology.threshold(picture, 127, dark_objects=True))
        ]
        assert len(found) == len(truth)
        assert all(shape.name == synthetic.nearest(truth, shape.center).name for shape in found)


@pytest.mark.parametrize("angle", [0, 20, 45, 70])
def test_a_rotated_rectangle_stays_a_rectangle(angle):
    """At 45 degrees its upright bounding box is square, which fooled the first version of lab 5."""
    mask = np.zeros((200, 200), np.uint8)
    corners = cv2.boxPoints(((100, 100), (120, 60), angle))
    cv2.fillPoly(mask, [corners.astype(np.int32)], 255)
    (shape,) = [shapes.describe(c) for c in shapes.find_contours(mask)]
    assert shape.name == "rectangle"
    assert shape.aspect == pytest.approx(2, abs=0.1)


def test_circle_measurements():
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    (shape,) = [shapes.describe(c) for c in shapes.find_contours(mask)]
    assert shape.name == "circle"
    assert shape.area == pytest.approx(np.pi * 60**2, rel=0.03)
    assert shape.center == pytest.approx((100, 100), abs=1)


def test_pattern_histogram_does_not_depend_on_brightness():
    brick = data.brick()[:128, :128]
    brighter = brick + np.uint8(20)  # the brightest pixel is 201, so nothing wraps around
    assert textures.pattern_histogram(brighter) == pytest.approx(textures.pattern_histogram(brick), abs=1e-3)
    assert textures.similarity(textures.brightness_histogram(brighter), textures.brightness_histogram(brick)) < 0.9


def test_hough_finds_the_coins():
    photo = cv2.resize(data.coins(), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    assert len(edges.circles(photo, 25, distance=60, radius=(24, 60))) == 24


def test_hough_returns_an_empty_array_when_nothing_is_found():
    empty = np.zeros((100, 100), np.uint8)
    assert edges.segments(empty, 50).shape == (0, 4)
    assert edges.circles(empty, 50, 20, (10, 30)).shape == (0, 3)


def test_one_line_is_one_segment():
    picture = np.zeros((100, 200), np.uint8)
    cv2.line(picture, (20, 50), (180, 50), 255, 1)
    ((x1, y1, x2, y2),) = edges.segments(picture, 50)
    assert (y1, y2) == (50, 50)
    assert abs(x2 - x1) == pytest.approx(160, abs=3)


def test_edge_agreement_with_itself_is_perfect():
    found = edges.canny(to_gray(data.coffee()), 50, 150)
    assert edges.agreement(found, found) == (1.0, 1.0)
