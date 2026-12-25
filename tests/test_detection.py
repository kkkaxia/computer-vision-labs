"""Lab 10: the code around the network, and the network itself on one photo."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from cvlabs import detection as det
from cvlabs import pixels

DATA = Path(__file__).parents[1] / "data"


def detections(*rows):
    """Rows of (x1, y1, x2, y2, score, label)."""
    table = np.array(rows, np.float32).reshape(-1, 6)
    return det.Detections(table[:, :4], table[:, 4], table[:, 5].astype(np.int64))


def test_iou_by_hand():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30], [2, 2, 4, 4]]
    assert det.iou(a, b)[0] == pytest.approx([1, 50 / 150, 0, 4 / 100])


def test_suppression_keeps_the_best_of_overlapping_boxes():
    boxes = np.float32([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    assert det.suppress(boxes, np.float32([0.6, 0.9, 0.5])).tolist() == [1, 2]


def test_suppression_agrees_with_opencv():
    rng = np.random.default_rng(0)
    corner, size = rng.uniform(0, 200, (150, 2)), rng.uniform(20, 80, (150, 2))
    boxes, scores = np.hstack([corner, corner + size]).astype(np.float32), rng.random(150).astype(np.float32)
    expected = cv2.dnn.NMSBoxes(np.hstack([corner, size]).tolist(), scores.tolist(), 0.0, 0.45)
    assert sorted(det.suppress(boxes, scores, 0.45)) == sorted(np.ravel(expected))


def test_labels_are_read_as_corners_with_crowds_apart(tmp_path):
    table = tmp_path / "labels.csv"
    table.write_text("image,label,x,y,width,height,crowd\n7,car,10,20,30,40,0\n7,person,1,2,3,4,1\n", encoding="utf-8")
    single, crowds = det.read_labels(table)[7]
    assert single.boxes.tolist() == [[10, 20, 40, 60]] and single.count() == {"car": 1}
    assert crowds.boxes.tolist() == [[1, 2, 4, 6]] and crowds.count() == {"person": 1}


def test_a_duplicate_is_a_false_alarm():
    truth = detections((0, 0, 10, 10, 1, 2))
    found = detections((0, 0, 10, 10, 0.9, 2), (0, 0, 10, 9, 0.8, 2), (0, 0, 10, 10, 0.7, 0))
    assert det.match(found, truth).tolist() == [True, False, False]


def test_detections_in_a_crowd_are_not_judged():
    crowd = detections((0, 0, 100, 100, 1, 0))
    found = detections((10, 10, 20, 20, 0.9, 0), (10, 10, 20, 20, 0.9, 2), (95, 95, 115, 115, 0.9, 0))
    assert det.in_crowd(found, crowd).tolist() == [True, False, False]


def test_precision_and_recall_by_hand():
    precision, recall = det.precision_recall(np.float32([0.6, 0.9, 0.3]), np.array([False, True, True]), objects=4)
    assert precision == pytest.approx([1, 1 / 2, 2 / 3])
    assert recall == pytest.approx([1 / 4, 1 / 4, 2 / 4])


def test_average_precision_limits():
    assert det.average_precision(np.array([1.0, 1.0]), np.array([0.5, 1.0])) == pytest.approx(1)
    assert det.average_precision(np.array([1.0]), np.array([0.5])) == pytest.approx(0.5, abs=0.01)


@pytest.mark.weights
def test_network_finds_the_vehicles():
    found = det.Detector("nano")(pixels.read(DATA / "singapore_buses.jpg"), confidence=0.5)
    assert found.count() == {"car": 4, "bus": 2, "person": 1}
    assert (np.diff(found.scores) <= 0).all()
    assert found.above(0.8).scores.min() >= 0.8


@pytest.mark.weights
def test_the_right_number_of_cars_can_hide_a_wrong_box():
    """The street from notebooks/tour.ipynb: four labelled cars, four found at 0.7, but only three of them match."""
    truth, crowds = det.read_labels(DATA / "coco_people_and_cars.csv")[142472]
    assert len(crowds) == 0
    found = det.Detector("s")(pixels.read(DATA / "golders_green_road.jpg")).only("person", "car")
    hit = det.match(found, truth)
    assert (len(truth), len(found), hit.sum()) == (10, 10, 8)
    cars = found.above(0.7).only("car")
    assert len(cars) == len(truth.only("car")) == 4
    assert det.match(cars, truth).sum() == 3


@pytest.mark.weights
def test_counts_shown_in_the_animation():
    """threshold.gif runs the network once and only cuts the list, which must give the same boxes as a new run."""
    truth, _ = det.read_labels(DATA / "coco_people_and_cars.csv")[142472]
    photo, detector = pixels.read(DATA / "golders_green_road.jpg"), det.Detector("s")
    found = detector(photo, 0.02).only("person", "car")
    for threshold, boxes, correct in ((0.02, 16, 8), (0.25, 10, 8), (0.5, 7, 6), (0.9, 1, 1)):
        kept = found.above(threshold)
        assert (len(kept), det.match(kept, truth).sum()) == (boxes, correct)
        assert np.array_equal(kept.boxes, detector(photo, threshold).only("person", "car").boxes)
