"""Labs 1 to 3 on small arrays with answers that can be checked by hand."""

import cv2
import numpy as np
import pytest
from skimage import data

from cvlabs import filters, geometry, intensity, morphology, pixels


@pytest.fixture
def photo():
    return data.coffee()


def test_reading_gives_rgb_and_a_missing_file_is_an_error(tmp_path):
    cv2.imwrite(str(tmp_path / "red.png"), np.full((2, 2, 3), (0, 0, 255), np.uint8))  # OpenCV writes blue first
    assert pixels.read(tmp_path / "red.png")[0, 0].tolist() == [255, 0, 0]
    with pytest.raises(FileNotFoundError):
        pixels.read(tmp_path / "missing.png")


def test_crop_uses_rows_first(photo):
    piece = pixels.crop(photo, top=10, left=30, height=5, width=8)
    assert piece.shape == (5, 8, 3)
    assert (piece[0, 0] == photo[10, 30]).all()


def test_crop_outside_the_picture_is_an_error(photo):
    with pytest.raises(ValueError, match="does not fit"):
        pixels.crop(photo, 390, 0, 20, 20)


def test_border_changes_only_the_edges(photo):
    framed = pixels.add_border(photo, 20, (1, 2, 3))
    assert (framed[:20] == (1, 2, 3)).all() and (framed[:, -20:] == (1, 2, 3)).all()
    assert (framed[20:-20, 20:-20] == photo[20:-20, 20:-20]).all()


def test_swapping_channels_twice_gives_the_original(photo):
    assert (pixels.swap_channels(pixels.swap_channels(photo)) == photo).all()


def test_gray_weights():
    colors = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    assert pixels.to_gray(colors).tolist() == [[76, 150, 29]]


def test_linear_stops_at_the_limits():
    values = np.array([[0, 20, 100, 250]], np.uint8)
    assert intensity.linear(values, bias=50).tolist() == [[50, 70, 150, 255]]
    assert intensity.linear(values, 1.35, -40).tolist() == [[0, 0, 95, 255]]


def test_convert_scale_abs_is_not_a_replacement():
    """The bug from the first version of lab 2: |1.35 * 0 - 40| = 40, so black becomes gray."""
    black = np.zeros((1, 1), np.uint8)
    assert cv2.convertScaleAbs(black, alpha=1.35, beta=-40).item() == 40
    assert intensity.linear(black, 1.35, -40).item() == 0


def test_equalising_widens_a_narrow_histogram(photo):
    hazy = intensity.add_haze(pixels.to_gray(photo), 0.75)
    assert intensity.tonal_range(hazy) < 70
    assert intensity.tonal_range(intensity.equalize(hazy)) > 230


def test_thumbnail_keeps_proportions(photo):
    assert geometry.thumbnail(photo, 200).shape == (133, 200, 3)


def test_rotation_by_90_degrees_is_exact():
    square = np.arange(25, dtype=np.uint8).reshape(5, 5)
    assert (geometry.rotate(square, 90) == np.rot90(square)).all()


def test_noise_damages_the_requested_share(photo):
    noisy = filters.add_salt_and_pepper(photo, 0.1, np.random.default_rng(0))
    assert (noisy != photo).any(axis=2).mean() == pytest.approx(0.1, abs=0.005)


def test_median_removes_single_dots_and_the_gaussian_does_not():
    flat = np.full((21, 21), 100, np.uint8)
    dotted = flat.copy()
    dotted[10, 10] = 255
    assert (filters.median(dotted, 3) == flat).all()
    assert (filters.gaussian(dotted, 3) != flat).any()


def test_psnr():
    a = np.zeros((4, 4), np.uint8)
    assert filters.psnr(a, a) == float("inf")
    assert filters.psnr(a, a + 255) == pytest.approx(0)


def test_sharpening_leaves_flat_areas_alone():
    flat = np.full((9, 9), 80, np.uint8)
    assert (filters.sharpen(flat) == 80).all()
    assert (filters.unsharp_mask(flat) == 80).all()


def test_otsu_separates_two_groups():
    two = np.array([[10] * 50 + [200] * 50], np.uint8)
    assert (morphology.threshold(two, morphology.otsu(two)) == np.where(two == 200, 255, 0)).all()


def test_cleaning_removes_specks_and_fills_holes():
    truth = np.zeros((60, 60), np.uint8)
    truth[15:45, 15:45] = 255
    dirty = truth.copy()
    dirty[5, 5] = 255
    dirty[30, 30] = 0
    assert morphology.count_objects(dirty) == 2
    assert morphology.overlap(morphology.clean(dirty, 3), truth) == 1.0
