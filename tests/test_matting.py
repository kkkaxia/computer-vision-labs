"""Lab 8: blending and montage by hand, the networks on one photo."""

import numpy as np
import pytest
from skimage import data

from cvlabs import matting


def test_blend():
    front, back = np.full((1, 3, 3), 200, np.uint8), np.full((1, 3, 3), 100, np.uint8)
    mask = np.float32([[0, 0.5, 1]])
    assert matting.blend(front, back, mask)[0, :, 0].tolist() == [100, 150, 200]


def test_montage_stands_on_the_chosen_level():
    item = np.full((40, 20, 3), 255, np.uint8)
    mask = np.ones((40, 20), np.float32)
    back = np.zeros((200, 100, 3), np.uint8)
    rows = np.flatnonzero(matting.paste(item, mask, back, height=0.5, bottom=0.9).any(axis=(1, 2)))
    assert (rows.min(), rows.max()) == (80, 179)


def test_montage_needs_an_object():
    empty = np.zeros((10, 10), np.float32)
    with pytest.raises(ValueError, match="empty"):
        matting.paste(np.zeros((10, 10, 3), np.uint8), empty, np.zeros((50, 50, 3), np.uint8))


def test_portrait_keeps_the_object_sharp():
    photo = data.coffee()
    mask = np.zeros(photo.shape[:2], np.float32)
    mask[100:200, 200:300] = 1
    result = matting.portrait(photo, mask, np.zeros_like(mask))
    assert (result[100:200, 200:300] == photo[100:200, 200:300]).all()
    assert (result[:50] != photo[:50]).any()


@pytest.mark.weights
def test_mask_covers_the_cup():
    mask = matting.alpha(data.coffee())
    assert mask[150:250, 200:350].min() > 0.9
    assert mask[:40, :40].max() < 0.1
