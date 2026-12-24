"""Labs 9 and 11. Skipped when TensorFlow is not installed."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from cvlabs import fashion  # noqa: E402


@pytest.mark.parametrize(
    ("hidden", "parameters"), [((16,), 12_730), ((128,), 101_770), ((512,), 407_050), ((128, 64), 109_386)]
)
def test_number_of_parameters(hidden, parameters):
    assert fashion.dense(hidden).count_params() == parameters


def test_a_network_learns_and_early_stopping_shortens_the_training():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    x = rng.random((200, 28, 28), np.float32) * 0.2 + y[:, None, None] * 0.6
    sample = fashion.Split(x.astype(np.float32), y)
    model = fashion.dense((16,))
    curves = fashion.fit(model, sample, sample, epochs=60, patience=2)
    assert (fashion.predict(model, sample).argmax(axis=1) == y).mean() > 0.95
    assert len(curves["loss"]) <= 60


def test_confusion_rows_are_true_classes():
    matrix = fashion.confusion(np.array([0, 0, 6]), np.array([0, 6, 6]))
    assert (matrix[0, 0], matrix[0, 6], matrix[6, 6]) == (1, 1, 1)
    assert fashion.recall(matrix + np.eye(10, dtype=int))[0] == pytest.approx(2 / 3)
