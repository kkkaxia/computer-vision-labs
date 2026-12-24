"""Labs 9 and 11: neural networks for Fashion-MNIST. Needs TensorFlow: pip install -e ".[train]"."""

from __future__ import annotations

from dataclasses import dataclass

import keras
import numpy as np
from numpy.typing import NDArray

CLASSES = ("T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
VALIDATION = 10_000  # the last training pictures, never used for fitting


@dataclass(frozen=True)
class Split:
    """Pictures scaled to 0..1 with their class numbers."""

    x: NDArray[np.float32]
    y: NDArray[np.int64]

    def first(self, count: int) -> Split:
        return Split(self.x[:count], self.y[:count])


def load() -> tuple[Split, Split, Split]:
    """Training (50 000), validation (10 000) and test (10 000) pictures of 28x28 pixels."""
    (x, y), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x, x_test = x.astype(np.float32) / 255, x_test.astype(np.float32) / 255
    y, y_test = y.astype(np.int64), y_test.astype(np.int64)
    return Split(x[:-VALIDATION], y[:-VALIDATION]), Split(x[-VALIDATION:], y[-VALIDATION:]), Split(x_test, y_test)


def dense(
    hidden: tuple[int, ...] = (128,), *, dropout: float = 0.0, l2: float = 0.0, augment: bool = False
) -> keras.Model:
    """Fully connected network. It sees the picture as 784 separate numbers, without neighbourhood."""
    layers: list = [keras.Input((28, 28))]
    if augment:
        layers += [
            keras.layers.Reshape((28, 28, 1)),
            keras.layers.RandomRotation(0.05),
            keras.layers.RandomTranslation(0.1, 0.1),
            keras.layers.RandomZoom(0.1),
        ]
    layers.append(keras.layers.Flatten())
    for units in hidden:
        layers.append(keras.layers.Dense(units, "relu", kernel_regularizer=keras.regularizers.l2(l2) if l2 else None))
        if dropout:
            layers.append(keras.layers.Dropout(dropout))
    return _compiled([*layers, keras.layers.Dense(10, "softmax")])


def convolutional() -> keras.Model:
    """Two convolution blocks: small filters slide over the picture, so neighbouring pixels are read together."""
    return _compiled(
        [
            keras.Input((28, 28)),
            keras.layers.Reshape((28, 28, 1)),
            keras.layers.Conv2D(32, 3, activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Conv2D(64, 3, activation="relu"),
            keras.layers.MaxPooling2D(),
            keras.layers.Flatten(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, "relu"),
            keras.layers.Dense(10, "softmax"),
        ]
    )


def _compiled(layers: list) -> keras.Model:
    model = keras.Sequential(layers)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit(
    model: keras.Model, train: Split, validation: Split, epochs: int, *, patience: int | None = None, batch: int = 32
) -> dict[str, list[float]]:
    """Train and return the learning curves. With patience, stop early and go back to the best epoch."""
    stop = keras.callbacks.EarlyStopping("val_loss", patience=patience or 0, restore_best_weights=True)
    history = model.fit(
        train.x,
        train.y,
        batch_size=batch,
        epochs=epochs,
        validation_data=(validation.x, validation.y),
        validation_batch_size=1024,
        callbacks=[stop] if patience else [],
        verbose=0,
    )
    return {name: [float(v) for v in values] for name, values in history.history.items()}


def predict(model: keras.Model, data: Split) -> NDArray[np.float32]:
    """Class probabilities, one row per picture."""
    return model.predict(data.x, batch_size=1024, verbose=0)


def confusion(truth: NDArray[np.int64], predicted: NDArray[np.int64]) -> NDArray[np.int64]:
    """Rows are true classes, columns are predicted ones."""
    return np.bincount(truth * 10 + predicted, minlength=100).reshape(10, 10)


def recall(matrix: NDArray[np.int64]) -> NDArray[np.float64]:
    """Share of each true class that was recognised."""
    return matrix.diagonal() / matrix.sum(axis=1)
