"""Supervised Keras 3 Functional CNN baseline with explicit embedding extractor."""

from __future__ import annotations

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


class SupervisedProjectorCNN:
    """Supervised CNN oracle ceiling exposing an explicit Functional encoder.

    Replaces the 2021 Sequential + ``classifier.input`` pattern (which raises
    ``AttributeError`` in Keras 3) by deriving both ``.model`` and ``.encoder``
    from the same Functional ``Input`` tensor.
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (28, 28, 1),
        latent_dim: int = 16,
        num_classes: int = 10,
        dropout: float = 0.2,
    ) -> None:
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        inputs = layers.Input(shape=input_shape, name="input")
        x = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu", name="conv1")(inputs)
        x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu", name="conv2")(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(128, activation="relu", name="fc1")(x)
        x = layers.Dropout(dropout, name="drop1")(x)
        embedding = layers.Dense(latent_dim, activation=None, name="embedding")(x)
        x = layers.Activation("relu", name="embedding_relu")(embedding)
        x = layers.Dropout(dropout, name="drop2")(x)
        probs = layers.Dense(num_classes, activation="softmax", name="probs")(x)

        self.model = keras.Model(inputs=inputs, outputs=probs, name="supervised_projector_cnn")
        self.encoder = keras.Model(inputs=inputs, outputs=embedding, name="supervised_encoder")

    def count_params(self) -> int:
        return int(self.model.count_params())

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        epochs: int = 6,
        batch_size: int = 128,
        lr: float = 1e-3,
        verbose: int = 0,
    ) -> keras.callbacks.History:
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False),
            metrics=["accuracy"],
        )
        return self.model.fit(
            x_train,
            y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
        )

    def encode(
        self, x: np.ndarray, batch_size: int = 256, l2_normalize: bool = False
    ) -> np.ndarray:
        z = self.encoder.predict(x, batch_size=batch_size, verbose=0).astype(np.float32)
        if l2_normalize:
            norms = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(norms, 1e-8)
        return z

    def predict_classes(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        probs = self.model.predict(x, batch_size=batch_size, verbose=0)
        return np.argmax(probs, axis=1).astype(np.int64)
