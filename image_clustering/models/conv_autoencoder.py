"""Strided Convolutional Autoencoder for unsupervised image representation learning."""

from __future__ import annotations

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


class ConvAutoencoder:
    """Symmetric strided Conv2D / Conv2DTranspose autoencoder with linear bottleneck.

    The bottleneck layer intentionally uses ``activation=None`` so learned latent
    coordinates can occupy all quadrants rather than being clipped to the positive
    orthant by ReLU before k-Means++ or Student-t clustering.
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (28, 28, 1),
        latent_dim: int = 16,
    ) -> None:
        h, w, c = input_shape
        if h % 4 != 0 or w % 4 != 0:
            raise ValueError(f"Height and width must be divisible by 4, got {input_shape}")

        self.input_shape = input_shape
        self.latent_dim = latent_dim

        # Encoder: (H, W, C) -> (H/2, W/2, 32) -> (H/4, W/4, 64) -> latent_dim
        enc_in = layers.Input(shape=input_shape, name="input")
        x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu", name="enc_conv1")(enc_in)
        x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu", name="enc_conv2")(x)
        x = layers.Flatten(name="enc_flatten")(x)
        x = layers.Dense(128, activation="relu", name="enc_fc1")(x)
        z = layers.Dense(latent_dim, activation=None, name="latent")(x)
        self.encoder = keras.Model(inputs=enc_in, outputs=z, name="conv_ae_encoder")

        # Decoder: latent_dim -> (H/4, W/4, 64) -> (H/2, W/2, 32) -> (H, W, C)
        sh, sw = h // 4, w // 4
        dec_in = layers.Input(shape=(latent_dim,), name="latent_in")
        d = layers.Dense(sh * sw * 64, activation="relu", name="dec_fc1")(dec_in)
        d = layers.Reshape((sh, sw, 64), name="dec_reshape")(d)
        d = layers.Conv2DTranspose(
            32, 3, strides=2, padding="same", activation="relu", name="dec_deconv1"
        )(d)
        out = layers.Conv2DTranspose(
            c, 3, strides=2, padding="same", activation="sigmoid", name="reconstruction"
        )(d)
        self.decoder = keras.Model(inputs=dec_in, outputs=out, name="conv_ae_decoder")

        rec = self.decoder(self.encoder(enc_in))
        self.model = keras.Model(inputs=enc_in, outputs=rec, name="conv_autoencoder")

    def count_params(self) -> int:
        return int(self.model.count_params())

    def count_encoder_params(self) -> int:
        return int(self.encoder.count_params())

    def fit(
        self,
        x_train: np.ndarray,
        epochs: int = 15,
        batch_size: int = 256,
        lr: float = 1e-3,
        verbose: int = 0,
    ) -> keras.callbacks.History:
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss=keras.losses.MeanSquaredError(),
        )
        return self.model.fit(
            x_train,
            x_train,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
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

    def reconstruct(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        return self.model.predict(x, batch_size=batch_size, verbose=0).astype(np.float32)
