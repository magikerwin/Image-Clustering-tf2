"""Self-supervised SimCLR-Lite with digit-safe augmentations and NT-Xent loss."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _single_digit_view(images: tf.Tensor, max_shift: int = 2) -> tf.Tensor:
    """Generate one stochastic digit-safe augmented view for a batch (B, H, W, C).

    Intentionally avoids horizontal/vertical flips because flipping turns MNIST
    strokes (such as 6/9 or 2/5) into semantically different digits.
    """
    shape = tf.shape(images)
    batch, h, w, c = shape[0], shape[1], shape[2], shape[3]

    # 1. Pad-and-random-crop translation within [-max_shift, +max_shift].
    if max_shift > 0:
        padded = tf.pad(
            images,
            [[0, 0], [max_shift, max_shift], [max_shift, max_shift], [0, 0]],
            mode="CONSTANT",
            constant_values=0.0,
        )
        # Batched random crop via vectorized gather on offset grids.
        dy = tf.random.uniform([batch], 0, 2 * max_shift + 1, dtype=tf.int32)
        dx = tf.random.uniform([batch], 0, 2 * max_shift + 1, dtype=tf.int32)
        row_idx = dy[:, None] + tf.range(h)[None, :]  # (B, H)
        col_idx = dx[:, None] + tf.range(w)[None, :]  # (B, W)
        # Gather rows then columns per batch item.
        rows = tf.gather(padded, row_idx, batch_dims=1)  # (B, H, W_pad, C)
        rows_t = tf.transpose(rows, [0, 2, 1, 3])  # (B, W_pad, H, C)
        cols_t = tf.gather(rows_t, col_idx, batch_dims=1)  # (B, W, H, C)
        out = tf.transpose(cols_t, [0, 2, 1, 3])  # (B, H, W, C)
    else:
        out = images

    # 2. Mild contrast / intensity gain jitter in [0.8, 1.2].
    gain = tf.random.uniform([batch, 1, 1, 1], 0.8, 1.2, dtype=out.dtype)
    out = out * gain

    # 3. Additive Gaussian stroke noise (sigma = 0.06).
    out = out + tf.random.normal(shape, mean=0.0, stddev=0.06, dtype=out.dtype)

    # 4. Small 4x4 random cutout patch (applied with 50% probability per image).
    cut = 4
    yy = tf.range(h)[None, :, None, None]
    xx = tf.range(w)[None, None, :, None]
    cy = tf.random.uniform([batch, 1, 1, 1], 0, tf.maximum(h - cut + 1, 1), dtype=tf.int32)
    cx = tf.random.uniform([batch, 1, 1, 1], 0, tf.maximum(w - cut + 1, 1), dtype=tf.int32)
    in_box = (yy >= cy) & (yy < cy + cut) & (xx >= cx) & (xx < cx + cut)
    apply_mask = tf.random.uniform([batch, 1, 1, 1], 0.0, 1.0) < 0.5
    zero_mask = tf.cast(~(in_box & apply_mask), out.dtype)
    out = out * zero_mask

    return tf.clip_by_value(out, 0.0, 1.0)


def augment_digit_views(
    images: tf.Tensor, max_shift: int = 2
) -> tuple[tf.Tensor, tf.Tensor]:
    """Return two independent digit-safe augmented views (view1, view2)."""
    imgs = tf.cast(images, tf.float32)
    return _single_digit_view(imgs, max_shift=max_shift), _single_digit_view(
        imgs, max_shift=max_shift
    )


def nt_xent_loss(
    z1: tf.Tensor, z2: tf.Tensor, temperature: float = 0.2
) -> tf.Tensor:
    """Compute symmetric NT-Xent (InfoNCE) loss over paired projections (B, D)."""
    z1_n = tf.math.l2_normalize(tf.cast(z1, tf.float32), axis=1, epsilon=1e-8)
    z2_n = tf.math.l2_normalize(tf.cast(z2, tf.float32), axis=1, epsilon=1e-8)
    batch = tf.shape(z1_n)[0]

    reps = tf.concat([z1_n, z2_n], axis=0)  # (2B, D)
    logits = tf.matmul(reps, reps, transpose_b=True) / tf.cast(temperature, tf.float32)

    # Mask self-similarity diagonal so an example never contrasts against itself.
    diag_mask = tf.eye(2 * batch, dtype=tf.float32)
    logits = logits - diag_mask * 1e9

    labels = tf.concat(
        [tf.range(batch, 2 * batch), tf.range(0, batch)], axis=0
    )
    return tf.reduce_mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=logits)
    )


class SimCLRLite:
    """Compact two-view contrastive CNN matching the ConvAutoencoder encoder budget."""

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (28, 28, 1),
        latent_dim: int = 16,
        proj_dim: int = 32,
        temperature: float = 0.2,
        max_shift: int = 2,
    ) -> None:
        self.input_shape = input_shape
        self.latent_dim = int(latent_dim)
        self.proj_dim = int(proj_dim)
        self.temperature = float(temperature)
        self.max_shift = int(max_shift)

        # Shared Conv encoder matching ConvAutoencoder encoder topology.
        enc_in = layers.Input(shape=input_shape, name="input")
        x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu", name="cl_conv1")(enc_in)
        x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu", name="cl_conv2")(x)
        x = layers.Flatten(name="cl_flatten")(x)
        x = layers.Dense(128, activation="relu", name="cl_fc1")(x)
        z = layers.Dense(self.latent_dim, activation=None, name="latent")(x)
        self.encoder = keras.Model(inputs=enc_in, outputs=z, name="simclr_encoder")

        # 2-layer MLP projection head discarded after contrastive pretraining.
        proj_in = layers.Input(shape=(self.latent_dim,), name="proj_in")
        p = layers.Dense(64, activation="relu", name="proj_fc1")(proj_in)
        p = layers.Dense(self.proj_dim, activation=None, name="proj_out")(p)
        self.projector = keras.Model(inputs=proj_in, outputs=p, name="simclr_projector")

        self.model = keras.Model(
            inputs=enc_in,
            outputs=self.projector(self.encoder(enc_in)),
            name="simclr_lite",
        )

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
        seed: int = 42,
    ) -> dict[str, list[float]]:
        """Train encoder and projection head with symmetric NT-Xent loss."""
        optimizer = keras.optimizers.Adam(learning_rate=lr)
        trainable_vars = self.model.trainable_variables
        n_samples = int(x_train.shape[0])
        rng = np.random.default_rng(seed)

        @tf.function
        def train_step(xb: tf.Tensor) -> tf.Tensor:
            v1, v2 = augment_digit_views(xb, max_shift=self.max_shift)
            with tf.GradientTape() as tape:
                p1 = self.projector(self.encoder(v1, training=True), training=True)
                p2 = self.projector(self.encoder(v2, training=True), training=True)
                loss = nt_xent_loss(p1, p2, temperature=self.temperature)
            grads = tape.gradient(loss, trainable_vars)
            optimizer.apply_gradients(zip(grads, trainable_vars))
            return loss

        history: dict[str, list[float]] = {"loss": []}
        for _epoch in range(epochs):
            order = rng.permutation(n_samples)
            batch_losses = []
            for start in range(0, n_samples, batch_size):
                idx = order[start : start + batch_size]
                if idx.size < 4:
                    continue
                xb = tf.constant(x_train[idx], dtype=tf.float32)
                batch_losses.append(float(train_step(xb).numpy()))
            history["loss"].append(float(np.mean(batch_losses)))
        return history

    def encode(
        self, x: np.ndarray, batch_size: int = 256, l2_normalize: bool = True
    ) -> np.ndarray:
        z = self.encoder.predict(x, batch_size=batch_size, verbose=0).astype(np.float32)
        if l2_normalize:
            norms = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(norms, 1e-8)
        return z
