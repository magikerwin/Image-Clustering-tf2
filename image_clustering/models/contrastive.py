"""Self-supervised SimCLR-Lite with digit-safe augmentations and NT-Xent loss."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _single_digit_view(images: tf.Tensor, max_shift: int = 2) -> tf.Tensor:
    """Generate one stochastic digit-safe augmented view for a batch (B, H, W, C).

    Applies zoom-crop via ``crop_and_resize``, gamma/gain contrast jitter,
    additive stroke noise, and a small 5x5 random cutout to break the
    total-pixel-brightness shortcut. Intentionally avoids horizontal/vertical
    flips because flipping turns MNIST strokes (such as 6/9 or 2/5) into
    semantically different digits.
    """
    shape = tf.shape(images)
    batch, h, w = shape[0], shape[1], shape[2]

    # 1. Pad and apply batched random zoom-crop resized back to (H, W).
    pad = max(4, int(max_shift))
    padded = tf.pad(
        images,
        [[0, 0], [pad, pad], [pad, pad], [0, 0]],
        mode="CONSTANT",
        constant_values=0.0,
    )
    span = tf.random.uniform([batch], 0.62, 0.88, dtype=tf.float32)
    max_off = tf.maximum(1.0 - span, 1e-4)
    y1 = tf.random.uniform([batch], 0.0, 1.0, dtype=tf.float32) * max_off
    x1 = tf.random.uniform([batch], 0.0, 1.0, dtype=tf.float32) * max_off
    boxes = tf.stack([y1, x1, y1 + span, x1 + span], axis=1)
    out = tf.image.crop_and_resize(padded, boxes, tf.range(batch), [h, w])

    # 2. Random gain and gamma contrast jitter in [0.7, 1.35].
    gain = tf.random.uniform([batch, 1, 1, 1], 0.7, 1.35, dtype=out.dtype)
    gamma = tf.random.uniform([batch, 1, 1, 1], 0.7, 1.35, dtype=out.dtype)
    out = tf.pow(tf.maximum(out * gain, 1e-6), gamma)

    # 3. Additive Gaussian stroke noise (sigma = 0.06).
    out = out + tf.random.normal(shape, mean=0.0, stddev=0.06, dtype=out.dtype)

    # 4. Small 5x5 random cutout patch (applied with 50% probability per image).
    cut = 5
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
    z1: tf.Tensor, z2: tf.Tensor, temperature: float = 0.15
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
    """Compact two-view contrastive CNN with BatchNorm and zoom-crop invariance."""

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (28, 28, 1),
        latent_dim: int = 10,
        proj_dim: int = 32,
        temperature: float = 0.15,
        max_shift: int = 4,
    ) -> None:
        self.input_shape = input_shape
        self.latent_dim = int(latent_dim)
        self.proj_dim = int(proj_dim)
        self.temperature = float(temperature)
        self.max_shift = int(max_shift)

        # Shared Conv encoder with BatchNorm before ReLU in each hidden block.
        enc_in = layers.Input(shape=input_shape, name="input")
        x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False, name="cl_conv1")(enc_in)
        x = layers.BatchNormalization(name="cl_bn1")(x)
        x = layers.Activation("relu", name="cl_relu1")(x)
        x = layers.Conv2D(64, 3, strides=2, padding="same", use_bias=False, name="cl_conv2")(x)
        x = layers.BatchNormalization(name="cl_bn2")(x)
        x = layers.Activation("relu", name="cl_relu2")(x)
        x = layers.Flatten(name="cl_flatten")(x)
        x = layers.Dense(128, use_bias=False, name="cl_fc1")(x)
        x = layers.BatchNormalization(name="cl_bn3")(x)
        x = layers.Activation("relu", name="cl_relu3")(x)
        z = layers.Dense(self.latent_dim, activation=None, name="latent")(x)
        self.encoder = keras.Model(inputs=enc_in, outputs=z, name="simclr_encoder")

        # 2-layer MLP projection head discarded after contrastive pretraining.
        proj_in = layers.Input(shape=(self.latent_dim,), name="proj_in")
        p = layers.Dense(64, use_bias=False, name="proj_fc1")(proj_in)
        p = layers.BatchNormalization(name="proj_bn1")(p)
        p = layers.Activation("relu", name="proj_relu1")(p)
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
        epochs: int = 20,
        batch_size: int = 256,
        lr: float = 2e-3,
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
        chunks = []
        for start in range(0, x.shape[0], batch_size):
            xb = tf.constant(x[start : start + batch_size], dtype=tf.float32)
            chunks.append(self.encoder(xb, training=False).numpy())
        z = np.concatenate(chunks, axis=0).astype(np.float32)
        if l2_normalize:
            norms = np.linalg.norm(z, axis=1, keepdims=True)
            z = z / np.maximum(norms, 1e-8)
        return z
