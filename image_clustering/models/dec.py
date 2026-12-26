"""Deep Embedded Clustering (DEC) and Improved DEC (IDEC) in Keras 3."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from image_clustering.clustering import kmeans_plusplus
from image_clustering.metrics import clustering_accuracy, normalized_mutual_info
from image_clustering.models.conv_autoencoder import ConvAutoencoder


@keras.utils.register_keras_serializable(package="image_clustering")
class StudentTClusteringLayer(layers.Layer):
    """Maps latent vectors z to Student-t soft cluster assignments q_{ij}.

    q_{ij} = (1 + ||z_i - mu_j||^2 / alpha)^(-(alpha + 1) / 2), normalized over j.
    """

    def __init__(self, n_clusters: int, alpha: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.clusters: tf.Variable | None = None

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        latent_dim = int(input_shape[-1])
        self.clusters = self.add_weight(
            name="clusters",
            shape=(self.n_clusters, latent_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        # (B, 1, D) - (1, K, D) -> (B, K) squared Euclidean distances.
        diff = tf.expand_dims(inputs, axis=1) - tf.expand_dims(self.clusters, axis=0)
        dist_sq = tf.reduce_sum(tf.square(diff), axis=-1)
        q = tf.pow(1.0 + dist_sq / self.alpha, -(self.alpha + 1.0) / 2.0)
        q = q / tf.maximum(tf.reduce_sum(q, axis=1, keepdims=True), 1e-12)
        return tf.clip_by_value(q, 1e-8, 1.0)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"n_clusters": self.n_clusters, "alpha": self.alpha})
        return cfg


def target_distribution(q: np.ndarray | tf.Tensor) -> np.ndarray | tf.Tensor:
    """Compute frequency-normalized DEC target distribution P from soft Q.

    p_{ij} = (q_{ij}^2 / sum_i q_{ij}) / sum_{j'} (q_{ij'}^2 / sum_i q_{ij'}).
    Squaring sharpens confident assignments while dividing by cluster soft-count
    discourages large clusters from swallowing smaller ones.
    """
    if isinstance(q, tf.Tensor):
        q_safe = tf.maximum(q, 1e-8)
        freq = tf.maximum(tf.reduce_sum(q_safe, axis=0, keepdims=True), 1e-8)
        weight = tf.square(q_safe) / freq
        return weight / tf.maximum(tf.reduce_sum(weight, axis=1, keepdims=True), 1e-12)

    arr = np.maximum(np.asarray(q, dtype=np.float64), 1e-8)
    freq = np.maximum(np.sum(arr, axis=0, keepdims=True), 1e-8)
    weight = (arr ** 2) / freq
    p = weight / np.maximum(np.sum(weight, axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


class DECModel:
    """Deep Embedded Clustering (rec_weight=0) and IDEC (rec_weight>0).

    Optimizes:
        L = KL(P || Q) + rec_weight * MSE(x, x_hat)
    where P is computed from detached full-dataset soft assignments Q at each
    ``update_interval`` epoch boundary so gradients never flow through P.
    """

    def __init__(
        self,
        autoencoder: ConvAutoencoder,
        n_clusters: int = 10,
        alpha: float = 1.0,
        rec_weight: float = 15.0,
    ) -> None:
        self.autoencoder = autoencoder
        self.encoder = autoencoder.encoder
        self.decoder = autoencoder.decoder
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.rec_weight = float(rec_weight)

        self.clustering_layer = StudentTClusteringLayer(
            n_clusters=self.n_clusters,
            alpha=self.alpha,
            name="student_t_clustering",
        )
        # Build clustering layer eagerly so trainable variables exist immediately.
        enc_in = self.encoder.input
        z = self.encoder(enc_in)
        q = self.clustering_layer(z)
        x_hat = self.decoder(z)
        self.model = keras.Model(inputs=enc_in, outputs=[q, x_hat], name="dec_idec")
        self._initialized = False

    def count_params(self) -> int:
        if self.rec_weight > 0.0:
            return int(self.model.count_params())
        return int(self.encoder.count_params() + np.prod(self.clustering_layer.clusters.shape))

    def initialize_clusters(
        self, x: np.ndarray, n_init: int = 10, seed: int = 42
    ) -> np.ndarray:
        """Seed Student-t centroids with k-Means++ on current encoder latents."""
        z = self.autoencoder.encode(x)
        labels, centroids, _ = kmeans_plusplus(
            z, n_clusters=self.n_clusters, max_iter=60, n_init=n_init, seed=seed
        )
        self.clustering_layer.set_weights([centroids.astype(np.float32)])
        self._initialized = True
        return labels

    def predict_soft(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        z = self.autoencoder.encode(x, batch_size=batch_size)
        q = self.clustering_layer(tf.constant(z, dtype=tf.float32)).numpy()
        return q.astype(np.float32)

    def predict_clusters(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        return np.argmax(self.predict_soft(x, batch_size=batch_size), axis=1).astype(np.int64)

    def encode(
        self, x: np.ndarray, batch_size: int = 256, l2_normalize: bool = False
    ) -> np.ndarray:
        return self.autoencoder.encode(x, batch_size=batch_size, l2_normalize=l2_normalize)

    def fit(
        self,
        x_train: np.ndarray,
        epochs: int = 12,
        batch_size: int = 256,
        lr: float = 5e-4,
        update_interval: int = 1,
        tol: float = 1e-3,
        x_eval: np.ndarray | None = None,
        y_eval: np.ndarray | None = None,
        seed: int = 42,
    ) -> dict[str, list[float]]:
        """Run alternating target-distribution refresh and KL (+ optional MSE) updates."""
        if not self._initialized:
            self.initialize_clusters(x_train, seed=seed)

        optimizer = keras.optimizers.Adam(learning_rate=lr)
        n_samples = int(x_train.shape[0])
        rng = np.random.default_rng(seed)

        trainable_vars = (
            list(self.model.trainable_variables)
            if self.rec_weight > 0.0
            else list(self.encoder.trainable_variables) + list(self.clustering_layer.trainable_variables)
        )
        rec_w = tf.constant(self.rec_weight, dtype=tf.float32)

        @tf.function
        def train_step(xb: tf.Tensor, pb: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
            with tf.GradientTape() as tape:
                zb = self.encoder(xb, training=True)
                qb = self.clustering_layer(zb)
                # KL(P || Q) per sample, averaged over batch.
                p_safe = tf.maximum(pb, 1e-8)
                q_safe = tf.maximum(qb, 1e-8)
                kl = tf.reduce_mean(tf.reduce_sum(p_safe * tf.math.log(p_safe / q_safe), axis=1))
                if self.rec_weight > 0.0:
                    xh = self.decoder(zb, training=True)
                    rec = tf.reduce_mean(tf.square(xb - xh))
                    total = kl + rec_w * rec
                else:
                    rec = tf.constant(0.0, dtype=tf.float32)
                    total = kl
            grads = tape.gradient(total, trainable_vars)
            optimizer.apply_gradients(zip(grads, trainable_vars))
            return total, kl, rec

        history: dict[str, list[float]] = {
            "loss": [],
            "kl_loss": [],
            "rec_loss": [],
            "delta": [],
        }
        if x_eval is not None and y_eval is not None:
            history["eval_acc"] = []
            history["eval_nmi"] = []

        y_pred_last: np.ndarray | None = None
        p_all: np.ndarray | None = None

        for epoch in range(epochs):
            if p_all is None or epoch % max(1, update_interval) == 0:
                q_all = self.predict_soft(x_train, batch_size=batch_size)
                y_pred = np.argmax(q_all, axis=1)
                p_all = target_distribution(q_all)
                if y_pred_last is None:
                    delta = 1.0
                else:
                    delta = float(np.mean(y_pred != y_pred_last))
                y_pred_last = y_pred
            else:
                delta = history["delta"][-1]

            order = rng.permutation(n_samples)
            losses, kls, recs = [], [], []
            for start in range(0, n_samples, batch_size):
                idx = order[start : start + batch_size]
                xb = tf.constant(x_train[idx], dtype=tf.float32)
                pb = tf.constant(p_all[idx], dtype=tf.float32)
                tot, kl, rec = train_step(xb, pb)
                losses.append(float(tot.numpy()))
                kls.append(float(kl.numpy()))
                recs.append(float(rec.numpy()))

            history["loss"].append(float(np.mean(losses)))
            history["kl_loss"].append(float(np.mean(kls)))
            history["rec_loss"].append(float(np.mean(recs)))
            history["delta"].append(delta)

            if x_eval is not None and y_eval is not None:
                eval_pred = self.predict_clusters(x_eval, batch_size=batch_size)
                history["eval_acc"].append(clustering_accuracy(y_eval, eval_pred))
                history["eval_nmi"].append(normalized_mutual_info(y_eval, eval_pred))

            if epoch >= 2 and tol > 0.0 and delta < tol:
                break

        return history
