"""Unit and gradient tests for Keras 3 clustering models and Projector export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from image_clustering.data import SYNTHETIC_CLASSES, export_tensorboard_projector, load_image_dataset
from image_clustering.models import (
    ConvAutoencoder,
    DECModel,
    SimCLRLite,
    StudentTClusteringLayer,
    SupervisedProjectorCNN,
    nt_xent_loss,
    target_distribution,
)


def _shannon_entropy(p: np.ndarray) -> np.ndarray:
    p_safe = np.maximum(p, 1e-12)
    return -np.sum(p_safe * np.log(p_safe), axis=1)


def test_supervised_projector_cnn_eval_determinism():
    bundle = load_image_dataset("synthetic", train_limit=40, test_limit=16, seed=0)
    cnn = SupervisedProjectorCNN(latent_dim=12, num_classes=10, dropout=0.5)

    # Functional encoder avoids Keras 3 Sequential.input AttributeError.
    out_probs = cnn.model(bundle.x_test, training=False).numpy()
    emb_eval_1 = cnn.encoder(bundle.x_test, training=False).numpy()
    emb_eval_2 = cnn.encoder(bundle.x_test, training=False).numpy()
    assert out_probs.shape == (16, 10)
    assert emb_eval_1.shape == (16, 12)
    assert np.allclose(emb_eval_1, emb_eval_2, atol=1e-7)

    # Dropout makes training=True stochastic across passes.
    p_train_1 = cnn.model(bundle.x_test, training=True).numpy()
    p_train_2 = cnn.model(bundle.x_test, training=True).numpy()
    assert not np.allclose(p_train_1, p_train_2, atol=1e-5)


def test_conv_autoencoder_linear_bottleneck_and_bounds():
    bundle = load_image_dataset("synthetic", train_limit=32, test_limit=16, seed=1)
    ae = ConvAutoencoder(latent_dim=16)

    z = ae.encode(bundle.x_test)
    rec = ae.reconstruct(bundle.x_test)
    assert z.shape == (16, 16)
    assert rec.shape == (16, 28, 28, 1)
    assert float(z.min()) < 0.0 < float(z.max())
    assert 0.0 <= float(rec.min()) and float(rec.max()) <= 1.0


def test_student_t_and_target_distribution_properties():
    layer = StudentTClusteringLayer(n_clusters=5, alpha=1.0)
    z = tf.random.normal((12, 8), seed=42)
    q = layer(z).numpy()
    assert q.shape == (12, 5)
    assert np.allclose(q.sum(axis=1), 1.0, atol=1e-5)

    # Uniform rows stay uniform.
    q_uni = np.full((6, 4), 0.25, dtype=np.float32)
    assert np.allclose(target_distribution(q_uni), q_uni, atol=1e-6)

    # Balanced non-uniform rows strictly sharpen (lower Shannon entropy).
    q_skew = np.array(
        [
            [0.60, 0.20, 0.10, 0.10],
            [0.10, 0.60, 0.20, 0.10],
            [0.10, 0.10, 0.60, 0.20],
            [0.20, 0.10, 0.10, 0.60],
        ],
        dtype=np.float32,
    )
    p_skew = target_distribution(q_skew)
    assert np.allclose(p_skew.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(_shannon_entropy(p_skew) < _shannon_entropy(q_skew))


def test_dec_and_idec_finite_gradients():
    bundle = load_image_dataset("synthetic", train_limit=48, test_limit=16, seed=2)
    for rec_weight in (0.0, 1.0):
        ae = ConvAutoencoder(latent_dim=8)
        dec = DECModel(ae, n_clusters=4, rec_weight=rec_weight)
        dec.initialize_clusters(bundle.x_train, seed=2)

        xb = tf.constant(bundle.x_train[:16], dtype=tf.float32)
        pb = tf.constant(target_distribution(dec.predict_soft(bundle.x_train[:16])))
        with tf.GradientTape() as tape:
            zb = dec.encoder(xb, training=True)
            qb = dec.clustering_layer(zb)
            loss = tf.reduce_mean(
                tf.reduce_sum(pb * tf.math.log(tf.maximum(pb, 1e-8) / tf.maximum(qb, 1e-8)), axis=1)
            )
            if rec_weight > 0.0:
                loss += rec_weight * tf.reduce_mean(tf.square(xb - dec.decoder(zb, training=True)))

        watch_vars = list(dec.encoder.trainable_variables) + list(
            dec.clustering_layer.trainable_variables
        )
        grads = tape.gradient(loss, watch_vars)
        assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)


def test_simclr_nt_xent_symmetry_and_alignment():
    rng = np.random.default_rng(11)
    a = tf.constant(rng.normal(size=(16, 12)).astype(np.float32))
    b = tf.constant(rng.normal(size=(16, 12)).astype(np.float32))

    loss_ab = float(nt_xent_loss(a, b, temperature=0.2).numpy())
    loss_ba = float(nt_xent_loss(b, a, temperature=0.2).numpy())
    assert np.isfinite(loss_ab)
    assert np.isclose(loss_ab, loss_ba, atol=1e-5)

    loss_aligned = float(nt_xent_loss(a, a, temperature=0.2).numpy())
    loss_anti = float(nt_xent_loss(a, -a, temperature=0.2).numpy())
    assert loss_aligned < loss_anti

    cl = SimCLRLite(latent_dim=8, proj_dim=16)
    z = cl.encode(np.zeros((8, 28, 28, 1), dtype=np.float32), l2_normalize=True)
    assert z.shape == (8, 8)
    assert np.all(np.isfinite(z))


def test_export_tensorboard_projector_files(tmp_path: Path):
    bundle = load_image_dataset("synthetic", train_limit=20, test_limit=16, seed=3)
    emb = np.random.default_rng(3).normal(size=(16, 8)).astype(np.float32)
    preds = np.arange(16) % 4

    paths = export_tensorboard_projector(
        embeddings=emb,
        images=bundle.x_test,
        labels=bundle.y_test,
        class_names=SYNTHETIC_CLASSES,
        log_dir=tmp_path / "proj",
        predicted_clusters=preds,
    )

    meta_lines = Path(paths["metadata"]).read_text(encoding="utf-8").strip().splitlines()
    assert meta_lines[0] == "true_label\tpred_cluster"
    assert len(meta_lines) == 17

    with Image.open(paths["sprite"]) as sprite:
        assert sprite.size == (28 * 4, 28 * 4)

    cfg_text = Path(paths["config"]).read_text(encoding="utf-8")
    assert 'metadata_path: "metadata.tsv"' in cfg_text
    assert 'image_path: "sprite.jpg"' in cfg_text
    assert (tmp_path / "proj" / "checkpoint").exists()
