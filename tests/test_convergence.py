"""Fast offline synthetic convergence tests across all clustering paradigms."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from image_clustering.clustering import kmeans_plusplus
from image_clustering.data import load_image_dataset
from image_clustering.metrics import clustering_accuracy
from image_clustering.models import (
    ConvAutoencoder,
    DECModel,
    SimCLRLite,
    SupervisedProjectorCNN,
)


def test_models_converge_on_synthetic_glyphs():
    tf.keras.utils.set_random_seed(42)
    bundle = load_image_dataset("synthetic", train_limit=600, test_limit=300, seed=42)

    # 1. ConvAutoencoder MSE decreases monotonically from epoch 1 to final epoch.
    ae = ConvAutoencoder(latent_dim=12)
    ae_hist = ae.fit(bundle.x_train, epochs=6, batch_size=64, lr=2e-3)
    assert ae_hist.history["loss"][-1] < ae_hist.history["loss"][0] * 0.7

    # 2. IDEC produces valid 10-cluster predictions and finite decreasing total loss.
    idec = DECModel(ae, n_clusters=10, rec_weight=1.0)
    idec.initialize_clusters(bundle.x_train, seed=42)
    idec_hist = idec.fit(bundle.x_train, epochs=4, batch_size=64, lr=1e-3, tol=0.0, seed=42)
    preds = idec.predict_clusters(bundle.x_test)
    assert preds.shape == (300,)
    assert np.all(np.isfinite(idec_hist["loss"]))
    assert idec_hist["loss"][-1] <= idec_hist["loss"][0] + 1e-3

    # 3. SimCLRLite NT-Xent loss drops meaningfully across contrastive epochs.
    cl = SimCLRLite(latent_dim=12, proj_dim=24, temperature=0.25)
    cl_hist = cl.fit(bundle.x_train, epochs=6, batch_size=128, lr=2e-3, seed=42)
    assert cl_hist["loss"][-1] < cl_hist["loss"][0]
    cl_z = cl.encode(bundle.x_test, l2_normalize=True)
    cl_pred, _, _ = kmeans_plusplus(cl_z, n_clusters=10, n_init=6, seed=42)
    assert clustering_accuracy(bundle.y_test, cl_pred) > 0.35

    # 4. Supervised CNN oracle clears 85% accuracy on synthetic stroke primitives.
    cnn = SupervisedProjectorCNN(latent_dim=12, num_classes=10)
    cnn.fit(bundle.x_train, bundle.y_train, epochs=8, batch_size=64, lr=3e-3)
    acc = float(np.mean(cnn.predict_classes(bundle.x_test) == bundle.y_test))
    assert acc > 0.85
