"""Unit and mathematical property tests for clustering metrics, k-Means++, and PCA."""

from __future__ import annotations

import itertools

import numpy as np

from image_clustering.clustering import kmeans_plusplus, pca_2d
from image_clustering.metrics import (
    adjusted_rand_index,
    align_cluster_labels,
    clustering_accuracy,
    evaluate_clustering,
    hungarian_match,
    normalized_mutual_info,
    silhouette_score,
)


def test_hungarian_match_matches_bruteforce():
    rng = np.random.default_rng(7)
    for _ in range(10):
        cost = rng.uniform(0.0, 10.0, size=(6, 6))
        rows, cols = hungarian_match(cost)
        algo_sum = float(cost[rows, cols].sum())

        best_sum = min(
            float(sum(cost[r, c] for r, c in enumerate(perm)))
            for perm in itertools.permutations(range(6))
        )
        assert np.isclose(algo_sum, best_sum, atol=1e-9)


def test_hungarian_match_rectangular():
    cost = np.array(
        [
            [4.0, 1.0, 3.0, 2.0],
            [2.0, 0.0, 5.0, 7.0],
        ]
    )
    rows, cols = hungarian_match(cost)
    assert len(rows) == 2
    assert np.isclose(cost[rows, cols].sum(), 2.0)

    # Tall matrix (transposed branch).
    rows_t, cols_t = hungarian_match(cost.T)
    assert len(rows_t) == 2
    assert np.isclose(cost.T[rows_t, cols_t].sum(), 2.0)


def test_clustering_metrics_permutation_invariance_and_bounds():
    y_true = np.repeat(np.arange(5), 25)
    perm = np.array([3, 0, 4, 1, 2])
    y_pred = perm[y_true]

    assert np.isclose(clustering_accuracy(y_true, y_pred), 1.0)
    aligned, mapping = align_cluster_labels(y_true, y_pred)
    assert np.array_equal(aligned, y_true)
    assert len(mapping) == 5

    nmi_ab = normalized_mutual_info(y_true, y_pred)
    nmi_ba = normalized_mutual_info(y_pred, y_true)
    assert np.isclose(nmi_ab, 1.0)
    assert np.isclose(nmi_ab, nmi_ba)

    assert np.isclose(adjusted_rand_index(y_true, y_pred), 1.0)

    # Independent random labels should yield near-zero ARI and bounded NMI.
    rng = np.random.default_rng(123)
    y_rand = rng.integers(0, 5, size=y_true.size)
    assert adjusted_rand_index(y_true, y_rand) < 0.1
    assert 0.0 <= normalized_mutual_info(y_true, y_rand) <= 1.0

    # Degenerate constant prediction handles zero entropy cleanly.
    y_const = np.zeros_like(y_true)
    assert normalized_mutual_info(y_true, y_const) == 0.0
    assert silhouette_score(rng.normal(size=(y_true.size, 4)), y_const) == 0.0


def test_kmeans_plusplus_silhouette_and_pca_determinism():
    rng = np.random.default_rng(42)
    centers = np.array(
        [
            [-6.0, -6.0, 0.0, 0.0],
            [6.0, -6.0, 0.0, 0.0],
            [-6.0, 6.0, 0.0, 0.0],
            [6.0, 6.0, 0.0, 0.0],
        ]
    )
    x = np.vstack([c + rng.normal(0.0, 0.5, size=(40, 4)) for c in centers])
    y_true = np.repeat(np.arange(4), 40)

    labels, centroids, inertia = kmeans_plusplus(x, n_clusters=4, n_init=6, seed=42)
    assert centroids.shape == (4, 4)
    assert inertia > 0.0
    metrics = evaluate_clustering(y_true, labels, embeddings=x, seed=42)
    assert np.isclose(metrics["acc"], 1.0)
    assert np.isclose(metrics["nmi"], 1.0)
    assert np.isclose(metrics["ari"], 1.0)
    assert metrics["silhouette"] > 0.65

    coords1, var1 = pca_2d(x)
    coords2, var2 = pca_2d(x)
    assert coords1.shape == (160, 2)
    assert np.allclose(coords1, coords2, atol=1e-6)
    assert np.allclose(var1, var2, atol=1e-6)
    assert float(var1.sum()) <= 1.0 + 1e-6
