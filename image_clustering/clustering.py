"""Vectorized k-Means++ clustering and deterministic 2D PCA projection."""

from __future__ import annotations

import numpy as np


def _pairwise_sq_dists(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Compute squared Euclidean distances of shape (N, K)."""
    x_sq = np.sum(x * x, axis=1, keepdims=True)
    c_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T
    return np.maximum(x_sq + c_sq - 2.0 * (x @ centroids.T), 0.0)


def _kmeans_plus_plus_init(
    x: np.ndarray, n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
    """Pick initial centroids using D^2-weighted k-Means++ sampling."""
    n_samples = x.shape[0]
    centroids = np.empty((n_clusters, x.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = x[first_idx]

    min_dist_sq = np.sum((x - centroids[0]) ** 2, axis=1)
    for k in range(1, n_clusters):
        total = float(min_dist_sq.sum())
        if total <= 1e-12:
            next_idx = int(rng.integers(0, n_samples))
        else:
            probs = min_dist_sq / total
            next_idx = int(rng.choice(n_samples, p=probs))
        centroids[k] = x[next_idx]
        dist_sq = np.sum((x - centroids[k]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    return centroids


def kmeans_plusplus(
    x: np.ndarray,
    n_clusters: int,
    max_iter: int = 100,
    n_init: int = 8,
    tol: float = 1e-4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run vectorized k-Means++ with empty-cluster re-seeding.

    Args:
        x: Feature matrix of shape (N, D).
        n_clusters: Number of clusters K.
        max_iter: Maximum Lloyd iterations per restart.
        n_init: Number of random k-Means++ restarts (lowest inertia wins).
        tol: Centroid shift norm tolerance for early stopping.
        seed: Random seed for reproducible initialization.

    Returns:
        Tuple (labels, centroids, inertia) where labels is int64 (N,) and
        centroids is float32 (K, D).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {arr.shape}")
    if n_clusters < 1 or n_clusters > arr.shape[0]:
        raise ValueError(
            f"n_clusters={n_clusters} must be in [1, {arr.shape[0]}]"
        )

    rng = np.random.default_rng(seed)
    best_inertia = np.inf
    best_labels = np.zeros(arr.shape[0], dtype=np.int64)
    best_centroids = np.zeros((n_clusters, arr.shape[1]), dtype=np.float64)

    for _ in range(max(1, n_init)):
        centroids = _kmeans_plus_plus_init(arr, n_clusters, rng)
        labels = np.zeros(arr.shape[0], dtype=np.int64)

        for _step in range(max_iter):
            dist_sq = _pairwise_sq_dists(arr, centroids)
            labels = np.argmin(dist_sq, axis=1)
            new_centroids = np.empty_like(centroids)

            for k in range(n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = arr[mask].mean(axis=0)
                else:
                    # Re-seed empty cluster to the point farthest from its centroid.
                    assigned_dist = dist_sq[np.arange(arr.shape[0]), labels]
                    farthest_idx = int(np.argmax(assigned_dist))
                    new_centroids[k] = arr[farthest_idx]
                    labels[farthest_idx] = k

            shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            if shift <= tol:
                break

        final_dist_sq = _pairwise_sq_dists(arr, centroids)
        labels = np.argmin(final_dist_sq, axis=1)
        inertia = float(np.sum(final_dist_sq[np.arange(arr.shape[0]), labels]))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.astype(np.int64)
            best_centroids = centroids

    return best_labels, best_centroids.astype(np.float32), best_inertia


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute deterministic mean-centered SVD 2D PCA projection.

    Applies a canonical sign convention (largest-magnitude entry of each
    principal vector is positive) so plots remain stable across BLAS builds.

    Returns:
        Tuple (coords_2d, explained_variance_ratio) of shapes (N, 2) and (2,).
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >= 2 rows, got {arr.shape}")

    centered = arr - arr.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s * s))
    if total_var <= 1e-12:
        return (
            np.zeros((arr.shape[0], 2), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
        )

    n_comp = min(2, vt.shape[0])
    components = vt[:n_comp].copy()
    for i in range(n_comp):
        pivot = int(np.argmax(np.abs(components[i])))
        if components[i, pivot] < 0.0:
            components[i] = -components[i]

    coords = centered @ components.T
    ratios = (s[:n_comp] ** 2) / total_var

    if n_comp < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - n_comp)))
        ratios = np.pad(ratios, (0, 2 - n_comp))

    return coords.astype(np.float32), ratios.astype(np.float32)
