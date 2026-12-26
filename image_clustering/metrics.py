"""Pure-NumPy evaluation metrics for unsupervised image clustering."""

from __future__ import annotations

import numpy as np


def hungarian_match(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve minimum-cost linear sum assignment via Kuhn-Munkres (O(N^2 * M)).

    Supports arbitrary rectangular 2D float cost matrices without requiring SciPy.

    Args:
        cost_matrix: 2D array of shape (n_rows, n_cols).

    Returns:
        Tuple of 1D integer arrays (row_ind, col_ind) of length min(n_rows, n_cols)
        sorted by row_ind, minimizing sum(cost_matrix[row_ind, col_ind]).
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {cost.shape}")
    if cost.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True

    # 1-indexed shortest-augmenting-path Hungarian algorithm (n_rows <= n_cols).
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r = int(p[j]) - 1
            c = j - 1
            if transposed:
                row_pairs.append((c, r))
            else:
                row_pairs.append((r, c))

    row_pairs.sort(key=lambda pair: pair[0])
    row_ind = np.array([pair[0] for pair in row_pairs], dtype=np.int64)
    col_ind = np.array([pair[1] for pair in row_pairs], dtype=np.int64)
    return row_ind, col_ind


def _contingency_matrix(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute contingency matrix counts[class_idx, cluster_idx]."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Label shapes differ: {yt.shape} vs {yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot compute clustering metrics on empty arrays")

    true_classes, true_inv = np.unique(yt, return_inverse=True)
    pred_clusters, pred_inv = np.unique(yp, return_inverse=True)
    counts = np.zeros((true_classes.size, pred_clusters.size), dtype=np.int64)
    np.add.at(counts, (true_inv, pred_inv), 1)
    return counts, true_classes, pred_clusters


def align_cluster_labels(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, dict[int, int]]:
    """Map predicted cluster IDs to ground-truth class IDs via optimal matching.

    Returns:
        (aligned_pred, cluster_to_class) where unmatched clusters map to -1.
    """
    counts, true_classes, pred_clusters = _contingency_matrix(y_true, y_pred)
    cost = counts.max() - counts
    row_ind, col_ind = hungarian_match(cost)

    mapping: dict[int, int] = {int(c): -1 for c in pred_clusters}
    for r, c in zip(row_ind, col_ind):
        mapping[int(pred_clusters[c])] = int(true_classes[r])

    yp = np.asarray(y_pred).ravel()
    aligned = np.array([mapping[int(val)] for val in yp], dtype=np.int64)
    return aligned, mapping


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute optimal Hungarian-matched unsupervised clustering accuracy (ACC)."""
    counts, _, _ = _contingency_matrix(y_true, y_pred)
    row_ind, col_ind = hungarian_match(counts.max() - counts)
    total_correct = int(counts[row_ind, col_ind].sum())
    return float(total_correct / counts.sum())


def normalized_mutual_info(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute arithmetic-mean Normalized Mutual Information: 2*I(Y;C)/(H(Y)+H(C))."""
    counts, _, _ = _contingency_matrix(y_true, y_pred)
    n = float(counts.sum())
    if n == 0.0:
        return 0.0

    p_ij = counts.astype(np.float64) / n
    p_i = p_ij.sum(axis=1)
    p_j = p_ij.sum(axis=0)

    nz_i = p_i > 0.0
    nz_j = p_j > 0.0
    h_y = float(-np.sum(p_i[nz_i] * np.log(p_i[nz_i])))
    h_c = float(-np.sum(p_j[nz_j] * np.log(p_j[nz_j])))

    if h_y + h_c <= 1e-12:
        return 1.0 if counts.shape == (1, 1) else 0.0

    nz = p_ij > 0.0
    outer = np.outer(p_i, p_j)
    mi = float(np.sum(p_ij[nz] * np.log(p_ij[nz] / outer[nz])))
    nmi = (2.0 * mi) / (h_y + h_c)
    return float(np.clip(nmi, 0.0, 1.0))


def _comb2(arr: np.ndarray | float) -> np.ndarray | float:
    """Return n choose 2 vectorized, zero for n < 2."""
    a = np.asarray(arr, dtype=np.float64)
    return np.where(a >= 2.0, a * (a - 1.0) * 0.5, 0.0)


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute exact Hubert-Arabie Adjusted Rand Index (ARI)."""
    counts, _, _ = _contingency_matrix(y_true, y_pred)
    n = float(counts.sum())
    total_pairs = float(_comb2(n))
    if total_pairs <= 0.0:
        return 1.0

    sum_comb_c = float(np.sum(_comb2(counts)))
    sum_comb_a = float(np.sum(_comb2(counts.sum(axis=1))))
    sum_comb_b = float(np.sum(_comb2(counts.sum(axis=0))))

    expected = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) <= 1e-12:
        return 1.0 if abs(sum_comb_c - expected) <= 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def silhouette_score(
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 1000,
    seed: int = 42,
) -> float:
    """Compute vectorized Euclidean silhouette score in [-1, 1]."""
    x = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels).ravel()
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Expected (N, D) embeddings matching (N,) labels, got {x.shape}, {y.shape}")

    unique_labels = np.unique(y)
    if unique_labels.size < 2 or x.shape[0] < 3:
        return 0.0

    if x.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(x.shape[0], size=max_samples, replace=False)
        x = x[idx]
        y = y[idx]
        unique_labels = np.unique(y)
        if unique_labels.size < 2:
            return 0.0

    sq_norms = np.sum(x * x, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * (x @ x.T), 0.0)
    dist = np.sqrt(dist_sq)

    n = x.shape[0]
    scores = np.zeros(n, dtype=np.float64)

    for label in unique_labels:
        mask = y == label
        count = int(mask.sum())
        if count <= 1:
            scores[mask] = 0.0
            continue

        intra = dist[np.ix_(mask, mask)].sum(axis=1) / float(count - 1)
        nearest_inter = np.full(count, np.inf, dtype=np.float64)
        for other in unique_labels:
            if other == label:
                continue
            other_mask = y == other
            inter = dist[np.ix_(mask, other_mask)].mean(axis=1)
            nearest_inter = np.minimum(nearest_inter, inter)

        denom = np.maximum(intra, nearest_inter)
        scores[mask] = np.where(denom > 1e-12, (nearest_inter - intra) / denom, 0.0)

    return float(np.mean(scores))


def evaluate_clustering(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    embeddings: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Return ACC, NMI, ARI, and optional Euclidean Silhouette score."""
    result = {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": normalized_mutual_info(y_true, y_pred),
        "ari": adjusted_rand_index(y_true, y_pred),
    }
    if embeddings is not None:
        result["silhouette"] = silhouette_score(embeddings, y_pred, seed=seed)
    return result
