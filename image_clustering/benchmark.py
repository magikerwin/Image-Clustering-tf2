"""Unified CLI benchmark comparing 7 image clustering methods on shared splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from image_clustering.clustering import kmeans_plusplus, pca_2d
from image_clustering.data import DatasetBundle, load_image_dataset
from image_clustering.metrics import (
    align_cluster_labels,
    evaluate_clustering,
)
from image_clustering.models import (
    ConvAutoencoder,
    DECModel,
    SimCLRLite,
    SupervisedProjectorCNN,
    target_distribution,
)


def _fit_pca(x_train: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean-centered SVD PCA on training split (no test leakage)."""
    arr = np.asarray(x_train, dtype=np.float64)
    mean = arr.mean(axis=0, keepdims=True)
    centered = arr - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(n_components, vt.shape[0])
    comps = vt[:k].copy()
    for i in range(k):
        pivot = int(np.argmax(np.abs(comps[i])))
        if comps[i, pivot] < 0.0:
            comps[i] = -comps[i]
    return mean, comps


def _transform_pca(x: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float64) - mean) @ comps.T).astype(np.float32)


def _stratified_indices(y: np.ndarray, count: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_cls = max(1, count // classes.size)
    chosen: list[np.ndarray] = []
    for c in classes:
        idx = np.flatnonzero(y == c)
        chosen.append(rng.choice(idx, size=min(per_cls, idx.size), replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out[:count]


def _find_failure_specimen(
    x_test: np.ndarray,
    y_test: np.ndarray,
    raw_flat: np.ndarray,
    raw_centroids: np.ndarray,
    raw_aligned: np.ndarray,
    idec_q: np.ndarray,
    idec_p: np.ndarray,
    idec_aligned: np.ndarray,
    idec_cluster_map: dict[int, int],
    class_a: int = 4,
    class_b: int = 9,
) -> dict:
    """Find a real test image of class_a mis-clustered as class_b in raw pixels
    whose IDEC assignment recovers class_a, with exact L2 and Student-t numbers."""
    mask_a = y_test == class_a
    mask_b = y_test == class_b
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(mask_b)

    centroid_a = raw_flat[mask_a].mean(axis=0)
    centroid_b = raw_flat[mask_b].mean(axis=0)

    # Prefer a digit 4 misclassified by raw k-Means++ as 9 AND rescued by IDEC,
    # prioritizing specimens with true nearest-neighbor L2 collision.
    both_ok = idx_a[(raw_aligned[idx_a] == class_b) & (idec_aligned[idx_a] == class_a)]
    nn_candidates: list[int] = []
    if both_ok.size > 0:
        for cand in both_ok[:250]:
            c = int(cand)
            vec = raw_flat[c]
            d_other = float(np.min(np.linalg.norm(raw_flat[idx_b] - vec, axis=1)))
            same_d = np.linalg.norm(raw_flat[idx_a] - vec, axis=1)
            same_d[idx_a == c] = np.inf
            d_same = float(np.min(same_d))
            if d_other < d_same:
                nn_candidates.append(c)

    if nn_candidates:
        candidates = np.array(nn_candidates, dtype=np.int64)
    elif both_ok.size > 0:
        candidates = both_ok
    else:
        d_a = np.linalg.norm(raw_flat[idx_a] - centroid_a, axis=1)
        d_b = np.linalg.norm(raw_flat[idx_a] - centroid_b, axis=1)
        candidates = idx_a[d_b < d_a]
    if candidates.size == 0:
        candidates = np.flatnonzero((raw_aligned != y_test) & (idec_aligned == y_test))
    if candidates.size == 0:
        candidates = np.array([int(idx_a[0])])

    # Pick the clearest contrast (highest IDEC sharpening gain on true class).
    best_idx = int(candidates[0])
    best_margin = -np.inf
    for cand in candidates:
        c = int(cand)
        p_vec = idec_p[c]
        q_vec = idec_q[c]
        margin = float(p_vec.max() - q_vec.max())
        if margin > best_margin:
            best_margin = margin
            best_idx = c

    sample_vec = raw_flat[best_idx]
    true_label = int(y_test[best_idx])
    other_label = class_b if true_label == class_a else int(raw_aligned[best_idx])
    mask_true = y_test == true_label
    mask_other = y_test == other_label

    dist_true_centroid = float(np.linalg.norm(sample_vec - raw_flat[mask_true].mean(axis=0)))
    dist_other_centroid = float(np.linalg.norm(sample_vec - raw_flat[mask_other].mean(axis=0)))

    other_indices = np.flatnonzero(mask_other)
    dists_other = np.linalg.norm(raw_flat[other_indices] - sample_vec, axis=1)
    nn_other_pos = int(np.argmin(dists_other))
    nn_other_idx = int(other_indices[nn_other_pos])
    nn_other_dist = float(dists_other[nn_other_pos])

    same_indices = np.flatnonzero(mask_true)
    dists_same = np.linalg.norm(raw_flat[same_indices] - sample_vec, axis=1)
    dists_same[same_indices == best_idx] = np.inf
    nn_same_pos = int(np.argmin(dists_same))
    nn_same_idx = int(same_indices[nn_same_pos])
    nn_same_dist = float(dists_same[nn_same_pos])

    collision_mode = (
        "nearest_neighbor" if nn_other_dist < nn_same_dist else "centroid"
    )

    # Sort q and p in canonical class-aligned cluster order for readable bar charts.
    n_k = int(idec_q.shape[1])
    q_by_digit = [0.0] * n_k
    p_by_digit = [0.0] * n_k
    mapped_labels = [str(idec_cluster_map.get(c, c)) for c in range(n_k)]
    for c_idx in range(n_k):
        digit = idec_cluster_map.get(c_idx, -1)
        if 0 <= digit < n_k:
            q_by_digit[digit] = round(float(idec_q[best_idx, c_idx]), 4)
            p_by_digit[digit] = round(float(idec_p[best_idx, c_idx]), 4)

    return {
        "test_index": best_idx,
        "collision_mode": collision_mode,
        "true_label": true_label,
        "raw_pred_label": int(raw_aligned[best_idx]),
        "idec_pred_label": int(idec_aligned[best_idx]),
        "dist_to_true_centroid_l2": round(dist_true_centroid, 3),
        "dist_to_other_centroid_l2": round(dist_other_centroid, 3),
        "nearest_other_index": nn_other_idx,
        "nearest_other_label": other_label,
        "nearest_other_l2": round(nn_other_dist, 3),
        "nearest_same_index": nn_same_idx,
        "nearest_same_l2": round(nn_same_dist, 3),
        "idec_q_by_digit": q_by_digit,
        "idec_p_by_digit": p_by_digit,
        "idec_q_raw": [round(float(v), 4) for v in idec_q[best_idx]],
        "idec_p_raw": [round(float(v), 4) for v in idec_p[best_idx]],
        "cluster_to_digit": mapped_labels,
        "image_28x28": [[round(float(v), 3) for v in row] for row in x_test[best_idx, ..., 0]],
        "nearest_other_28x28": [
            [round(float(v), 3) for v in row] for row in x_test[nn_other_idx, ..., 0]
        ],
    }


def _round_metrics(m: dict[str, float]) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in m.items()}


def run_benchmark(
    dataset: str = "mnist",
    train_limit: int | None = 20000,
    test_limit: int | None = 10000,
    latent_dim: int = 10,
    ae_epochs: int = 20,
    dec_epochs: int = 15,
    dec_lr: float = 1e-3,
    rec_weight: float = 15.0,
    contrastive_epochs: int = 20,
    temperature: float = 0.15,
    cnn_epochs: int = 6,
    batch_size: int = 256,
    seed: int = 42,
    output_json: str | Path | None = None,
) -> dict:
    """Run all 7 methods on the same dataset split and return structured results."""
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    bundle: DatasetBundle = load_image_dataset(
        name=dataset,
        train_limit=train_limit,
        test_limit=test_limit,
        seed=seed,
    )
    n_clusters = len(bundle.class_names)
    x_train, y_train = bundle.x_train, bundle.y_train
    x_test, y_test = bundle.x_test, bundle.y_test

    print(
        f"Dataset: {bundle.name} | train={x_train.shape[0]} | test={x_test.shape[0]} "
        f"| latent_dim={latent_dim} | seed={seed}"
    )

    results: list[dict] = []

    # 1. Raw Pixels (784-D) + k-Means++
    raw_train = x_train.reshape(x_train.shape[0], -1)
    raw_test = x_test.reshape(x_test.shape[0], -1)
    t0 = time.perf_counter()
    raw_pred, raw_centroids, _ = kmeans_plusplus(
        raw_test, n_clusters=n_clusters, max_iter=60, n_init=8, seed=seed
    )
    raw_ms = (time.perf_counter() - t0) * 1000.0
    raw_metrics = evaluate_clustering(y_test, raw_pred, embeddings=raw_test, seed=seed)
    raw_aligned, _ = align_cluster_labels(y_test, raw_pred)
    results.append(
        {
            "key": "raw_pixels",
            "name": "Raw Pixels (784-D) + k-Means++",
            "supervision": "Unsupervised",
            "params": 0,
            "infer_ms": round(raw_ms, 1),
            **_round_metrics(raw_metrics),
        }
    )
    print(f"[1/7] Raw Pixels: ACC={raw_metrics['acc']:.4f} NMI={raw_metrics['nmi']:.4f} ARI={raw_metrics['ari']:.4f}")

    # 2. PCA (latent_dim) + k-Means++ (fit strictly on train split)
    pca_mean, pca_comps = _fit_pca(raw_train, n_components=latent_dim)
    t0 = time.perf_counter()
    z_pca_test = _transform_pca(raw_test, pca_mean, pca_comps)
    pca_pred, _, _ = kmeans_plusplus(
        z_pca_test, n_clusters=n_clusters, max_iter=60, n_init=8, seed=seed
    )
    pca_ms = (time.perf_counter() - t0) * 1000.0
    pca_metrics = evaluate_clustering(y_test, pca_pred, embeddings=z_pca_test, seed=seed)
    results.append(
        {
            "key": "pca",
            "name": f"PCA ({latent_dim}-D) + k-Means++",
            "supervision": "Unsupervised",
            "params": int(pca_comps.size),
            "infer_ms": round(pca_ms, 1),
            **_round_metrics(pca_metrics),
        }
    )
    print(f"[2/7] PCA-{latent_dim}: ACC={pca_metrics['acc']:.4f} NMI={pca_metrics['nmi']:.4f} ARI={pca_metrics['ari']:.4f}")

    # 3. Conv-Autoencoder (latent_dim) + k-Means++
    ae = ConvAutoencoder(latent_dim=latent_dim)
    ae_hist = ae.fit(x_train, epochs=ae_epochs, batch_size=batch_size, lr=1e-3, verbose=0)
    ae_weights = ae.model.get_weights()
    t0 = time.perf_counter()
    z_ae_test = ae.encode(x_test, batch_size=batch_size)
    ae_pred, _, _ = kmeans_plusplus(
        z_ae_test, n_clusters=n_clusters, max_iter=60, n_init=10, seed=seed
    )
    ae_ms = (time.perf_counter() - t0) * 1000.0
    ae_metrics = evaluate_clustering(y_test, ae_pred, embeddings=z_ae_test, seed=seed)
    results.append(
        {
            "key": "conv_ae",
            "name": f"Conv-Autoencoder ({latent_dim}-D) + k-Means++",
            "supervision": "Unsupervised",
            "params": ae.count_params(),
            "encoder_params": ae.count_encoder_params(),
            "infer_ms": round(ae_ms, 1),
            "final_mse": round(float(ae_hist.history["loss"][-1]), 5),
            **_round_metrics(ae_metrics),
        }
    )
    print(
        f"[3/7] Conv-AE: ACC={ae_metrics['acc']:.4f} NMI={ae_metrics['nmi']:.4f} "
        f"ARI={ae_metrics['ari']:.4f} MSE={ae_hist.history['loss'][-1]:.5f}"
    )

    # 4. Pure DEC (KL only, rec_weight = 0.0) starting from exact same AE weights
    ae_dec = ConvAutoencoder(latent_dim=latent_dim)
    ae_dec.model.set_weights(ae_weights)
    dec = DECModel(ae_dec, n_clusters=n_clusters, alpha=1.0, rec_weight=0.0)
    dec.initialize_clusters(x_train, n_init=10, seed=seed)
    dec_hist = dec.fit(
        x_train,
        epochs=dec_epochs,
        batch_size=batch_size,
        lr=dec_lr,
        update_interval=1,
        tol=5e-4,
        x_eval=x_test,
        y_eval=y_test,
        seed=seed,
    )
    t0 = time.perf_counter()
    z_dec_test = dec.encode(x_test, batch_size=batch_size)
    dec_q_test = dec.predict_soft(x_test, batch_size=batch_size)
    dec_pred = np.argmax(dec_q_test, axis=1)
    dec_ms = (time.perf_counter() - t0) * 1000.0
    dec_metrics = evaluate_clustering(y_test, dec_pred, embeddings=z_dec_test, seed=seed)
    results.append(
        {
            "key": "dec",
            "name": "DEC (KL only, γ = 0)",
            "supervision": "Unsupervised",
            "params": dec.count_params(),
            "infer_ms": round(dec_ms, 1),
            "epochs_run": len(dec_hist["loss"]),
            **_round_metrics(dec_metrics),
        }
    )
    print(f"[4/7] Pure DEC (γ=0): ACC={dec_metrics['acc']:.4f} NMI={dec_metrics['nmi']:.4f} ARI={dec_metrics['ari']:.4f}")

    # 5. IDEC (KL + rec_weight * MSE) starting from exact same AE weights
    ae_idec = ConvAutoencoder(latent_dim=latent_dim)
    ae_idec.model.set_weights(ae_weights)
    idec = DECModel(ae_idec, n_clusters=n_clusters, alpha=1.0, rec_weight=rec_weight)
    idec.initialize_clusters(x_train, n_init=10, seed=seed)
    idec_hist = idec.fit(
        x_train,
        epochs=dec_epochs,
        batch_size=batch_size,
        lr=dec_lr,
        update_interval=1,
        tol=5e-4,
        x_eval=x_test,
        y_eval=y_test,
        seed=seed,
    )
    t0 = time.perf_counter()
    z_idec_test = idec.encode(x_test, batch_size=batch_size)
    idec_q_test = idec.predict_soft(x_test, batch_size=batch_size)
    idec_p_test = target_distribution(idec_q_test)
    idec_pred = np.argmax(idec_q_test, axis=1)
    idec_ms = (time.perf_counter() - t0) * 1000.0
    idec_metrics = evaluate_clustering(y_test, idec_pred, embeddings=z_idec_test, seed=seed)
    idec_aligned, idec_cluster_map = align_cluster_labels(y_test, idec_pred)
    results.append(
        {
            "key": "idec",
            "name": f"IDEC (KL + {rec_weight:g} × MSE)",
            "supervision": "Unsupervised",
            "params": idec.count_params(),
            "infer_ms": round(idec_ms, 1),
            "epochs_run": len(idec_hist["loss"]),
            **_round_metrics(idec_metrics),
        }
    )
    print(f"[5/7] IDEC (γ={rec_weight:g}): ACC={idec_metrics['acc']:.4f} NMI={idec_metrics['nmi']:.4f} ARI={idec_metrics['ari']:.4f}")

    # 6. SimCLR-Lite (NT-Xent self-supervised contrastive) + k-Means++
    simclr = SimCLRLite(latent_dim=latent_dim, proj_dim=32, temperature=temperature)
    cl_hist = simclr.fit(x_train, epochs=contrastive_epochs, batch_size=batch_size, lr=2e-3, seed=seed)
    t0 = time.perf_counter()
    z_cl_test = simclr.encode(x_test, batch_size=batch_size, l2_normalize=True)
    cl_pred, _, _ = kmeans_plusplus(
        z_cl_test, n_clusters=n_clusters, max_iter=60, n_init=10, seed=seed
    )
    cl_ms = (time.perf_counter() - t0) * 1000.0
    cl_metrics = evaluate_clustering(y_test, cl_pred, embeddings=z_cl_test, seed=seed)
    results.append(
        {
            "key": "simclr_lite",
            "name": "SimCLR-Lite (NT-Xent) + k-Means++",
            "supervision": "Self-supervised",
            "params": simclr.count_params(),
            "encoder_params": simclr.count_encoder_params(),
            "infer_ms": round(cl_ms, 1),
            "final_nt_xent": round(float(cl_hist["loss"][-1]), 4),
            **_round_metrics(cl_metrics),
        }
    )
    print(
        f"[6/7] SimCLR-Lite: ACC={cl_metrics['acc']:.4f} NMI={cl_metrics['nmi']:.4f} "
        f"ARI={cl_metrics['ari']:.4f} NT-Xent={cl_hist['loss'][-1]:.4f}"
    )

    # 7. Supervised Projector CNN (Oracle ceiling)
    cnn = SupervisedProjectorCNN(latent_dim=latent_dim, num_classes=n_clusters)
    cnn.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        epochs=cnn_epochs,
        batch_size=128,
        lr=1e-3,
        verbose=0,
    )
    t0 = time.perf_counter()
    z_sup_test = cnn.encode(x_test, batch_size=batch_size)
    sup_cls = cnn.predict_classes(x_test, batch_size=batch_size)
    sup_ms = (time.perf_counter() - t0) * 1000.0
    sup_metrics = evaluate_clustering(y_test, sup_cls, embeddings=z_sup_test, seed=seed)
    results.append(
        {
            "key": "supervised_cnn",
            "name": "Supervised Projector CNN (Oracle)",
            "supervision": "Supervised",
            "params": cnn.count_params(),
            "infer_ms": round(sup_ms, 1),
            **_round_metrics(sup_metrics),
        }
    )
    print(
        f"[7/7] Supervised CNN: ACC={sup_metrics['acc']:.4f} NMI={sup_metrics['nmi']:.4f} "
        f"ARI={sup_metrics['ari']:.4f}"
    )

    # Pick best unsupervised model for latent progression figure.
    unsup = [r for r in results if r["supervision"] in {"Unsupervised", "Self-supervised"}]
    best_unsup = max(unsup, key=lambda r: r["acc"])
    best_key = best_unsup["key"]
    emb_map = {
        "raw_pixels": raw_test,
        "pca": z_pca_test,
        "conv_ae": z_ae_test,
        "dec": z_dec_test,
        "idec": z_idec_test,
        "simclr_lite": z_cl_test,
    }
    pred_map = {
        "raw_pixels": raw_pred,
        "pca": pca_pred,
        "conv_ae": ae_pred,
        "dec": dec_pred,
        "idec": idec_pred,
        "simclr_lite": cl_pred,
    }

    sub_idx = _stratified_indices(y_test, count=min(400, y_test.shape[0]), seed=seed)

    def _proj_list(arr: np.ndarray) -> tuple[list[list[float]], list[float]]:
        coords, var = pca_2d(arr[sub_idx])
        return (
            [[round(float(v), 4) for v in row] for row in coords],
            [round(float(v), 4) for v in var],
        )

    raw_2d, raw_var = _proj_list(raw_test)
    ae_2d, ae_var = _proj_list(z_ae_test)
    best_2d, best_var = _proj_list(emb_map[best_key])
    idec_2d, idec_var = _proj_list(z_idec_test)
    sup_2d, sup_var = _proj_list(z_sup_test)

    failure_specimen = _find_failure_specimen(
        x_test=x_test,
        y_test=y_test,
        raw_flat=raw_test,
        raw_centroids=raw_centroids,
        raw_aligned=raw_aligned,
        idec_q=idec_q_test,
        idec_p=idec_p_test,
        idec_aligned=idec_aligned,
        idec_cluster_map=idec_cluster_map,
    )

    payload = {
        "config": {
            "dataset": bundle.name,
            "train_samples": int(x_train.shape[0]),
            "test_samples": int(x_test.shape[0]),
            "latent_dim": int(latent_dim),
            "ae_epochs": int(ae_epochs),
            "dec_epochs": int(dec_epochs),
            "dec_lr": float(dec_lr),
            "rec_weight": float(rec_weight),
            "contrastive_epochs": int(contrastive_epochs),
            "temperature": float(temperature),
            "cnn_epochs": int(cnn_epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "best_unsupervised_key": best_key,
            "best_unsupervised_name": best_unsup["name"],
        },
        "class_names": bundle.class_names,
        "results": results,
        "histories": {
            "conv_ae_mse": [round(float(v), 5) for v in ae_hist.history["loss"]],
            "dec_kl": [round(float(v), 5) for v in dec_hist["kl_loss"]],
            "dec_eval_acc": [round(float(v), 4) for v in dec_hist.get("eval_acc", [])],
            "idec_kl": [round(float(v), 5) for v in idec_hist["kl_loss"]],
            "idec_rec": [round(float(v), 5) for v in idec_hist["rec_loss"]],
            "idec_eval_acc": [round(float(v), 4) for v in idec_hist.get("eval_acc", [])],
            "simclr_nt_xent": [round(float(v), 4) for v in cl_hist["loss"]],
        },
        "latent_projection": {
            "labels": [int(v) for v in y_test[sub_idx]],
            "best_unsupervised_pred": [int(v) for v in pred_map[best_key][sub_idx]],
            "raw_pixels": {"coords": raw_2d, "explained_var": raw_var},
            "conv_ae": {"coords": ae_2d, "explained_var": ae_var},
            "idec": {"coords": idec_2d, "explained_var": idec_var},
            "best_unsupervised": {"key": best_key, "coords": best_2d, "explained_var": best_var},
            "supervised_cnn": {"coords": sup_2d, "explained_var": sup_var},
        },
        "failure_specimen": failure_specimen,
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark results to {out_path}")

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark 7 image clustering algorithms on shared TF2/Keras 3 splits."
    )
    parser.add_argument(
        "--dataset",
        choices=["mnist", "fashion-mnist", "synthetic"],
        default="mnist",
    )
    parser.add_argument("--train-limit", type=int, default=20000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--dec-epochs", type=int, default=15)
    parser.add_argument("--dec-lr", type=float, default=1e-3)
    parser.add_argument("--rec-weight", type=float, default=15.0)
    parser.add_argument("--contrastive-epochs", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--cnn-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        dataset=args.dataset,
        train_limit=args.train_limit if args.train_limit > 0 else None,
        test_limit=args.test_limit if args.test_limit > 0 else None,
        latent_dim=args.latent_dim,
        ae_epochs=args.ae_epochs,
        dec_epochs=args.dec_epochs,
        dec_lr=args.dec_lr,
        rec_weight=args.rec_weight,
        contrastive_epochs=args.contrastive_epochs,
        temperature=args.temperature,
        cnn_epochs=args.cnn_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
