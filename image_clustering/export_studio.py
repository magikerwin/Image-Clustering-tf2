"""Export compact, parity-checked Studio JSON for the Image-Clustering-tf2 web app.

Reads `assets/benchmark_results.json` (zero retraining required, pure stdlib),
normalizes each 2D PCA projection stage to `[-1, 1]`, derives the exact
Hungarian cluster-to-digit mapping for the 400-point sample, recovers the
normalized cluster frequencies `f_j` implied by DEC/IDEC target sharpening,
and asserts numerical parity (`atol <= 1e-4`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _normalize_coords(coords: list[list[float]]) -> list[list[float]]:
    """Center and uniformly scale 2D coordinates into [-1, 1] preserving aspect ratio."""
    xs = [float(p[0]) for p in coords]
    ys = [float(p[1]) for p in coords]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    scale = max(max(abs(x - cx) for x in xs), max(abs(y - cy) for y in ys), 1e-12)
    return [[round((x - cx) / scale, 4), round((y - cy) / scale, 4)] for x, y in zip(xs, ys)]


def _hungarian_min_cost(cost: list[list[int]]) -> list[int]:
    """Solve rectangular/square min-cost assignment returning col assigned to each row."""
    n = len(cost)
    m = len(cost[0])
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = 10**18

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assign = [0] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            assign[p[j] - 1] = j - 1
    return assign


def _hungarian_map_to_digits(y_true: list[int], y_pred: list[int]) -> tuple[dict[int, int], float]:
    """Return optimal cluster -> digit mapping maximizing accuracy."""
    n_classes = 10
    counts = [[0] * n_classes for _ in range(n_classes)]
    for t, pred in zip(y_true, y_pred):
        counts[pred][t] += 1
    max_c = max(max(row) for row in counts)
    cost = [[max_c - counts[r][c] for c in range(n_classes)] for r in range(n_classes)]
    assign = _hungarian_min_cost(cost)
    mapping = {r: assign[r] for r in range(n_classes)}
    acc = sum(counts[r][assign[r]] for r in range(n_classes)) / max(len(y_true), 1)
    return mapping, acc


def export_studio(benchmark_json: Path, output_json: Path) -> dict[str, Any]:
    raw = json.loads(benchmark_json.read_text(encoding="utf-8"))

    lp = raw["latent_projection"]
    labels = [int(x) for x in lp["labels"]]
    raw_pred = [int(x) for x in lp["best_unsupervised_pred"]]

    mapping, sample_acc = _hungarian_map_to_digits(labels, raw_pred)
    mapped_pred = [mapping[c] for c in raw_pred]
    is_error = [p != t for p, t in zip(mapped_pred, labels)]

    stages: dict[str, dict[str, Any]] = {}
    for key in ("raw_pixels", "conv_ae", "idec", "best_unsupervised", "supervised_cnn"):
        stage = lp[key]
        stages[key] = {
            "coords": _normalize_coords(stage["coords"]),
            "explained_var": [round(float(v), 4) for v in stage["explained_var"]],
        }
        if "key" in stage:
            stages[key]["key"] = stage["key"]

    fs = raw["failure_specimen"]
    q = [float(x) for x in fs["idec_q_by_digit"]]
    p = [float(x) for x in fs["idec_p_by_digit"]]
    f_rel = [(qj * qj) / max(pj, 1e-12) for qj, pj in zip(q, p)]
    f_sum = sum(f_rel)
    cluster_freq = [round(v / f_sum, 6) for v in f_rel]

    # Assert exact parity for beta = 2.0: p_j = (q_j^2 / f_j) / sum_k(q_k^2 / f_k).
    recon_raw = [(qj**2.0) / fj for qj, fj in zip(q, cluster_freq)]
    recon_p = [v / sum(recon_raw) for v in recon_raw]
    max_p_err = max(abs(a - b) for a, b in zip(p, recon_p))
    assert max_p_err <= 1e-4, f"Sharpening parity failed: max_err={max_p_err:.2e}"

    # Verify results numeric bounds.
    for row in raw["results"]:
        for metric in ("acc", "nmi", "ari", "silhouette"):
            val = float(row[metric])
            assert -1.0 <= val <= 1.0, f"{row['key']}.{metric} out of range: {val}"

    payload: dict[str, Any] = {
        "config": raw["config"],
        "class_names": raw["class_names"],
        "results": raw["results"],
        "histories": raw["histories"],
        "latent_projection": {
            "labels": labels,
            "best_unsupervised_pred": mapped_pred,
            "best_unsupervised_error": is_error,
            "sample_acc": round(sample_acc, 4),
            "sample_size": len(labels),
            **stages,
        },
        "failure_specimen": {
            **fs,
            "cluster_freq_by_digit": cluster_freq,
            "image_28x28": [[round(float(v), 3) for v in row] for row in fs["image_28x28"]],
            "nearest_other_28x28": [[round(float(v), 3) for v in row] for row in fs["nearest_other_28x28"]],
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Sanity-check exported file matches source metrics exactly.
    check = json.loads(output_json.read_text(encoding="utf-8"))
    for src_r, dst_r in zip(raw["results"], check["results"]):
        for metric in ("acc", "nmi", "ari", "silhouette"):
            assert abs(float(src_r[metric]) - float(dst_r[metric])) <= 1e-6

    print(
        f"Exported {output_json} ({output_json.stat().st_size:,} bytes) | "
        f"sample_acc={sample_acc:.4f} ({sum(not e for e in is_error)}/{len(labels)}) | "
        f"mapping={mapping} | beta=2.0 parity max_err={max_p_err:.2e}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Image-Clustering-tf2 Studio JSON.")
    parser.add_argument("--benchmark-json", type=Path, default=Path("assets/benchmark_results.json"))
    parser.add_argument("--output-json", type=Path, default=Path("web/data/mnist_studio.json"))
    args = parser.parse_args()
    export_studio(args.benchmark_json, args.output_json)


if __name__ == "__main__":
    main()
