# <img src="assets/logo.svg" width="28" height="28" align="absmiddle" alt="Image-Clustering-tf2" /> Deep Image Clustering in TensorFlow 2

[![CI](https://github.com/magikerwin/image-clustering-tf2/actions/workflows/ci.yml/badge.svg)](https://github.com/magikerwin/image-clustering-tf2/actions/workflows/ci.yml)
[**Lab →**](https://magikerwin.github.io/image-clustering-tf2/?v=2) · [**Report →**](https://magikerwin.github.io/image-clustering-tf2/?v=2#report)

> Unofficial TensorFlow 2.16+ / Keras 3 implementations of unsupervised deep image clustering—Conv-Autoencoder, DEC, IDEC, and SimCLR-Lite—evaluated alongside pure-NumPy Hungarian accuracy, NMI, ARI, Silhouette, and a fixed TensorBoard Projector baseline on shared MNIST splits.

## Why Raw Pixel Distance Fails on Images

On MNIST test image **#1078**, a handwritten **`4`** sits closer in raw 784-D Euclidean (L2) pixel space to a digit **`9`** (`#4918`, distance `5.235`) than to its own nearest **`4`** neighbor (`#3653`, distance `5.422`). Small stroke shifts and loop closures break pixel-wise distance, trapping raw `k-Means++` at **55.02% ACC** (`0.5017 NMI`). Replacing raw pixels with a learned 10-D convolutional manifold and Student-t KL sharpening raises unsupervised clustering to **67.69% ACC / 0.7294 NMI** without seeing a single label—recovering specimen `#1078` with soft assignment `q(4) = 0.5940` sharpened to target `p(4) = 0.9411`.

![MNIST test embeddings separate as representation replaces raw pixel distance](./assets/latent_progression.png)

## Table of Contents

- [Algorithms and Architecture](#algorithms-and-architecture)
- [MNIST Clustering Benchmark](#mnist-clustering-benchmark)
- [Failure Modes and Ablation Findings](#failure-modes-and-ablation-findings)
- [2021 Notebook Bug Fixes](#2021-notebook-bug-fixes)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Colab Notebooks](#colab-notebooks)
- [References](#references)
- [License](#license)

## Algorithms and Architecture

| Algorithm | Supervision | Objective / Mechanism | Module |
| :--- | :--- | :--- | :--- |
| Raw Pixels / PCA + `k-Means++` | Unsupervised | Euclidean `D²`-seeded Lloyd clustering | [`image_clustering/clustering.py`](./image_clustering/clustering.py) |
| Conv-Autoencoder | Unsupervised | Symmetric strided Conv2D with linear 10-D bottleneck + MSE | [`image_clustering/models/conv_autoencoder.py`](./image_clustering/models/conv_autoencoder.py) |
| DEC (`γ = 0`) | Unsupervised | Student-t soft assignment `q` + frequency-normalized KL sharpening | [`image_clustering/models/dec.py`](./image_clustering/models/dec.py) |
| IDEC (`γ = 15`) | Unsupervised | Joint `KL(P ‖ Q) + γ · MSE(x, x̂)` anchoring latent geometry | [`image_clustering/models/dec.py`](./image_clustering/models/dec.py) |
| SimCLR-Lite | Self-supervised | BatchNorm Conv encoder + zoom-crop/contrast/cutout `NT-Xent` | [`image_clustering/models/contrastive.py`](./image_clustering/models/contrastive.py) |
| Supervised Projector CNN | Supervised (Oracle) | Keras 3 Functional CNN exposing explicit `fc2` / `embedding` graph | [`image_clustering/models/projector_cnn.py`](./image_clustering/models/projector_cnn.py) |

![Shared 422K-param encoder across reconstruction, KL sharpening, and contrastive alignment](./assets/architecture_and_ablation.png)

```text
1. Student-t soft assignment (DEC / IDEC, α = 1)
   q_ij = (1 + ‖z_i − μ_j‖² / α)^(-(α + 1)/2) / ∑_k (1 + ‖z_i − μ_k‖² / α)^(-(α + 1)/2)

2. Frequency-normalized target sharpening (computed detached outside tape)
   p_ij = (q_ij² / ∑_i q_ij) / ∑_k (q_ik² / ∑_i q_ik)

3. Joint IDEC objective (DEC sets γ = 0)
   L    = ∑_i ∑_j p_ij · log(p_ij / q_ij)  +  γ · mean((x − x̂)²)

4. Symmetric NT-Xent contrastive loss (SimCLR-Lite, τ = 0.15)
   l(i, j) = −log( exp(cos(u_i, u_j) / τ) / ∑_{k ≠ i} exp(cos(u_i, u_k) / τ) )
```

## MNIST Clustering Benchmark

Measured on **MNIST** (`train = 20,000` stratified, `test = 10,000` full held-out split, `latent_dim = 10`, `batch_size = 256`, `seed = 42`). `ACC` uses exact pure-NumPy Kuhn-Munkres (Hungarian) optimal cluster-to-class alignment; `PCA` is fit strictly on the training split. Raw outputs are recorded in [`assets/benchmark_results.json`](./assets/benchmark_results.json).

| Method | Supervision | ACC (Hungarian) | NMI | ARI | Silhouette | Params | Infer ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Pixels (784-D) + `k-Means++` | Unsupervised | 0.5502 | 0.5017 | 0.3830 | 0.0594 | 0 | 28,710.9 |
| PCA (10-D) + `k-Means++` | Unsupervised | 0.5349 | 0.4814 | 0.3572 | 0.1704 | 7,840 | 1,489.0 |
| Conv-Autoencoder (10-D) + `k-Means++` | Unsupervised | 0.6251 | 0.6242 | 0.5128 | 0.1988 | 474,891 | 2,586.8 |
| **DEC (`KL` only, `γ = 0`)** | Unsupervised | **0.6769** | **0.7294** | **0.5873** | **0.7529** | 421,742 | 876.6 |
| **IDEC (`KL + 15 × MSE`)** | Unsupervised | 0.6758 | 0.7289 | 0.5864 | 0.6470 | 474,991 | **778.5** |
| SimCLR-Lite (`NT-Xent`) + `k-Means++` | Self-supervised | 0.5316 | 0.4819 | 0.3491 | 0.1773 | 425,290 | 3,056.5 |
| Supervised Projector CNN (Oracle) | Supervised | 0.9718 | 0.9244 | 0.9386 | 0.5480 | 207,032 | 862.5 |

## Failure Modes and Ablation Findings

- **Why `latent_dim = 10` beat `16` (+6.2 to +10.9 pts ACC):** At `latent_dim = 16`, `Conv-AE` reached only `0.5631` ACC (`0.5756` NMI) and `DEC` / `IDEC` stalled around `0.5682` / `0.5699` ACC. Extra bottleneck dimensions absorb stroke thickness and slant variations, splitting digits like `1` across clusters. Tightening the bottleneck to `10` lifted `Conv-AE` to `0.6251` ACC and `DEC` / `IDEC` to `0.6769` / `0.6758` ACC (`0.7294` / `0.7289` NMI).
- **Why `IDEC` balances `γ = 15` against KL scale:** Earlier with `γ = 1.0`, per-pixel mean MSE (`~0.013`) was dwarfed by per-sample KL (`~0.15`), so reconstruction error degraded nearly 3× (`0.01292 → 0.03444`) as KL deformed the encoder manifold. Scaling `γ = 15.0` kept reconstruction anchored (`0.01633 → 0.01908`) while matching `DEC` accuracy (`0.6758` vs. `0.6769`) and preserving readable reconstructions.
- **Why `SimCLR-Lite` trailed `DEC` on 10-class MNIST (`0.5316` vs. `0.6769`):** Adding `BatchNormalization`, random `crop_and_resize` zoom-crop, gamma contrast jitter, and `5×5` cutout blocked the total-ink-brightness shortcut and lifted `SimCLR-Lite` by **+15.6 percentage points** (from `0.3754` to `0.5316`). Even so, instance-level `NT-Xent` with `batch_size = 256` (`2B = 512` views) treats roughly 50 same-digit images per batch as negative pairs, pulling handwritten variants of the same class apart instead of merging them around cluster prototypes.
- **No horizontal/vertical flips for digits:** `augment_digit_views` intentionally omits flipping because reflecting `6`/`9` or `2`/`5` strokes manufactures false positive pairs across distinct classes.
- **Linear bottleneck beats ReLU before clustering:** `ConvAutoencoder` keeps `activation = None` on the latent layer so embeddings occupy all quadrants rather than clipping onto the positive orthant before `k-Means++` or Student-t distance computation.

## 2021 Notebook Bug Fixes

The original 2021 repository only trained a supervised classifier for TensorBoard Projector (zero clustering algorithms) and contained three silent issues:

1. **Broken Colab URLs:** Both notebooks pointed to `magikerwin1993/Image-Clustering-tf2`; updated to `magikerwin/image-clustering-tf2`.
2. **Keras 3 `Sequential.input` crash:** `mnist_projector_with_model_fit.ipynb` called `tf.keras.Model(inputs=[classifier.input], ...)` on a `Sequential` model, which raises `AttributeError` in Keras 3. Replaced minimally with an explicit Functional `Input` graph.
3. **Custom-loop evaluation bugs:** `mnist_projector_with_custom_loop.ipynb` ran `classifier(x, training=True)` inside `eval_step` (leaving Dropout active at test time), called a single shared `acc_fn` twice per eval batch, and never called `reset_state()` between splits or epochs. Split into `train_acc_fn` and `eval_acc_fn` with `training=False` and per-epoch resets.

## Project Structure

```text
Image-Clustering-tf2/
├── image_clustering/
│   ├── metrics.py             # Pure-NumPy Kuhn-Munkres Hungarian, ACC, NMI, ARI, Silhouette
│   ├── clustering.py          # Vectorized k-Means++ and canonical-sign 2D PCA
│   ├── data.py                # MNIST, Fashion-MNIST, offline synthetic glyphs, Projector export
│   ├── benchmark.py           # Unified 7-method CLI benchmark + specimen/projection JSON export
│   └── models/
│       ├── projector_cnn.py   # Keras 3 Functional supervised CNN oracle ceiling
│       ├── conv_autoencoder.py# Symmetric strided Conv2D / Conv2DTranspose (linear bottleneck)
│       ├── dec.py             # StudentTClusteringLayer, target_distribution, DEC / IDEC
│       └── contrastive.py     # Digit-safe zoom-crop augmentations, NT-Xent, SimCLR-Lite (+BN)
├── tests/                     # 11 unit, brute-force Hungarian, gradient & convergence tests
├── notebooks/                 # Executed Deep_Image_Clustering_tf2.ipynb walkthrough
├── assets/                    # logo.svg, benchmark_results.json, 2x analytical PNGs & HTML sources
├── mnist_projector_with_model_fit.ipynb    # Fixed Keras 3 Functional Projector notebook
└── mnist_projector_with_custom_loop.ipynb  # Fixed GradientTape eval/metrics Projector notebook
```

## Quick Start

### Install and Run Tests

```bash
pip install "tensorflow-cpu>=2.16" "numpy>=1.26" "matplotlib>=3.8" "pillow>=10.0" "pytest>=8.0" "nbformat>=5.9"
pip install --no-deps -e .
pytest -v
```

### Run the 7-Method MNIST Benchmark

```bash
python -m image_clustering.benchmark --dataset mnist --output-json assets/benchmark_results.json
```

For a fast offline smoke test without downloading MNIST:

```bash
python -m image_clustering.benchmark --dataset synthetic --train-limit 600 --test-limit 300 --ae-epochs 3 --dec-epochs 3 --contrastive-epochs 3 --cnn-epochs 3
```

Swap `--dataset fashion-mnist` to evaluate the exact same pipeline on Fashion-MNIST.

## Colab Notebooks

- [Deep Unsupervised Clustering Walkthrough (`notebooks/Deep_Image_Clustering_tf2.ipynb`)](https://colab.research.google.com/github/magikerwin/image-clustering-tf2/blob/main/notebooks/Deep_Image_Clustering_tf2.ipynb)
- [MNIST Projector with `model.fit` (`mnist_projector_with_model_fit.ipynb`)](https://colab.research.google.com/github/magikerwin/image-clustering-tf2/blob/main/mnist_projector_with_model_fit.ipynb)
- [MNIST Projector with Custom Loop (`mnist_projector_with_custom_loop.ipynb`)](https://colab.research.google.com/github/magikerwin/image-clustering-tf2/blob/main/mnist_projector_with_custom_loop.ipynb)

## References

- Xie, Girshick, Farhadi (2016), *Unsupervised Deep Embedding for Clustering Analysis (DEC)*, ICML 2016.
- Guo, Gao, Liu, Yin (2017), *Improved Deep Embedded Clustering with Local Structure Preservation (IDEC)*, IJCAI 2017.
- Chen, Kornblith, Norouzi, Hinton (2020), *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)*, ICML 2020.
- Arthur & Vassilvitskii (2007), *k-means++: The Advantages of Careful Seeding*, SODA 2007.
- Kuhn (1955) / Munkres (1957), *Algorithms for the Assignment and Transportation Problems*.

## License

Licensed under the [MIT License](./LICENSE).