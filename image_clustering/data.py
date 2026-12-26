"""Dataset loaders (MNIST, Fashion-MNIST, synthetic) and TensorBoard Projector export."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

MNIST_CLASSES = [
    "Zero", "One", "Two", "Three", "Four",
    "Five", "Six", "Seven", "Eight", "Nine",
]

FASHION_CLASSES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

SYNTHETIC_CLASSES = [
    "Ring", "Disc", "H-Bar", "V-Bar", "Diag-Slash",
    "Diag-Back", "Plus", "X-Cross", "Box", "L-Corner",
]


@dataclass(frozen=True)
class DatasetBundle:
    """Normalized image dataset split with shapes (N, 28, 28, 1) float32 in [0, 1]."""

    name: str
    class_names: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def _stratified_limit(
    x: np.ndarray, y: np.ndarray, limit: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample balanced stratified examples deterministically."""
    if limit is None or limit >= x.shape[0]:
        return x, y

    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = max(1, limit // classes.size)
    selected: list[np.ndarray] = []

    for cls in classes:
        cls_idx = np.flatnonzero(y == cls)
        take = min(per_class, cls_idx.size)
        chosen = rng.choice(cls_idx, size=take, replace=False)
        selected.append(chosen)

    indices = np.concatenate(selected)
    if indices.size < limit:
        remaining = np.setdiff1d(np.arange(x.shape[0]), indices, assume_unique=True)
        extra = rng.choice(remaining, size=min(limit - indices.size, remaining.size), replace=False)
        indices = np.concatenate([indices, extra])

    rng.shuffle(indices)
    indices = indices[:limit]
    return x[indices], y[indices]


def _render_synthetic_glyph(
    cls_id: int,
    rng: np.random.Generator,
    size: int = 28,
) -> np.ndarray:
    """Render one 28x28 geometric stroke primitive with mild shift/thickness jitter."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = 13.5 + rng.uniform(-2.0, 2.0)
    cx = 13.5 + rng.uniform(-2.0, 2.0)
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    thick = rng.uniform(1.35, 2.05)

    if cls_id == 0:  # Ring
        img = np.exp(-0.5 * ((r - 7.5) / thick) ** 2)
    elif cls_id == 1:  # Solid disc
        img = (r <= rng.uniform(5.6, 6.8)).astype(np.float32)
    elif cls_id == 2:  # Horizontal bar
        img = ((np.abs(dy) <= thick * 1.15) & (np.abs(dx) <= 9.0)).astype(np.float32)
    elif cls_id == 3:  # Vertical bar
        img = ((np.abs(dx) <= thick * 1.15) & (np.abs(dy) <= 9.0)).astype(np.float32)
    elif cls_id == 4:  # Diagonal slash (/)
        img = ((np.abs(dx + dy) <= thick * 1.35) & (np.abs(dx) <= 8.5) & (np.abs(dy) <= 8.5)).astype(np.float32)
    elif cls_id == 5:  # Diagonal backslash (\)
        img = ((np.abs(dx - dy) <= thick * 1.35) & (np.abs(dx) <= 8.5) & (np.abs(dy) <= 8.5)).astype(np.float32)
    elif cls_id == 6:  # Plus cross (+)
        h = (np.abs(dy) <= thick) & (np.abs(dx) <= 8.5)
        v = (np.abs(dx) <= thick) & (np.abs(dy) <= 8.5)
        img = (h | v).astype(np.float32)
    elif cls_id == 7:  # X-cross
        d1 = (np.abs(dx - dy) <= thick * 1.2) & (np.abs(dx) <= 8.0) & (np.abs(dy) <= 8.0)
        d2 = (np.abs(dx + dy) <= thick * 1.2) & (np.abs(dx) <= 8.0) & (np.abs(dy) <= 8.0)
        img = (d1 | d2).astype(np.float32)
    elif cls_id == 8:  # Hollow square box
        outer = (np.abs(dx) <= 8.0) & (np.abs(dy) <= 8.0)
        inner = (np.abs(dx) <= 5.0) & (np.abs(dy) <= 5.0)
        img = (outer & ~inner).astype(np.float32)
    else:  # L-corner
        vert = (np.abs(dx + 4.5) <= thick * 1.1) & (dy >= -8.0) & (dy <= 6.5)
        horiz = (np.abs(dy - 5.5) <= thick * 1.1) & (dx >= -5.5) & (dx <= 7.5)
        img = (vert | horiz).astype(np.float32)

    gain = rng.uniform(0.82, 1.0)
    noise = rng.normal(0.0, 0.04, size=(size, size)).astype(np.float32)
    return np.clip(img * gain + noise, 0.0, 1.0)


def _generate_synthetic_split(
    n_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a balanced 10-class synthetic 28x28x1 glyph dataset."""
    rng = np.random.default_rng(seed)
    n_classes = len(SYNTHETIC_CLASSES)
    y = np.arange(n_samples, dtype=np.int32) % n_classes
    rng.shuffle(y)
    x = np.stack([_render_synthetic_glyph(int(c), rng) for c in y], axis=0)
    return x[..., np.newaxis].astype(np.float32), y


def load_image_dataset(
    name: str = "mnist",
    train_limit: int | None = None,
    test_limit: int | None = None,
    seed: int = 42,
) -> DatasetBundle:
    """Load MNIST, Fashion-MNIST, or offline synthetic 28x28x1 glyphs."""
    key = name.strip().lower()
    if key == "mnist":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        class_names = list(MNIST_CLASSES)
        x_train = (x_train.astype(np.float32) / 255.0)[..., np.newaxis]
        x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)
    elif key in {"fashion-mnist", "fashion_mnist"}:
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
        class_names = list(FASHION_CLASSES)
        x_train = (x_train.astype(np.float32) / 255.0)[..., np.newaxis]
        x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]
        y_train = y_train.astype(np.int32)
        y_test = y_test.astype(np.int32)
        key = "fashion-mnist"
    elif key == "synthetic":
        n_train = train_limit if train_limit is not None else 1200
        n_test = test_limit if test_limit is not None else 400
        x_train, y_train = _generate_synthetic_split(n_train, seed=seed)
        x_test, y_test = _generate_synthetic_split(n_test, seed=seed + 1000)
        return DatasetBundle(
            name="synthetic",
            class_names=list(SYNTHETIC_CLASSES),
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
        )
    else:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: mnist, fashion-mnist, synthetic."
        )

    x_train, y_train = _stratified_limit(x_train, y_train, train_limit, seed=seed)
    x_test, y_test = _stratified_limit(x_test, y_test, test_limit, seed=seed + 1)
    return DatasetBundle(
        name=key,
        class_names=class_names,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )


def export_tensorboard_projector(
    embeddings: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    log_dir: str | Path,
    predicted_clusters: np.ndarray | None = None,
) -> dict[str, str]:
    """Export embeddings, metadata.tsv, sprite.jpg, and projector_config.pbtxt.

    Writes the standard ProjectorConfig text proto directly so export works
    cleanly across TensorFlow / TensorBoard versions without plugin quirks.
    """
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = np.asarray(embeddings, dtype=np.float32)
    imgs = np.asarray(images, dtype=np.float32)
    lbls = np.asarray(labels, dtype=np.int64).ravel()
    count = emb.shape[0]
    if imgs.shape[0] != count or lbls.shape[0] != count:
        raise ValueError(
            f"Sample counts must match: emb={count}, imgs={imgs.shape[0]}, labels={lbls.shape[0]}"
        )

    if imgs.ndim == 4 and imgs.shape[-1] == 1:
        imgs_2d = imgs[..., 0]
    elif imgs.ndim == 3:
        imgs_2d = imgs
    else:
        raise ValueError(f"Expected images of shape (N, H, W[, 1]), got {imgs.shape}")

    h, w = int(imgs_2d.shape[1]), int(imgs_2d.shape[2])

    # 1. Write metadata.tsv (multi-column when predicted_clusters is provided).
    metadata_path = out_dir / "metadata.tsv"
    with metadata_path.open("w", encoding="utf-8") as f:
        if predicted_clusters is not None:
            preds = np.asarray(predicted_clusters, dtype=np.int64).ravel()
            if preds.shape[0] != count:
                raise ValueError(f"predicted_clusters length {preds.shape[0]} != {count}")
            f.write("true_label\tpred_cluster\n")
            for y, c in zip(lbls, preds):
                name = class_names[int(y)] if 0 <= int(y) < len(class_names) else str(int(y))
                f.write(f"{name}\tC{int(c)}\n")
        else:
            for y in lbls:
                name = class_names[int(y)] if 0 <= int(y) < len(class_names) else str(int(y))
                f.write(f"{name}\n")

    # 2. Build square sprite sheet via Pillow.
    grid = int(math.ceil(math.sqrt(count)))
    sprite = Image.new(mode="RGB", size=(w * grid, h * grid), color=(0, 0, 0))
    uint8_imgs = np.clip(imgs_2d * 255.0, 0.0, 255.0).astype(np.uint8)
    for idx in range(count):
        row, col = divmod(idx, grid)
        tile = Image.fromarray(uint8_imgs[idx], mode="L").convert("RGB")
        sprite.paste(tile, (col * w, row * h))

    sprite_path = out_dir / "sprite.jpg"
    sprite.save(sprite_path, format="JPEG", quality=92)

    # 3. Save TF2 variable checkpoint.
    emb_var = tf.Variable(emb, name="embedding")
    ckpt = tf.train.Checkpoint(embedding=emb_var)
    ckpt_prefix = out_dir / "embedding.ckpt"
    saved_ckpt = ckpt.save(str(ckpt_prefix))

    # 4. Write TensorBoard ProjectorConfig text proto.
    config_path = out_dir / "projector_config.pbtxt"
    config_text = (
        "embeddings {\n"
        '  tensor_name: "embedding/.ATTRIBUTES/VARIABLE_VALUE"\n'
        '  metadata_path: "metadata.tsv"\n'
        "  sprite {\n"
        '    image_path: "sprite.jpg"\n'
        f"    single_image_dim: {h}\n"
        f"    single_image_dim: {w}\n"
        "  }\n"
        "}\n"
    )
    config_path.write_text(config_text, encoding="utf-8")

    return {
        "metadata": str(metadata_path),
        "sprite": str(sprite_path),
        "checkpoint": str(saved_ckpt),
        "config": str(config_path),
    }
