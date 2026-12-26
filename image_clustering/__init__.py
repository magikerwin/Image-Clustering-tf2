"""Unsupervised deep image clustering and embedding projection in TF2 / Keras 3."""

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

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "adjusted_rand_index",
    "align_cluster_labels",
    "clustering_accuracy",
    "evaluate_clustering",
    "hungarian_match",
    "kmeans_plusplus",
    "normalized_mutual_info",
    "pca_2d",
    "silhouette_score",
]
