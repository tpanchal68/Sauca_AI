# src/app_datascience/library/unsupervised/clustering/clustering_algorithms.py

from sklearn.cluster import KMeans, Birch, AgglomerativeClustering, MeanShift
from src.app_datascience.library.wrappers.base_uns_wrapper import BaseUnsupervisedWrapper

# Metadata for the Śauca.AI Engine Registry
metadata = {
    "name": "Clustering Algorithms",
    "family": "Unsupervised",
    "description": "Partitioning data into groups based on similarity, including K-Means, Birch, and Agglomerative clustering.",
}


class ClusteringWrapper(BaseUnsupervisedWrapper):
    """
    Standardized Clustering engine for identifying data patterns.

    This wrapper inherits automated scaling, fitting, and Silhouette
    evaluation logic from the base unsupervised class. It is used
    to group similar hardware performance profiles without requiring
    pre-defined labels.
    """

    def __init__(self):
        """
        Initializes the clustering wrapper.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "clustering_family"

    def _get_registry(self, rs=42):
        """
        Registry of supported clustering algorithms.

        Includes:
        - KMeans: Efficiently partitions data into 'K' spherical clusters.
        - Birch: Memory-efficient clustering for very large datasets.
        - Agglomerative: Hierarchical clustering that builds nested groups.
        - Mean Shift: Density-based clustering that discovers the number of
          clusters automatically.

        Args:
            rs (int): Random seed for reproducibility (used by KMeans).

        Returns:
            dict: Mapping of algorithm names to their scikit-learn instances.
        """
        return {
            "kmeans": KMeans(n_clusters=3, random_state=rs, n_init="auto"),
            "birch": Birch(n_clusters=3),
            "agglomerative": AgglomerativeClustering(n_clusters=3),
            "mean_shift": MeanShift(),
        }
