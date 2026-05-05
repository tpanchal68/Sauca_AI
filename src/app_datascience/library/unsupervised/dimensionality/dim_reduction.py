# src/app_datascience/library/unsupervised/dimensionality/dimensionality_reduction.py

from sklearn.decomposition import PCA, TruncatedSVD, FactorAnalysis
from sklearn.manifold import TSNE
from src.app_datascience.library.wrappers.base_uns_wrapper import BaseUnsupervisedWrapper

# Metadata for engine identification and UI display
metadata = {
    "name": "Dimensionality Reduction",
    "family": "Projection",
    "description": "Techniques like PCA and t-SNE for feature compression and data visualization.",
}


class DimensionalityWrapper(BaseUnsupervisedWrapper):
    """
    Standardized engine for Dimensionality Reduction and Projection.

    This wrapper enables the transformation of high-dimensional hardware logs
    into lower-dimensional spaces (typically 2D) for visual anomaly
    investigation and feature compression.
    """

    def __init__(self):
        """
        Initializes the dimensionality reduction wrapper.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "dimensionality_family"

    def _get_registry(self, rs=42):
        """
        Registry of projection and decomposition algorithms.

        Includes:
        - PCA: Principal Component Analysis for linear variance maximization.
        - TSNE: t-Distributed Stochastic Neighbor Embedding for non-linear
          neighborhood preservation (ideal for cluster visualization).
        - SVD: Truncated Singular Value Decomposition, effective for sparse
          data matrices.
        - Factor Analysis: Identifies latent variables that explain the
          covariances between observed features.

        Args:
            rs (int): Random seed for reproducible projections.

        Returns:
            dict: Mapping of algorithm names to scikit-learn instances.
        """
        return {
            "pca": PCA(n_components=2, random_state=rs),
            "tsne": TSNE(n_components=2, random_state=rs),
            "svd": TruncatedSVD(n_components=2, random_state=rs),
            "factor_analysis": FactorAnalysis(n_components=2, random_state=rs),
        }

    def predict(self, X):
        """
        Performs data transformation to return reduced coordinates.

        This method overrides the standard predict behavior to ensure the
        UI receives the transformed projection (e.g., X and Y coordinates)
        rather than class labels.

        Args:
            X (pd.DataFrame or np.ndarray): High-dimensional input data.

        Returns:
            np.ndarray: Lower-dimensional representation of the input.

        Raises:
            ValueError: If the model has not been fitted prior to transformation.
        """
        if not self.model or not self.is_fitted:
            raise ValueError("Model not fitted.")

        X_input = self.scaler.transform(X) if self.scaler else X

        # t-SNE does not support a separate transform() method for new data
        # and typically requires fit_transform or specialized handling.
        if hasattr(self.model, "transform"):
            return self.model.transform(X_input)

        return self.model.fit_transform(X_input)
