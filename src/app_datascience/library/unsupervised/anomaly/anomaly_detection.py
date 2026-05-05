# src/app_datascience/library/unsupervised/anomaly/anomaly_detection.py

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from src.app_datascience.library.wrappers.base_uns_wrapper import BaseUnsupervisedWrapper

# Metadata for the Śauca.AI Engine Registry
metadata = {
    "name": "Classical Anomaly Detection",
    "family": "Outlier Detection",
    "description": "Proven statistical and tree-based outlier detection algorithms including Isolation Forest and Local Outlier Factor (LOF).",
}


class AnomalyDetectionWrapper(BaseUnsupervisedWrapper):
    """
    Standardized Anomaly Detection engine for hardware parametric data.

    This wrapper inherits automated scaling and fitting logic from the base
    unsupervised class. It is specifically designed to identify
    manufacturing defects and sensor anomalies that fall outside the
    distribution of 'normal' performing units.
    """

    def __init__(self):
        """
        Initializes the anomaly detection wrapper.
        """
        super().__init__()
        self.task = "anomaly_detection"
        self.engine = "anomaly_family"

    def _get_registry(self, rs=42):
        """
        Registry of supported anomaly detection algorithms.

        Includes:
        - Isolation Forest: Efficiently isolates anomalies by randomly
          partitioning features.
        - Local Outlier Factor (LOF): Identifies outliers relative to the
          local density of their neighbors.

        Args:
            rs (int): Random seed for reproducibility (used by IForest).

        Returns:
            dict: Mapping of algorithm names to their scikit-learn instances.
        """
        return {"isolation_forest": IsolationForest(random_state=rs), "lof": LocalOutlierFactor(novelty=True)}

    def _prepare_inference_extras(self, X_orig):
        """
        Maintains compatibility with the global Śauca.AI evaluation flow.

        Since classical models like IForest and LOF do not generate a
        latent space (unlike Autoencoders), this method returns an empty
        DataFrame to prevent index-mismatch errors during reporting.

        Args:
            X_orig (pd.DataFrame): The original input feature matrix.

        Returns:
            pd.DataFrame: An empty DataFrame indexed to match X_orig.
        """
        return pd.DataFrame(index=range(len(X_orig)))
