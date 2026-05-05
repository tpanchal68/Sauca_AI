# src/app_datascience/library/supervised/classification/neighbors_classifiers.py

from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Neighbors Classifiers",
    "family": "Distance-Based",
    "description": "Proximity-based models like K-Nearest Neighbors that classify points based on their local neighborhood.",
}


class NeighborsClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for distance-based neighborhood classifiers.

    This class provides a unified interface for K-Nearest Neighbors (KNN)
    and Radius-based classifiers. These models are particularly useful
    for finding clusters of similar hardware logs or test results based
    on mathematical proximity in the feature space.
    """

    def __init__(self):
        """
        Initializes the Neighbors Classifier wrapper.

        Sets the default engine identifier to 'neighbors_family' for tracking
        within the ModelRegistry and performance dashboard.
        """
        super().__init__()
        self.engine = "neighbors_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated proximity-based models.

        The registry includes standard KNN and a robust Radius Neighbors
        implementation. Note that distance-based models generally do not use
        random states, but the parameter is accepted for interface
        consistency.

        Args:
            rs (int or dict): Metadata for reproducibility. If a dictionary
                is provided, it extracts 'random_seed'. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn estimators.
        """
        # Handle cases where rs might be passed as a dictionary from the HyperTuner
        seed = rs.get("random_seed", 42) if isinstance(rs, dict) else rs

        return {
            "knn": KNeighborsClassifier(n_neighbors=5),
            # Mechanical Safeguard: Added outlier_label to prevent ensemble fit failure.
            # This ensures that if a test sample falls into a sparse region
            # with no neighbors within the radius, the model defaults to the
            # most frequent class rather than crashing.
            "radius_neighbors": RadiusNeighborsClassifier(radius=1.0, outlier_label="most_frequent"),
        }
