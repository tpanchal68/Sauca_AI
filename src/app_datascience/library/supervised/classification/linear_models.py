# src/app_datascience/library/supervised/classification/linear_models.py

from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
    Perceptron,
    PassiveAggressiveClassifier,
)
from sklearn.svm import LinearSVC

from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Linear Classifiers",
    "family": "Linear & SGD",
    "description": "Foundational parametric models including Logistic Regression and Stochastic Gradient Descent.",
}


class LinearClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for linear and Stochastic Gradient Descent (SGD) classifiers.

    This class provides a unified interface for foundational parametric models.
    These models are optimized for high-dimensional data and provide high
    interpretability, making them ideal for initial hardware log diagnostics.
    """

    def __init__(self):
        """
        Initializes the Linear Classifier wrapper.

        Sets the default engine identifier to 'linear_family' for tracking
        within the ModelRegistry[cite: 10, 14].
        """
        super().__init__()
        self.engine = "linear_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated linear and SGD-based models.

        This registry supports a variety of linear solvers, from standard Logistic
        Regression to Passive Aggressive algorithms, all configured for
        reproducibility.

        Args:
            rs (int or dict): Random state for model reproducibility. If a dictionary
                is provided, it extracts the 'random_seed' key. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn estimators.
        """
        # Handle cases where rs might be passed as a dictionary from the HyperTuner
        seed = rs.get("random_seed", 42) if isinstance(rs, dict) else rs

        return {
            "logistic": LogisticRegression(random_state=seed, max_iter=1000),
            "ridge_clf": RidgeClassifier(random_state=seed),
            "sgd_clf": SGDClassifier(random_state=seed),
            "linear_svc": LinearSVC(random_state=seed),
            "perceptron": Perceptron(random_state=seed),
            "passive_aggressive": PassiveAggressiveClassifier(random_state=seed),
        }
