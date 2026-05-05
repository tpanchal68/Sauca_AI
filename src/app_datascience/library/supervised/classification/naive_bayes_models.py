# src/app_datascience/library/supervised/classification/naive_bayes_classifiers.py
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Naive Bayes Classifiers",
    "family": "Probabilistic",
    "description": "Fast, baseline probabilistic classifiers based on Bayes' Theorem, ideal for high-dimensional data.",
}


class NaiveBayesClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for probabilistic Naive Bayes classifiers.

    This class provides a unified interface for Gaussian, Multinomial, and
    Bernoulli variants of Bayes' Theorem-based classifiers. These models
    are highly efficient and excel as baselines for high-dimensional
    diagnostic data.
    """

    def __init__(self):
        """
        Initializes the Naive Bayes classifier wrapper.

        Sets the default engine identifier to 'naive_bayes_family' for
        registry tracking and analytics reporting[cite: 10, 14].
        """
        super().__init__()
        self.engine = "naive_bayes_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of supported Naive Bayes estimators.

        The registry includes:
        - gaussian_nb: Best for continuous data following a normal distribution.
        - multinomial_nb: Ideal for discrete counts (e.g., word counts or frequency).
        - bernoulli_nb: Designed for binary/boolean features.

        Args:
            rs (int): Random state (Note: Naive Bayes is inherently
                deterministic, so this is included primarily for
                interface consistency). Defaults to 42.

        Returns:
            dict: Mapping of model IDs to instantiated Scikit-Learn estimators.
        """
        return {"gaussian_nb": GaussianNB(), "multinomial_nb": MultinomialNB(), "bernoulli_nb": BernoulliNB()}

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the Naive Bayes classification workflow with scaling overrides.

        This method intercepts the payload to force 'minmax' scaling. This is
        critical because MultinomialNB requires non-negative input values,
        making the standard pipeline's StandardScaler incompatible.

        Args:
            payload (dict): Configuration containing data paths, model IDs,
                and parameters.
            df (pd.DataFrame, optional): Pre-loaded dataframe. If None,
                loads data from the payload path.

        Returns:
            dict: Evaluation metrics and performance diagnostics.
        """
        # Mechanical necessity: MultinomialNB cannot handle negative values
        payload["scaler_type"] = "minmax"

        # Utilize the parent ensemble and training logic
        return super().run(payload, df)
