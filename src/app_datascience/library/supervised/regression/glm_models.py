# src/app_datascience/library/supervised/regression/glm_regression.py

from sklearn.linear_model import (
    PoissonRegressor,
    TweedieRegressor,
    GammaRegressor,
    QuantileRegressor,
    OrthogonalMatchingPursuit,
)
from src.app_datascience.library.wrappers.base_reg_wrapper import BaseRegressionWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "GLM Regressors",
    "family": "Linear & Generalized",
    "description": "A suite of linear models ranging from standard OLS to Poisson and Gamma regressors for non-normal data distributions.",
}


class GLMRegressionWrapper(BaseRegressionWrapper):
    """
    Standardized wrapper for Generalized Linear Models (GLMs).

    This class provides a unified interface for regression techniques that
    handle various noise distributions and link functions. These are
    particularly useful for modeling manufacturing yields and failure rates
    that deviate from standard Gaussian assumptions.
    """

    def __init__(self):
        """
        Initializes the GLM Regressor wrapper.

        Sets the engine identifier to 'glm_family' for tracking within
        the ModelRegistry and platform diagnostics.
        """
        super().__init__()
        self.engine = "glm_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated GLM estimators.

        The registry includes:
        - poisson: Best for modeling count-based data (e.g., number of defects).
        - gamma: Ideal for strictly positive continuous data with skewed distributions.
        - tweedie: A flexible model for various exponential distributions.
        - quantile: Used for median regression (quantile=0.5) to maintain robustness against outliers.
        - ortho_pursuit: A sparse regression approach for high-dimensional signal recovery.

        Args:
            rs (int): Random state for reproducibility (Note: Many GLM
                solvers in scikit-learn are deterministic and may not
                utilize this parameter). Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn estimators.
        """
        return {
            "poisson": PoissonRegressor(),
            "gamma": GammaRegressor(),
            "tweedie": TweedieRegressor(power=1.5),
            "quantile": QuantileRegressor(quantile=0.5),  # Robust median regression
            "ortho_pursuit": OrthogonalMatchingPursuit(),
        }
