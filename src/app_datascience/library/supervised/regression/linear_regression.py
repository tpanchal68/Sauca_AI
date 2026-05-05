# src/app_datascience/library/supervised/regression/linear_regression.py

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    BayesianRidge,
    ARDRegression,
    SGDRegressor,
    PassiveAggressiveRegressor,
    HuberRegressor,
    TheilSenRegressor,
    RANSACRegressor,
)
from src.app_datascience.library.wrappers.base_reg_wrapper import BaseRegressionWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Linear Regressors",
    "family": "Linear Models",
    "description": "Standard OLS, Regularized (Lasso/Ridge), and Generalized Linear Models for various data distributions.",
}


class LinearRegressionWrapper(BaseRegressionWrapper):
    """
    Standardized wrapper for a broad suite of linear regression models.

    This class provides a unified interface for foundational linear models,
    including regularized techniques (Lasso/Ridge) and robust estimators
    designed to handle significant outliers in manufacturing datasets.
    """

    def __init__(self):
        """
        Initializes the Linear Regression wrapper.

        Sets the default engine identifier to 'linear_regression_family' for
        tracking within the platform's ModelRegistry.
        """
        super().__init__()
        self.engine = "linear_regression_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated linear estimators.

        The registry includes:
        - linear: Standard Ordinary Least Squares.
        - ridge/lasso/elastic_net: Regularized models for feature selection
          and preventing overfitting.
        - bayesian_ridge/ard_regression: Probabilistic approaches.
        - sgd_regressor: Efficient for very large hardware log datasets.
        - huber/theil_sen/ransac: Robust regressors that ignore outliers
          in parametric data.

        Args:
            rs (int): Random state for reproducibility in stochastic or
                shuffled estimators. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn
                estimator objects.
        """
        return {
            "linear": LinearRegression(),
            "ridge": Ridge(random_state=rs),
            "lasso": Lasso(random_state=rs),
            "elastic_net": ElasticNet(random_state=rs),
            "bayesian_ridge": BayesianRidge(),
            "ard_regression": ARDRegression(),
            "sgd_regressor": SGDRegressor(random_state=rs),
            "passive_aggressive": PassiveAggressiveRegressor(random_state=rs),
            "huber": HuberRegressor(),
            "theil_sen": TheilSenRegressor(random_state=rs),
            "ransac": RANSACRegressor(random_state=rs),
        }
