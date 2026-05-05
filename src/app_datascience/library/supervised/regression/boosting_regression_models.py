# src/app_datascience/library/supervised/regression/boosting_regression_models.py

import warnings
import logging

# 1. Force Python to ignore specific verbose warnings from boosting libraries
warnings.filterwarnings("ignore", message="No further splits with positive gain")

# 2. Silence the LightGBM logger at the library level to maintain clean production logs
logging.getLogger("lightgbm").setLevel(logging.ERROR)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from src.app_datascience.library.wrappers.base_reg_wrapper import BaseRegressionWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Boosting Regressors",
    "family": "Gradient Boosting",
    "description": "Sequential ensemble techniques including XGBoost and LightGBM optimized for continuous variable prediction.",
}


class BoostingRegressorWrapper(BaseRegressionWrapper):
    """
    Standardized wrapper for high-performance Gradient Boosting regression models.

    This class provides a unified interface for powerful ensemble techniques
    including XGBoost, LightGBM, and CatBoost. It is optimized for
    predicting continuous manufacturing metrics and includes strict
    verbosity controls to ensure clean execution environments.
    """

    def __init__(self):
        """
        Initializes the Boosting Regressor wrapper.

        Sets the engine identifier to 'boosting_regression_family' for
        tracking within the ModelRegistry and performance analytics suite[cite: 10, 15].
        """
        super().__init__()
        self.engine = "boosting_regression_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of pre-configured, silent boosting regressors.

        All models are configured with 'random_state' for reproducibility
        and explicitly silenced to prevent console flooding during large-scale
        hyperparameter optimization or production runs.

        Args:
            rs (int): Random state for reproducibility across sequential
                ensemble builds. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to instantiated estimator objects
                from XGBoost, LightGBM, CatBoost, and Scikit-Learn.
        """
        return {
            "xgboost_reg": xgb.XGBRegressor(random_state=rs, verbosity=0),  # Silent mode for XGBoost
            "lightgbm_reg": lgb.LGBMRegressor(
                random_state=rs,
                verbosity=-1,
                verbose=-1,  # Explicitly silence "No further splits" warnings
            ),
            "catboost_reg": CatBoostRegressor(
                random_state=rs,
                verbose=0,  # Suppresses iteration-by-iteration logs
                allow_writing_files=False,  # Prevents 'catboost_info' directory creation
            ),
            "hist_gbm_reg": HistGradientBoostingRegressor(
                random_state=rs, verbose=0  # Standard Scikit-Learn silent mode
            ),
            "gbm_reg": GradientBoostingRegressor(random_state=rs, verbose=0),
        }
