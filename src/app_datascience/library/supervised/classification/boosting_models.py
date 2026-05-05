# src/app_datascience/library/supervised/classification/boosting_classifiers.py

import os
import warnings
import logging

# 1. Force Python to ignore specific verbose warnings from boosting libraries
warnings.filterwarnings("ignore", message="No further splits with positive gain")

# 2. Silence the LightGBM logger at the library level to maintain UI cleanliness
logging.getLogger("lightgbm").setLevel(logging.ERROR)

import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, GradientBoostingClassifier

from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Boosting Classifiers",
    "family": "Gradient Boosting",
    "description": "High-performance boosting frameworks including XGBoost and LightGBM.",
}


class BoostingClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for high-performance Gradient Boosting frameworks[cite: 14].

    This class provides a unified interface for the 'Big Three' boosting
    libraries (XGBoost, LightGBM, CatBoost) alongside Scikit-Learn's
    native implementations[cite: 14]. It is optimized for speed and
    automated silence to support clean production logs[cite: 14].
    """

    def __init__(self):
        """
        Initializes the Boosting Classifier wrapper[cite: 14].

        Sets the engine identifier to 'boosting_family' for tracking within
        the ModelRegistry[cite: 10, 14].
        """
        super().__init__()
        self.engine = "boosting_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of pre-configured, silent boosting estimators[cite: 14].

        All models are configured with 'random_state' for reproducibility
        and strict verbosity controls to prevent console flooding[cite: 14].

        Args:
            rs (int): Random state for reproducibility across ensemble builds.
                Defaults to 42[cite: 14].

        Returns:
            dict: Mapping of framework IDs to instantiated estimators[cite: 14].
        """
        return {
            "xgboost": xgb.XGBClassifier(
                random_state=rs, eval_metric="logloss", verbosity=0  # Silent mode for XGBoost[cite: 14]
            ),
            "lightgbm": lgb.LGBMClassifier(
                random_state=rs,
                verbosity=-1,
                verbose=-1,
                importance_type="split",  # Consistent feature importance strategy[cite: 14]
            ),
            "catboost": CatBoostClassifier(
                random_state=rs,
                logging_level="Silent",  # Prevents CatBoost from creating local log files[cite: 14]
                allow_writing_files=False,
            ),
            "hist_gbm": HistGradientBoostingClassifier(
                random_state=rs, verbose=0  # Scikit-Learn standard silent mode[cite: 14]
            ),
            "gbm": GradientBoostingClassifier(random_state=rs, verbose=0),
        }
