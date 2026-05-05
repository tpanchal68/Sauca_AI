# src/app_datascience/library/supervised/regression/tree_regressors.py

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, AdaBoostRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from src.app_datascience.library.wrappers.base_reg_wrapper import BaseRegressionWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Tree Regressors",
    "family": "Decision Trees",
    "description": "Non-linear regression models including Random Forest and Extra Trees that split data into hierarchical branches.",
}


class TreeRegressorWrapper(BaseRegressionWrapper):
    """
    Standardized wrapper for tree-based regression and ensemble models.

    This class provides a unified interface for individual decision trees and
    ensemble strategies like Bagging and Boosting. These models are highly
    effective for capturing non-linear interactions in semiconductor test
    parametric data.
    """

    def __init__(self):
        """
        Initializes the Tree Regressor wrapper.

        Sets the engine identifier to 'tree_regression_family' for tracking
        within the ModelRegistry and performance dashboards.
        """
        super().__init__()
        self.engine = "tree_regression_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated tree and ensemble regressors.

        The registry includes:
        - decision_tree_reg: A single baseline regressor.
        - random_forest_reg: An ensemble of trees for reduced variance.
        - extra_trees_reg: Extremely Randomized Trees for faster training.
        - adaboost_reg: Adaptive Boosting for reduced bias.
        - bagging_reg: Bootstrap aggregation using decision trees.

        Args:
            rs (int): Random state for reproducibility in bootstrapping and
                node splitting. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn
                estimator objects.
        """
        return {
            "decision_tree_reg": DecisionTreeRegressor(random_state=rs),
            "random_forest_reg": RandomForestRegressor(n_estimators=100, random_state=rs),
            "extra_trees_reg": ExtraTreesRegressor(n_estimators=100, random_state=rs),
            "adaboost_reg": AdaBoostRegressor(random_state=rs),
            "bagging_reg": BaggingRegressor(estimator=DecisionTreeRegressor(), random_state=rs),
        }
