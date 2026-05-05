# src/app_datascience/library/supervised/classification/tree_classifiers.py

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
    IsolationForest,
)
from sklearn.tree import DecisionTreeClassifier

from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Tree Classifiers",
    "family": "Decision Trees",
    "description": "Tree-based ensembles including Random Forest, Extra Trees, and AdaBoost.",
}


class TreeClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for tree-based classification and ensemble models.

    This class provides a unified interface for individual decision trees
    and various ensemble strategies (Bagging, Boosting, and Forest-based).
    Tree models are essential for capturing non-linear feature interactions
    often present in hardware manufacturing logs.
    """

    def __init__(self):
        """
        Initializes the Tree Classifier wrapper.

        Sets the default engine identifier to 'tree_family' for tracking
        within the ModelRegistry and performance analytics suite[cite: 10, 15].
        """
        super().__init__()
        self.engine = "tree_family"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of instantiated tree and ensemble estimators.

        The registry includes:
        - decision_tree: A single baseline estimator.
        - random_forest: An ensemble of trees using bootstrap aggregation.
        - extra_trees: Extremely Randomized Trees for lower variance.
        - adaboost: Adaptive Boosting for improved error correction.
        - bagging_trees: A standard bagging wrapper around decision trees.

        Args:
            rs (int): Random state for weight initialization and bootstrapping
                reproducibility. Defaults to 42.

        Returns:
            dict: Mapping of model IDs to their respective Scikit-Learn estimators.
        """
        return {
            "decision_tree": DecisionTreeClassifier(random_state=rs),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=rs),
            "extra_trees": ExtraTreesClassifier(n_estimators=100, random_state=rs),
            "adaboost": AdaBoostClassifier(random_state=rs),
            "bagging_trees": BaggingClassifier(estimator=DecisionTreeClassifier(), random_state=rs),
        }
