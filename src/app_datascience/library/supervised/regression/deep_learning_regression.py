# src/app_datascience/library/supervised/regression/deep_learning_regression.py
from sklearn.neural_network import MLPRegressor
from src.app_datascience.library.wrappers.base_reg_wrapper import BaseRegressionWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Neural Network Regressors",
    "family": "Deep Learning",
    "description": "Multi-layer Perceptron (MLP) models capable of learning complex non-linear mappings for continuous variable prediction.",
}


class DeepLearningRegressorWrapper(BaseRegressionWrapper):
    """
    Standardized wrapper for feed-forward neural network regression models.

    This class provides a unified interface for Multi-layer Perceptron (MLP)
    regressors, enabling the platform to learn highly non-linear mappings
    between input features and continuous target variables.
    """

    def __init__(self):
        """
        Initializes the Deep Learning regressor wrapper.

        Sets the default engine identifier to 'mlp_regression' for
        tracking within the ModelRegistry and performance dashboards.
        """
        super().__init__()
        self.engine = "mlp_regression"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of pre-configured neural network architectures.

        The registry includes:
        - mlp_standard: A two-layer architecture (100, 50) providing a balance
          between complexity and training speed.
        - mlp_deep: A four-layer architecture (50, 50, 50, 50) designed to
          capture more intricate, deep feature hierarchies.

        Args:
            rs (int): Random state for weight initialization reproducibility.
                Defaults to 42.

        Returns:
            dict: Mapping of model IDs to instantiated MLPRegressor objects.
        """
        return {
            "mlp_standard": MLPRegressor(hidden_layer_sizes=(100, 50), random_state=rs, max_iter=1000),
            "mlp_deep": MLPRegressor(hidden_layer_sizes=(50, 50, 50, 50), random_state=rs, max_iter=1000),
        }
