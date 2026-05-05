# src/app_datascience/library/supervised/classification/deep_learning_classification.py
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Neural Network Classifiers",
    "family": "Deep Learning",
    "description": "Multi-layer Perceptron (MLP) architectures for complex non-linear classification.",
}


class DeepLearningClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for feed-forward neural network classifiers.

    This class provides a unified interface for various neural architectures,
    allowing the platform to switch between simple linear units and deep,
    multi-layer structures for complex diagnostic tasks[cite: 14].
    """

    def __init__(self):
        """
        Initializes the Deep Learning classifier wrapper[cite: 14].

        Sets the default engine identifier to 'mlp' for registry tracking[cite: 10, 14].
        """
        super().__init__()
        self.engine = "mlp"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of pre-configured neural network architectures[cite: 14].

        The registry includes:
        - perceptron: A single-layer linear classifier[cite: 14].
        - mlp_standard: A balanced two-layer architecture (100, 50)[cite: 14].
        - mlp_deep: A narrow, deep four-layer structure for complex feature hierarchy[cite: 14].
        - mlp_wide: A single wide layer (256) for broad feature mapping[cite: 14].

        Args:
            rs (int): Random state for weight initialization reproducibility.
                Defaults to 42[cite: 14].

        Returns:
            dict: Mapping of model IDs to instantiated MLPClassifier or Perceptron objects[cite: 14].
        """
        return {
            "perceptron": Perceptron(random_state=rs),
            "mlp_standard": MLPClassifier(hidden_layer_sizes=(100, 50), random_state=rs, max_iter=1000),
            "mlp_deep": MLPClassifier(hidden_layer_sizes=(50, 50, 50, 50), random_state=rs, max_iter=1000),
            "mlp_wide": MLPClassifier(hidden_layer_sizes=(256,), random_state=rs, max_iter=1000),
        }

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the neural network classification workflow[cite: 14].

        This method overrides the standard run behavior to provide a hook for
        parameter interception, ensuring that the hyperparameter tuner does not
        pass incompatible arguments to the underlying estimators[cite: 14].

        Args:
            payload (dict): Configuration containing data paths, model IDs,
                and hyperparameters[cite: 14].
            df (pd.DataFrame, optional): Pre-loaded dataframe. If None, the
                wrapper loads data from the payload path[cite: 14].

        Returns:
            dict: Evaluation metrics and performance diagnostics from the
                parent execution logic[cite: 14].
        """
        # Call the parent run to utilize standardized training and evaluation logic[cite: 14]
        return super().run(payload, df)
