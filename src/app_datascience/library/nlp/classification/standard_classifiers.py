# src/app_datascience/library/nlp/classification/standard_classifiers.py

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from src.app_datascience.library.wrappers.base_clf_wrapper import BaseClassifierWrapper
from ..utilities.vectorization_engines import VectorizationEngine

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Text Classifiers",
    "family": "NLP Classification",
    "description": "Specialized pipelines for text data, including TF-IDF vectorization with Naive Bayes or Linear models.",
}


class NLPClassifierWrapper(BaseClassifierWrapper):
    """
    Standardized wrapper for NLP-based classification tasks.

    This class extends the BaseClassifierWrapper to specifically handle
    unstructured text data. It automates the text preprocessing and
    vectorization steps before fitting standard scikit-learn classifiers.
    """

    def __init__(self):
        """
        Initializes the NLP classification pipeline.

        Sets the default task to 'classification' and instantiates a
        VectorizationEngine for processing text columns.
        """
        super().__init__()
        self.task = "classification"
        self.vectorizer = VectorizationEngine()

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of supported NLP classification models.

        Args:
            rs (int): Random state for reproducibility in stochastic models.
                Defaults to 42.

        Returns:
            dict: Mapping of model IDs to instantiated sklearn estimators.
        """
        return {"naive_bayes": MultinomialNB(), "logistic_regression": LogisticRegression(random_state=rs)}

    def run(self, payload: dict) -> dict:
        """
        Executes the full end-to-end NLP classification workflow.

        Workflow:
        1. Loads raw text data from the provided path.
        2. Fits and transforms the specified text column using the VectorizationEngine.
        3. Identifies and fits the chosen classification model.
        4. Evaluates performance using standard classification metrics.

        Args:
            payload (dict): Configuration dictionary containing:
                - data_path (str): URI for the input CSV/Parquet file.
                - params (dict): Should include 'text_col' and 'target_col'.
                - model_info (dict): Should include the 'id' of the chosen model.

        Returns:
            dict: Evaluation metrics and performance diagnostics.
        """
        # Load and Vectorize
        df = self.load_data(payload["data_path"])
        X = self.vectorizer.fit_transform(df[payload["params"]["text_col"]])
        y = df[payload["params"]["target_col"]]

        # Fit and Evaluate
        self.model = self._get_registry().get(payload["model_info"]["id"])
        self.model.fit(X, y)
        self.is_fitted = True

        # Standard evaluate() returns precision, recall, f1, and accuracy
        return self.evaluate(X, y)
