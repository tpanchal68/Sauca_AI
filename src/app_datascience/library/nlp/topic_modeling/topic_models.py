# src/app_datascience/library/nlp/topics_modeling/topic_modeling.py
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Topic Modeling",
    "family": "Natural Language Processing",
    "description": "Unsupervised extraction of abstract topics from text corpora using LDA and Non-Negative Matrix Factorization (NMF).",
}


class TopicModelingWrapper(BaseDSWrapper):
    """
    Standardized Topic Modeling engine for unsupervised text analysis.

    Inherits from BaseDSWrapper to provide consistent logging, data loading,
    and evaluation metrics across the platform's diagnostic suite[cite: 12].
    """

    def __init__(self):
        """
        Initializes the Topic Modeling wrapper[cite: 12].

        Sets the task to 'unsupervised' and configures a default CountVectorizer
        to handle English stop-word removal and feature capping[cite: 12].
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "topic_modeling_family"
        self.vectorizer = CountVectorizer(stop_words="english", max_features=1000)

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of supported topic modeling algorithms[cite: 12].

        Args:
            rs (int): Random state for reproducibility in stochastic estimation.
                Defaults to 42[cite: 12].

        Returns:
            dict: Mapping of algorithm IDs ('lda', 'nmf') to instantiated
                Scikit-Learn estimators[cite: 12].
        """
        return {
            "lda": LatentDirichletAllocation(n_components=5, random_state=rs),
            "nmf": NMF(n_components=5, random_state=rs, init="nndsvd"),
        }

    def run(self, payload: dict) -> dict:
        """
        Executes the specialized unsupervised text learning workflow[cite: 12].

        Workflow:
        1. Loads raw dataset from the provided path[cite: 12].
        2. Vectorizes the specified text column into a frequency matrix[cite: 12].
        3. Selects and fits the requested model (LDA or NMF)[cite: 12].
        4. Calculates unsupervised quality metrics (e.g., Silhouette Score)
           via the inherited evaluation suite[cite: 12].

        Args:
            payload (dict): Configuration containing 'data_path', 'model_info',
                and 'params' (text_column, random_state)[cite: 12].

        Returns:
            dict: Evaluation metrics of the topic distribution in the
                vectorized space[cite: 12].
        """
        model_id = payload["model_info"]["id"]
        data_path = payload["data_path"]
        text_column = payload["params"].get("text_column", "text")
        rs = payload["params"].get("random_state", 42)

        # Data ingestion[cite: 12]
        df = self.load_data(data_path)

        # Vectorize text data into numerical format for the models[cite: 12]
        X_counts = self.vectorizer.fit_transform(df[text_column])

        # Model selection and fitting[cite: 12]
        registry = self._get_registry(rs)
        self.model = registry.get(model_id, registry["lda"])

        self.model.fit(X_counts)
        self.is_fitted = True

        # Use inherited evaluate for silhouette score on vectorized space[cite: 12]
        return self.evaluate(X_counts.toarray())
