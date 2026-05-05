# src/app_datascience/library/nlp/utilities/vectorization_engines.py
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import joblib


class VectorizationEngine:
    """
    Handles TF-IDF and Bag-of-Words conversions for text analytics.

    This utility provides a standardized interface for converting raw text
    documents into numerical feature vectors using common scikit-learn
    strategies.
    """

    def __init__(self, method="tfidf", max_features=5000):
        """
        Initializes the VectorizationEngine with a specific method.

        Args:
            method (str): The vectorization technique to use. Options are
                'tfidf' for Term Frequency-Inverse Document Frequency or
                'count' for Bag-of-Words (CountVectorizer). Defaults to 'tfidf'.
            max_features (int): The maximum number of features (vocabulary size)
                to keep. Defaults to 5000.
        """
        self.method = method
        self.vectorizer = (
            TfidfVectorizer(max_features=max_features)
            if method == "tfidf"
            else CountVectorizer(max_features=max_features)
        )

    def fit_transform(self, raw_documents):
        """
        Learns the vocabulary and returns the document-term matrix.

        This should be used during the training phase to establish the
        feature space.

        Args:
            raw_documents (iterable): An iterable of strings (e.g., a list or
                pandas Series) to be transformed.

        Returns:
            scipy.sparse.csr_matrix: The sparse document-term matrix.
        """
        return self.vectorizer.fit_transform(raw_documents)

    def transform(self, raw_documents):
        """
        Transforms documents to the existing document-term matrix.

        This should be used during inference or evaluation to ensure the
        feature space matches the training set.

        Args:
            raw_documents (iterable): An iterable of strings to be transformed.

        Returns:
            scipy.sparse.csr_matrix: The sparse document-term matrix.
        """
        return self.vectorizer.transform(raw_documents)
