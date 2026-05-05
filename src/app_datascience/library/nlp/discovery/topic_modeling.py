# src/app_datascience/library/nlp/discovery/topic_modeling.py

from sklearn.decomposition import LatentDirichletAllocation
from src.app_datascience.library.wrappers.base_uns_wrapper import BaseUnsupervisedWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Topic Modeling",
    "family": "NLP",
    "description": "Extracting abstract topics from a collection of documents using LDA or NMF.",
}


class TopicModelingWrapper(BaseUnsupervisedWrapper):
    """
    Standardized wrapper for unsupervised topic discovery tasks.

    This class leverages Latent Dirichlet Allocation (LDA) to identify
    clusters of words (topics) that frequently co-occur across a corpus
    of text. It is designed for modular integration within the
    unsupervised diagnostic pipeline.
    """

    def __init__(self):
        """
        Initializes the Topic Modeling pipeline.

        Sets the default task to 'unsupervised' and assigns the engine
        identifier for LDA topic discovery.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "lda_topic_discovery"

    def _get_registry(self, rs=42):
        """
        Returns a dictionary of supported topic modeling algorithms.

        Currently supports Latent Dirichlet Allocation (LDA) with a default
        configuration of 5 components.

        Args:
            rs (int): Random state for reproducibility in the stochastic
                variational inference used by LDA. Defaults to 42.

        Returns:
            dict: Mapping of algorithm IDs to instantiated sklearn estimators.
        """
        return {"lda": LatentDirichletAllocation(n_components=5, random_state=rs)}
