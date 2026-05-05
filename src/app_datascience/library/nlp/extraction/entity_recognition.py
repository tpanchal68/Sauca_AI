# src/app_datascience/library/nlp/extraction/entity_recognition.py
import spacy
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper

# Metadata block for the Śauca.AI engine registry
metadata = {
    "name": "Named Entity Recognition (NER)",
    "family": "Information Extraction",
    "description": "Uses pre-trained spaCy models to identify and categorize entities like names, organizations, and locations in text.",
}


class NERWrapper(BaseDSWrapper):
    """
    Standardized wrapper for Named Entity Recognition (NER) tasks.

    This class leverages spaCy's pre-trained language models to automatically
    identify and classify entities such as organizations, locations, and
    technical identifiers within unstructured text strings.
    """

    def __init__(self):
        """
        Initializes the NER extraction pipeline.

        Sets the default task to 'extraction' and loads the small English
        core model from spaCy ('en_core_web_sm').
        """
        super().__init__()
        self.task = "extraction"
        self.nlp = spacy.load("en_core_web_sm")

    def predict(self, text_list):
        """
        Extracts entities from a list of strings.

        Processes a batch of text through the spaCy pipeline to extract
        entity spans and their corresponding labels.

        Args:
            text_list (list of str): A list of text documents or strings
                to be processed.

        Returns:
            list of list of tuples: A list where each entry contains a
                list of (entity_text, entity_label) tuples for the
                corresponding input document.
        """
        results = []
        # Using nlp.pipe for efficient batch processing of strings
        for doc in self.nlp.pipe(text_list):
            results.append([(ent.text, ent.label_) for ent in doc.ents])
        return results

    def run(self, payload: dict) -> dict:
        """
        Execution entry point for the NER workflow.

        Since this wrapper uses a pre-trained model, it skips the
        traditional 'fitting' phase and immediately returns a
        success status.

        Args:
            payload (dict): Configuration dictionary (required for
                compatibility with the DS Gateway).

        Returns:
            dict: A status summary indicating the engine type and
                the successful completion of the task.
        """
        self.is_fitted = True  # Pre-trained model does not require training
        return {"status": "Success", "task": self.task, "engine": "spacy_ner"}
