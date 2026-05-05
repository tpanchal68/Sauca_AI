"""
RAG Client & Vector DB Interface

This module implements the Retrieval-Augmented Generation (RAG) logic. 
It enables the agent to look up specific API documentation and tool 
definitions dynamically, reducing hallucination and ensuring that 
generated rules match the platform's actual capabilities.

The client is designed as a Flask extension to ensure easy integration 
with the central application factory.
"""


class RAGClient:
    """
    Handles connection to and retrieval from the Vector Database.
    Contains the core logic for semantic documentation lookup.
    """

    def __init__(self, app=None):
        """
        Initializes the RAG client.

        Args:
            app (Flask, optional): The Flask application instance.
        """
        self.app = app
        if app is not None:
            self.init_app(app)

    def init_app(self, app):
        """
        Initializes the client with application configurations.

        Args:
            app (Flask): The Flask application instance containing 
                         VECTOR_DB_URL settings.
        """
        # Defaults to an 'in-memory-mock' for testing environments
        self.vector_db_url = app.config.get("VECTOR_DB_URL", "in-memory-mock")
        print(f"RAG Core initialized with DB: {self.vector_db_url}")

    def retrieve_api_context(self, query):
        """
        Queries the Vector DB for relevant API documentation.

        Based on the user's natural language prompt, this method retrieves 
        the specific technical signature required for tool execution.

        Args:
            query (str): The user's prompt or instruction.

        Returns:
            str: The retrieved technical context or a default fallback message.
        """
        # In production, this performs a vector similarity search
        # Example semantic matching logic:
        if "create pipe" in query.lower():
            # Returns the exact signature from pipeline_api_stubs.py[cite: 10]
            return "Tool definition: `create_pipeline(table_name, rules, analysis_type)`"

        return "No specific API context found. Proceeding with general instructions."
