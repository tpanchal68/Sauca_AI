"""
External Extensions Module

This module serves as the instantiation point for custom enterprise extensions. 
By decoupling instantiation from initialization, it prevents circular imports 
within the Flask application factory pattern. 

Currently, this module manages the RAG (Retrieval-Augmented Generation) client 
used for agentic analytics and documentation retrieval.
"""

# Import the professional implementation from the dedicated agentic module
from src.app_agentic.agent_core.rag_client import RAGClient

# Instantiate the RAG client object[cite: 5]. 
# Note: This object is globally accessible but remains uninitialized until 
# rag_client.init_app(app) is called within the create_app factory[cite: 3, 5].
rag_client = RAGClient()
