"""
Agentic Pipeline Orchestrator

This module serves as the primary dispatcher for user-driven cleansing requests. 
It implements a dual-mode execution strategy, allowing the platform to switch 
between live LLM processing and localized RegEx-based simulation.

The orchestrator ensures that Śauca.AI remains functional in testing environments 
where API access may be restricted or disabled for cost management.
"""

import os
from src.app_agentic.agent_core.llm_client import llm_pipeline_call
from src.app_agentic.agent_core.mocked_pipeline import mocking_pipeline_call

# Configuration: Determines if the system should bypass live API calls
SIMULATE_API = os.getenv("SIMULATE_API", "False").lower() in ("true", "1", "t")

# API Configuration: Google Gemini credentials and endpoint details
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent"
MAX_RETRIES = 5
BASE_DELAY = 2  # Seconds


def orchestrate_pipeline_call(user_prompt, api_context, dataframe=None, table_name_hint=None):
    """
    Orchestrates the resolution of a user cleansing request through the appropriate engine.

    This function evaluates the current environment configuration to decide 
    whether to invoke the Gemini LLM for complex parsing or use a deterministic 
    mocked pipeline for testing purposes.

    Args:
        user_prompt (str): The natural language instruction provided by the user.
        api_context (str): Contextual metadata or conversation history to guide the agent.
        dataframe (pd.DataFrame, optional): Structural data sample used for context. Defaults to None.
        table_name_hint (str, optional): Suggested name for the resulting data asset. Defaults to None.

    Returns:
        dict: A structured dictionary containing the cleansing action, analysis, 
            and mapped transformation rules.
    """
    print(f"Orchestrating pipeline call: {user_prompt}")

    # Logging current execution context for auditability
    print("user_prompt: {}".format(user_prompt))
    print("api_context: {}".format(api_context))
    if dataframe is not None:
        print("dataframe.head(): \n{}".format(dataframe.head()))
        print("dataframe.shape: {}".format(dataframe.shape))
    print("table_name_hint: {}".format(table_name_hint))

    # --- SIMULATION CHECK ---
    # Logic Gate: Return mock response if simulation is explicitly enabled 
    # OR if the API key is absent to preserve system stability.
    is_simulating = SIMULATE_API or not GEMINI_API_KEY

    if is_simulating:
        if SIMULATE_API:
            print("SIMULATE_API is True. Returning mock response for testing.")
        else:
            print("API Key missing. Returning mock response for testing.")

        # Invoke the mocked pipeline which utilizes RegEx for rule extraction
        print("Extracting rules using RegEx and return...")
        result = mocking_pipeline_call(
            user_prompt, api_context, dataframe=dataframe, table_name_hint=table_name_hint
        )
        print("Mock response: {}".format(result))
        return result

    else:
        # Proceed with Large Language Model parsing for complex rule interpretation
        print("Using GEMINI to parse the rules.")
        result = llm_pipeline_call(
            user_prompt, api_context, dataframe=dataframe, table_name_hint=table_name_hint
        )
        print("LLM response: {}".format(result))
        return result
