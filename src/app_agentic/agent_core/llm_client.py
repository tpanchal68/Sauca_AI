"""
LLM Orchestration Utilities

This module facilitates the interaction between the user's natural language
prompts and the internal cleansing engine. It prepares the necessary context,
including the governed Rule Schema, to ensure that LLM outputs remain
consistent with the platform's data purification standards.
"""

import json
from src.utils.file_utils import read_text_file


def llm_pipeline_call(user_prompt, api_context, dataframe=None, table_name_hint=None):
    """
    Dispatches a structured request to the Large Language Model to interpret
    cleansing requirements.

    This function acts as a bridge, combining the user's intent with the
    platform's technical constraints (schema and context) to generate a
    predictable transformation plan.

    Args:
        user_prompt (str): The natural language instruction from the user
            (e.g., "Remove outliers from the voltage column").
        api_context (str): Metadata regarding the current application state or
            previous conversation history.
        dataframe (pd.DataFrame, optional): A sample of the data to provide
            the LLM with structural context. Defaults to None.
        table_name_hint (str, optional): The name of the table being processed
            to assist in naming conventions. Defaults to None.

    Returns:
        dict: A structured dictionary containing:
            - 'action' (str): The intended system action (e.g., 'review_rules').
            - 'analysis' (str): The LLM's reasoning or descriptive analysis.
            - 'rules' (str/list): The specific JSON rules mapped to the schema.
            - 'table_name' (str): The suggested or confirmed table name.
    """
    print(f"LLM pipeline call: {user_prompt}")

    # Load the governed rule schema to define the boundaries for the LLM
    schema_filename = "rule_schema.txt"
    rule_schema = read_text_file(schema_filename)

    # Convert the dictionary to a JSON formatted string for the LLM prompt context
    rule_schema = json.dumps(rule_schema)

    # Initial result structure following the governance requirements
    result = {"action": "review_rules", "analysis": "", "rules": "", "table_name": ""}

    return result
