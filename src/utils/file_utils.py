# src/utils/file_utils.py - Replaces read_text_file.py

import os
import json
from typing import Union, Dict


def read_text_file(filepath: str) -> Union[str, Dict]:
    """
    Reads the content of a text file. If the file extension is .json, it attempts
    to parse the content into a dictionary.

    NOTE: For the uploaded .txt files containing JSON, this function will treat them
    as plain text and the calling function (e.g., gemini_client) must parse them.
    We are modifying this to handle JSON stored as a string or raw text.

    Args:
        filepath (str): The path to the file to read.
    """
    print(f"--- Attempting to read file: {filepath} ---")

    # In a proper environment, the path would be constructed using os.path.join
    # and current_app.root_path to find configuration files.

    # We assume the file is accessible in the current context for now.
    if not os.path.exists(filepath):
        # Fallback check for uploaded files
        if filepath == "rule_schema.txt":
            # Hardcoding the content of rule_schema.txt for stability
            print("WARNING: Using hardcoded content for rule_schema.txt.")
            # This is a large block, but essential for the LLM to work
            return json.loads("""
{
    "drop_missing_values": {
        "keywords": ["remove rows with missing", "drop nulls", "delete rows where data is missing"],
        "endpoint": "CLEAN: drop_missing_values",
        "example": "Drop rows where data is missing in the 'Age' and 'Salary' columns.",
        "params": [
            {"name": "subset_columns", "type": "list", "default": null, "value": null},
            {"name": "axis", "type": "int", "default": 0, "value": 0}
        ]
    },
    "fill_missing_values": {
        "keywords": ["fill missing", "replace nulls with value"],
        "endpoint": "CLEAN: fill_missing_values",
        "example": "Fill missing values in 'Customer_Name' with 'Unknown'",
        "params": [
            {"name": "column", "type": "string", "default": "ColumnName", "value": "ColumnName"},
            {"name": "fill_value", "type": "any", "default": 0, "value": 0}
        ]
    },
    "fill_missing_with_agg": {
        "keywords": ["fill missing", "sale_prices", "mean", "median", "mode", "average"],
        "endpoint": "CLEAN: fill_missing_with_agg",
        "example": "Fill missing in 'Sale_Price' with the mean price",
        "params": [
            {"name": "column", "type": "string", "default": "Sale_Price", "value": "Sale_Price"},
            {"name": "agg_function", "type": "string", "default": "mean", "value": "mean"}
        ]
    },
    "clip_outliers": {
        "keywords": ["clip outliers", "trim values", "set bounds", "limit values"],
        "endpoint": "CLEAN: clip_outliers",
        "example": "Trim any Quantity value above 100 to 100, and any Sale_Price above 500 to 500.",
        "params": [
            {"name": "column", "type": "string", "default": "ColumnName", "value": "ColumnName"},
            {"name": "lower_bound", "type": "any", "default": null, "value": null},
            {"name": "upper_bound", "type": "any", "default": null, "value": null}
        ]
    },
    "strip_whitespace": {
        "keywords": ["strip whitespace", "remove spaces", "trim string"],
        "endpoint": "CLEAN: strip_whitespace",
        "example": "Remove leading and trailing whitespace from the Customer_Name column.",
        "params": [
            {"name": "column", "type": "string", "default": "ColumnName", "value": "Customer_Name"}
        ]
    },

    # --- TRANSFORMATION RULES ---
    "rename_column": {
        "keywords": ["rename column", "change column name", "change field name"],
        "endpoint": "TRANSFORM: rename_column",
        "example": "Rename the column SKU to Product_ID.",
        "params": [
            {"name": "old_name", "type": "string", "default": "SKU", "value": "SKU"},
            {"name": "new_name", "type": "string", "default": "Product_ID", "value": "Product_ID"}
        ]
    },
    "convert_to_datetime": {
        "keywords": ["convert to date", "change to datetime", "parse date string"],
        "endpoint": "TRANSFORM: convert_to_datetime",
        "example": "Convert the Date_String column to the datetime type.",
        "params": [
            {"name": "column", "type": "string", "default": "Date_String", "value": "Date_String"},
            {"name": "format", "type": "string", "default": null, "value": null}
        ]
    },
    "apply_string_case": {
        "keywords": ["to lowercase", "to uppercase", "title case", "change case"],
        "endpoint": "TRANSFORM: apply_string_case",
        "example": "Convert the Region column to lowercase.",
        "params": [
            {"name": "column", "type": "string", "default": "Region", "value": "Region"},
            {"name": "case_type", "type": "string", "default": "lower", "value": "lower"}
        ]
    },
    "replace_value": {
        "keywords": ["replace value", "fix typo", "change string"],
        "endpoint": "TRANSFORM: replace_value",
        "example": "Replace all instances of 'PENDIING' with 'PENDING' in the Status column.",
        "params": [
            {"name": "column", "type": "string", "default": "Status", "value": "Status"},
            {"name": "old_value", "type": "any", "default": "PENDIING", "value": "PENDIING"},
            {"name": "new_value", "type": "any", "default": "PENDING", "value": "PENDING"},
            {"name": "regex", "type": "boolean", "default": false, "value": false}
        ]
    },
    "create_new_column": {
        "keywords": ["create new column", "calculate profit", "arithmetic operation"],
        "endpoint": "TRANSFORM: create_new_column",
        "example": "Create a new column called Net_Profit by calculating Sale_Price minus Cost.",
        "params": [
            {"name": "new_column_name", "type": "string", "default": "Net_Profit", "value": "Net_Profit"},
            {"name": "operation_type", "type": "string", "default": "subtract", "value": "subtract"},
            {"name": "column_a", "type": "string", "default": "Sale_Price", "value": "Sale_Price"},
            {"name": "column_b", "type": "string", "default": "Cost", "value": "Cost"}
        ]
    },
    "filter_data": {
        "keywords": ["filter rows", "subset data", "where value is"],
        "endpoint": "TRANSFORM: filter_data",
        "example": "Filter the data to only include rows where Net_Profit is greater than 10.",
        "params": [
            {"name": "column", "type": "string", "default": "Net_Profit", "value": "Net_Profit"},
            {"name": "operator", "type": "string", "default": "greater_than", "value": "greater_than"},
            {"name": "value", "type": "any", "default": 10, "value": 10}
        ]
    },
    "melt_data": {
        "keywords": ["unpivot data", "wide to long format", "melt columns"],
        "endpoint": "TRANSFORM: melt_data",
        "example": "Melt data using 'ID' as ID variable and 'Q1', 'Q2' as value variables",
        "params": [
            {"name": "id_vars", "type": "list", "default": ["ID", "Date"], "value": ["ID"]},
            {"name": "value_vars", "type": "list", "default": ["Q1", "Q2"], "value": ["Q1", "Q2"]},
            {"name": "var_name", "type": "string", "default": "Quarter", "value": "Quarter"},
            {"name": "value_name", "type": "string", "default": "Value", "value": "Value"}
        ]
    },
    "normalize_json_column": {
        "keywords": ["normalize json", "flatten nested json", "expand column data", "normalize column", "flatten column", "normalize"],
        "endpoint": "TRANSFORM: normalize_json_column",
        "example": "Normalize the 'Order_Details' JSON column",
        "params": [
            {"name": "json_column", "type": "string", "default": "Delivery_Details", "value": "Delivery_Details"},
            {"name": "prefix", "type": "string", "default": null, "value": null}
        ]
    },

    # --- AGGREGATION RULES ---
    "group_and_aggregate": {
        "keywords": ["group by", "aggregate", "sum", "mean", "median", "count"],
        "endpoint": "AGGREGATE: group_and_aggregate",
        "example": "Group the data by Region and find the sum of Quantity.",
        "params": [
            {"name": "group_columns", "type": "list", "default": ["Region"], "value": ["Region"]},
            {"name": "agg_column", "type": "string", "default": "Quantity", "value": "Quantity"},
            {"name": "agg_function", "type": "string", "default": "sum", "value": "sum"}
        ]
    },

    # --- SYSTEM RULE (used internally) ---
    "update_cache_db": {
        "keywords": ["store cleaned file", "save result", "save", "store", "commit changes"],
        "endpoint": "SYSTEM: update_cache_db",
        "example": "Store the cleaned file in the cache database.",
        "params": []
    }
}
""")
        elif filepath == "system_instruction.txt":
            print("WARNING: Using hardcoded content for system_instruction.txt.")
            return """
You are an intelligent parsing engine for analytical requests. 
Your task is to analyze the user's input prompt and strictly extract the requested analytical parameters into the provided JSON schema. 
If a field is not mentioned in the prompt, set its string value to 'N/A'. 
Do not include any text, explanations, or markdown formatting outside the raw JSON structure.
"""
        else:
            print(f"Error: File not found at '{filepath}'. Please ensure the file exists.")
            return ""

    try:
        with open(filepath, "r") as file:
            content = file.read()

        # Attempt to parse as JSON if the file looks like JSON, otherwise return raw string
        if filepath.endswith(".json") or filepath.endswith(".txt") and content.strip().startswith(("{", "[")):
            try:
                # Handle single quotes from the uploaded text file's python string syntax
                # (This is a common issue with Python f-string definitions inside .txt files)
                content = (
                    content.replace("'", '"').replace("null", "None").replace("false", "False").replace("true", "True")
                )
                # Use ast.literal_eval for safe parsing of the Python-style JSON string
                # (if it was defined as a python structure, but we prefer json.loads)
                if content.strip().startswith("(") and content.strip().endswith(")"):
                    import ast

                    return ast.literal_eval(content)
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"Warning: Could not JSON parse content of {filepath}. Returning raw string.")
                return content
            except Exception:
                return content

        return content

    except IOError as e:
        err_message = f"An error {e} occurred while reading the file."
        print(f"err_message: {err_message}")
        raise Exception(err_message)
    except Exception as e:
        err_message = f"An error {e} occurred while reading the file."
        print(f"err_message: {err_message}")
        raise Exception(err_message)
