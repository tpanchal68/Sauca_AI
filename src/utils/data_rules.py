import os
import json
from flask import current_app

# --- File Path Resolution ---
SRC_DIR = current_app.config["SRC_DIR"]
print("SRC_DIR: {}".format(SRC_DIR))
utils_dir = os.path.join(SRC_DIR, "utils")
RULE_SCHEMA_PATH = os.path.join(utils_dir, "configs", "rule_schema.json")
print("RULE_SCHEMA_PATH: {}".format(RULE_SCHEMA_PATH))


def load_rule_definitions():
    """Reads and parses the rule definitions from the JSON file."""
    try:
        with open(RULE_SCHEMA_PATH, "r") as f:
            # The structure of the JSON is {rule_name: {details...}}
            return json.load(f)
    except FileNotFoundError:
        # In a production environment, you would log this error
        print(f"Error: Rule schema file not found at {RULE_SCHEMA_PATH}. Returning empty rules.")
        return {}
    except json.JSONDecodeError:
        print("Error: Could not decode JSON from rule_schema.json. Returning empty rules.")
        return {}


# Load the rules globally once when the module is imported
# This variable is now imported and used by forms.py
RULE_DEFINITIONS = load_rule_definitions()


def get_rules_by_category():
    """
    Organizes rules into categories (Cleansing, Transformation, Aggregation)
    for display in the UI. This is used by the data_transformation_rules_form_content.html template.

    Returns:
        Dict[str, Dict[str, str]]: {Category: {field_name: label_text}}
    """
    print(">>> get_rules_by_category")

    categories = {"Cleansing": {}, "Transformation": {}, "Aggregation": {}}

    for rule_name, rule_data in RULE_DEFINITIONS.items():
        # The category is derived from the first part of the 'endpoint' value (e.g., 'CLEAN')
        endpoint_prefix = rule_data.get("endpoint", "").split(":")[0]

        if endpoint_prefix == "CLEAN":
            category = "Cleansing"
        elif endpoint_prefix == "TRANSFORM":
            category = "Transformation"
        elif endpoint_prefix == "AGGREGATE":
            category = "Aggregation"
        else:
            # Skip rules without a recognized category
            continue

        # Use the 'example' description as the user-friendly label, or generate one
        label = rule_data.get("description", rule_name.replace("_", " ").title())

        # Map the rule name (which is used as the form field name) to its label
        categories[category][rule_name] = label

    return categories
