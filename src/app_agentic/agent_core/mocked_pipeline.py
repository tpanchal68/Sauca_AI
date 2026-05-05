"""
Mocked Pipeline Engine

This module provides a deterministic, RegEx-driven alternative to Large Language
Model processing. It extracts data cleansing and transformation rules from
natural language prompts using keyword matching and pattern extraction.

Key features include:
1. Automated Data Upload: Handles initial DataFrame ingestion into the cache.
2. Rule Extraction: Identifies complex rules (Renaming, Filling, Clipping, etc.)
   via regular expressions.
3. Pipeline Inspection: Provides summaries, head/tail views, and help guides
   directly through the agent interface.
"""

from src.utils.file_utils import read_text_file
import json
import os
import re
import pandas as pd
from flask import current_app
import uuid

# Import DB utilities
from src.cache_db import get_db_session, load_df_into_db

# Import the stubs and the new data manipulation tools
from src.app_agentic.agent_core.pipeline_api_stubs import get_pipeline_status, get_current_df
from src.app_datapipe.data_manipulation.data_manipulation_tools import DataInspectionTool

# Set options to display all columns and rows
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


def _try_parse_number(value_str):
    """
    Attempts to cast a string to its appropriate numeric type.

    Args:
        value_str (str): The string value to convert.

    Returns:
        int/float/str: The converted number or the original string if casting fails.
    """
    try:
        if "." in value_str:
            return float(value_str)
        return int(value_str)
    except ValueError:
        return value_str  # Return as string if conversion fails


def mocking_pipeline_call(user_prompt, api_context, dataframe=None, table_name_hint=None):
    """
        Simulates a full agentic pipeline call using deterministic logic.

        This function acts as the primary fallback engine. It parses the user's
        natural language instructions to identify cleansing actions defined in
        the 'rule_schema.json'.

        Args:
            user_prompt (str): The raw text instruction from the user.
            api_context (dict): Current session metadata, including active table names.
            dataframe (pd.DataFrame, optional): New data for upload. Defaults to None.
            table_name_hint (str, optional): A suggested name for new uploads.

        Returns:
            dict/str: A structured response for rule review or a markdown string
                for inspection results and help guides.
        """
    print(f"Mocking pipeline call: {user_prompt}")

    datapipe_dir = current_app.config["DATAPIPE_DIR"]
    print("datapipe_dir: {}".format(datapipe_dir))
    configs_dir = os.path.join(datapipe_dir, "configs")
    print("configs_dir: {}".format(configs_dir))

    instruction_filename = "system_instruction.txt"
    instruction_filepath = os.path.join(configs_dir, instruction_filename)
    system_instruction = read_text_file(instruction_filepath)
    system_instruction = json.loads(json.dumps(system_instruction))
    # print("system_instruction: \n{}".format(system_instruction))
    print("system_instruction type: {}".format(type(system_instruction)))

    schema_filename = "rule_schema.json"
    schema_filepath = os.path.join(configs_dir, schema_filename)
    with open(schema_filepath, "r") as file:
        rule_schema = json.load(file)
    print("rule_schema type: {}".format(type(rule_schema)))

    clean_prompt = user_prompt
    if "[FILE_CONTEXT:" in clean_prompt:
        clean_prompt = re.sub(r"\s*\[FILE_CONTEXT:.*?\]$", "", clean_prompt).strip()

    clean_prompt_lower = clean_prompt.lower()
    print("clean_prompt_lower: {}".format(clean_prompt_lower))

    table_name = api_context.get("table_name")
    print("table_name: {}".format(table_name))

    print("--- Step 1. Handle Data Upload ---")
    if isinstance(dataframe, pd.DataFrame) and not clean_prompt:
        df = dataframe
        original_filename = table_name_hint if table_name_hint else "uploaded_data"
        print("original_filename: {}".format(original_filename))
        # print("df.head(): \n{}".format(df.head()))
        print("df.shape: {}".format(df.shape))
        try:
            with get_db_session() as session:
                load_df_into_db(session, df, original_filename)
            return {
                "action": "file_uploaded",
                "table_name": original_filename,
                "message": f"✅ **Data Upload Successful!** Data for **'{original_filename}'** is now loaded into the cache database (Table: **{original_filename}**). Please tell me what you want to do next (e.g., 'show summary' or 'clean the data').",
            }
        except Exception as e:
            return f"❌ Error loading DataFrame into database: {str(e)}"

    if not table_name and not isinstance(schema_filepath, pd.DataFrame):
        # Allow 'show rules' and 'help' even if data isn't uploaded
        if not any(
            keyword in clean_prompt_lower
            for keyword in ["show rules", "available rules", "list rules", "help", "commands"]
        ):
            return "❌ Please upload data first to initialize the cache database."

    print("--- Step 2. MOCK LLM RULE EXTRACTION (Keyword Matching) ---")
    detected_rules = []
    analysis = "aiml_clustering"

    if "regression analysis" in clean_prompt_lower or "run regression" in clean_prompt_lower:
        analysis = "aiml_regression"

    primary_rules_detected = False
    for rule_name, schema in rule_schema.items():
        if rule_name == "update_cache_db":
            continue

        keyword_match = any(keyword in clean_prompt_lower for keyword in schema["keywords"])

        if keyword_match:
            rule = {"name": rule_name, "endpoint": schema["endpoint"], "params": [p.copy() for p in schema["params"]]}
            detected_rules.append(rule)
            primary_rules_detected = True

    print("primary_rules_detected: {}".format(primary_rules_detected))
    print("🔑 Parameter Extraction for detected rules 🔑")
    if primary_rules_detected:

        def find_rule(name):
            return next((r for r in detected_rules if r["name"] == name), None)

        print("A. RENAME COLUMN (e.g., 'rename SKU to Product_ID')")
        rename_rule = find_rule("rename_column")
        if rename_rule:
            # 🔑 FIX: Robust regex for 'rename (column) COL1 to COL2'
            match = re.search(
                r'(rename|change)\s+(?:column\s+|col\s+)?[\'"]?(\w+)[\'"]?\s+to\s+[\'"]?(\w+)[\'"]?',
                clean_prompt,
                re.IGNORECASE,
            )
            if match:
                old_name = match.group(2)
                new_name = match.group(3)
                for param in rename_rule["params"]:
                    # Assuming standard parameter names for the function stub
                    if param["name"] == "column":
                        param["value"] = old_name
                    elif param["name"] == "new_column_name":
                        param["value"] = new_name
            else:
                detected_rules.remove(rename_rule)

        print("B. FILL MISSING VALUE (e.g., 'fill missing in 'Age' with 0')")
        fill_rule = find_rule("fill_missing_value")
        if fill_rule:
            match = re.search(
                r'fill missing in\s+[\'"]?(\w+)[\'"]?\s+with\s+[\'"]?(.+)[\'"]?', clean_prompt, re.IGNORECASE
            )
            if match:
                column = match.group(1)
                value = match.group(2).strip("'\"")
                for param in fill_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
                    elif param["name"] == "fill_value":
                        param["value"] = _try_parse_number(value)
            else:
                # Check for fill_missing_with_agg instead if basic fill fails
                fill_agg_rule = find_rule("fill_missing_with_agg")
                if fill_agg_rule:
                    agg_match = re.search(
                        r'fill missing in\s+[\'"]?(\w+)[\'"]?\s+with\s+(mean|median|mode|average)',
                        clean_prompt,
                        re.IGNORECASE,
                    )
                    if agg_match:
                        column = agg_match.group(1)
                        method = agg_match.group(2).lower().replace("average", "mean")
                        for param in fill_agg_rule["params"]:
                            if param["name"] == "column":
                                param["value"] = column
                            elif param["name"] == "method":
                                param["value"] = method
                        if fill_rule in detected_rules:
                            detected_rules.remove(fill_rule)
                    elif fill_rule in detected_rules:
                        detected_rules.remove(fill_rule)  # Remove basic fill if no params found
                elif fill_rule in detected_rules:
                    detected_rules.remove(fill_rule)

        print("C. CLIP/FILTER OUTLIERS (e.g., 'clip Price between 10 and 100')")
        clip_or_filter_rule = find_rule("clip_outliers") or find_rule("filter_outliers")
        if clip_or_filter_rule:
            match = re.search(
                r'(clip|filter)\s+[\'"]?(\w+)[\'"]?\s+between\s+([\d\.]+)\s+and\s+([\d\.]+)',
                clean_prompt,
                re.IGNORECASE,
            )
            if match:
                column = match.group(2)
                lower = match.group(3)
                upper = match.group(4)

                lower_val = float(lower)
                upper_val = float(upper)

                for param in clip_or_filter_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
                    elif param["name"].startswith("lower"):
                        param["value"] = lower_val
                    elif param["name"].startswith("upper"):
                        param["value"] = upper_val
            else:
                if clip_or_filter_rule in detected_rules:
                    detected_rules.remove(clip_or_filter_rule)

        print("D. CONVERT DATATYPE (e.g., 'convert Date to datetime')")
        convert_rule = find_rule("convert_datatype")
        if convert_rule:
            match = re.search(r'convert\s+[\'"]?(\w+)[\'"]?\s+to\s+([\w\d]+)', clean_prompt, re.IGNORECASE)
            if match:
                column = match.group(1)
                dtype = match.group(2)
                for param in convert_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
                    elif param["name"] == "dtype":
                        param["value"] = dtype
            else:
                detected_rules.remove(convert_rule)

        # E. DROP MISSING VALUES (e.g., "drop rows with missing data in column Age")
        drop_missing_rule = find_rule("drop_missing_values")
        if drop_missing_rule:
            cols_match = re.search(r'in\s+column[s]?\s+([\w\s,\'"]+)', clean_prompt, re.IGNORECASE)
            if cols_match:
                columns = [c.strip().strip("'\"") for c in cols_match.group(1).split(",")]
                for param in drop_missing_rule["params"]:
                    if param["name"] == "subset_columns":
                        param["value"] = columns
            # The 'axis' parameter defaults to 0 (rows), which is usually correct

        # F. REMOVE DUPLICATES (e.g., "remove duplicates, keeping last")
        remove_dup_rule = find_rule("remove_duplicates")
        if remove_dup_rule:
            keep_match = re.search(r"keeping\s+(first|last|none)", clean_prompt, re.IGNORECASE)
            if keep_match:
                for param in remove_dup_rule["params"]:
                    if param["name"] == "keep":
                        param["value"] = keep_match.group(1).lower()

        # G. APPLY TEXT CASE (e.g., "convert Name to uppercase")
        text_case_rule = find_rule("apply_text_case")
        if text_case_rule:
            match = re.search(
                r'(convert|change)\s+[\'"]?(\w+)[\'"]?\s+to\s+(uppercase|lowercase|titlecase)',
                clean_prompt,
                re.IGNORECASE,
            )
            if match:
                column = match.group(2)
                case = match.group(3).lower().replace("case", "")
                for param in text_case_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
                    elif param["name"] == "case":
                        param["value"] = case
            else:
                detected_rules.remove(text_case_rule)

        # H. REPLACE STRING (e.g., "in Description, replace 'Old' with 'New'")
        replace_string_rule = find_rule("replace_string_value")
        if replace_string_rule:
            match = re.search(
                r'in\s+[\'"]?(\w+)[\'"]?,\s+replace\s+[\'"]?(.+?)[\'"]?\s+with\s+[\'"]?(.+?)[\'"]?',
                clean_prompt,
                re.IGNORECASE,
            )
            if match:
                column = match.group(1)
                old_str = match.group(2).strip("'\"")
                new_str = match.group(3).strip("'\"")
                for param in replace_string_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
                    elif param["name"] == "old_string":
                        param["value"] = old_str
                    elif param["name"] == "new_string":
                        param["value"] = new_str
            else:
                detected_rules.remove(replace_string_rule)

        print("I. STRIP WHITESPACE (e.g., 'strip whitespace from SKU')")
        strip_ws_rule = find_rule("strip_whitespace")
        if strip_ws_rule:
            match = re.search(r'strip whitespace from\s+[\'"]?(\w+)[\'"]?', clean_prompt, re.IGNORECASE)
            if match:
                column = match.group(1)
                for param in strip_ws_rule["params"]:
                    if param["name"] == "column":
                        param["value"] = column
            else:
                detected_rules.remove(strip_ws_rule)

        print("J. FILTER ROWS QUERY (e.g., 'filter rows where Price is greater than 100')")
        filter_query_rule = find_rule("filter_rows_query")
        if filter_query_rule:
            match = re.search(r"(filter|select) rows (where|if)\s+(.+)", clean_prompt, re.IGNORECASE)
            if match:
                query_string = match.group(3).strip()
                for param in filter_query_rule["params"]:
                    if param["name"] == "query_string":
                        param["value"] = query_string
            else:
                detected_rules.remove(filter_query_rule)

        print("K. ASSIGN NEW COLUMN (e.g., 'create new column Revenue as Quantity times Price')")
        assign_column_rule = find_rule("assign_new_column")
        if assign_column_rule:
            match = re.search(
                r'(create|assign|calculate) new column\s+[\'"]?(\w+)[\'"]?\s+(as|=)\s+(.+)', clean_prompt, re.IGNORECASE
            )
            if match:
                new_column = match.group(2)
                formula = match.group(4).strip()
                for param in assign_column_rule["params"]:
                    if param["name"] == "new_column":
                        param["value"] = new_column
                    elif param["name"] == "formula":
                        param["value"] = formula
            else:
                detected_rules.remove(assign_column_rule)

        print("L. PIVOT TABLE (e.g., 'create pivot table with Region as index and sum of Sales')")
        # Due to complexity, this will rely on the user providing keywords and generic defaults
        pivot_rule = find_rule("create_pivot_table")
        if pivot_rule:
            # Simple index/value extraction
            idx_match = re.search(r'index (is|as)\s+[\'"]?(\w+)[\'"]?', clean_prompt, re.IGNORECASE)
            if idx_match:
                for param in pivot_rule["params"]:
                    if param["name"] == "index":
                        param["value"] = idx_match.group(2)

            val_match = re.search(r'(sum|mean|count) of\s+[\'"]?(\w+)[\'"]?', clean_prompt, re.IGNORECASE)
            if val_match:
                for param in pivot_rule["params"]:
                    if param["name"] == "aggfunc":
                        param["value"] = val_match.group(1)
                    if param["name"] == "values":
                        param["value"] = val_match.group(2)
            # Removal logic is complex, keep it for now if keywords matched

        print("M. MELT DATA")
        melt_rule = find_rule("melt_data")
        if melt_rule:
            # 1. Extract ID variables (id_vars)
            id_match = re.search(r"using\s+['\"]?([\w, ]+)['\"]?\s+as\s+id\s+variable[s]?", clean_prompt, re.IGNORECASE)

            # 2. Extract Value variables (value_vars)
            value_match = re.search(
                r"(and|using)\s+['\"]?([\w, ]+)['\"]?\s+as\s+value\s+variable[s]?", clean_prompt, re.IGNORECASE
            )

            id_vars = []
            value_vars = []

            if id_match:
                # Split comma-separated list and strip quotes/whitespace
                id_vars = [v.strip().strip("'\"") for v in id_match.group(1).split(",")]

            if value_match:
                # Split comma-separated list and strip quotes/whitespace
                value_vars = [v.strip().strip("'\"") for v in value_match.group(2).split(",")]

            if id_vars or value_vars:
                # Update parameters only if we successfully found some variables
                for param in melt_rule["params"]:
                    if param["name"] == "id_vars":
                        # Only set if we actually found variables, otherwise keep default (if any)
                        if id_vars:
                            param["value"] = id_vars
                    elif param["name"] == "value_vars":
                        if value_vars:
                            param["value"] = value_vars
            else:
                # If neither ID nor Value variables were found, remove the rule
                detected_rules.remove(melt_rule)

        print("N. NORMALIZE JSON")
        normalize_rule = find_rule("normalize_json_column")
        if normalize_rule:

            # This regex is specifically designed to handle 'Normalize the 'COL_NAME' JSON column'
            match = re.search(
                r'(?:normalize|flatten)[\s\w]*[\'"]?(\w+)[\'"]?(?:\s+(?:json|column))', clean_prompt, re.IGNORECASE
            )

            if match:
                json_column = match.group(1)  # Capture the first word group found
                for param in normalize_rule["params"]:
                    if param["name"] == "json_column":
                        param["value"] = json_column
            else:
                # CRITICAL: If extraction fails, remove the rule so it doesn't get reviewed.
                detected_rules.remove(normalize_rule)

    print("detected_rules: {}".format(detected_rules))
    print("table_name: {}".format(table_name))
    print("AUTOMATICALLY ADD DB UPDATE RULE")
    if detected_rules:
        # --- NEW LOGIC: GENERATE UNIQUE OUTPUT TABLE NAME for the registry ---
        original_file_part = (
            table_name.split("_")[0] if table_name and not table_name.startswith("uploaded_data") else table_name
        )
        unique_suffix = uuid.uuid4().hex[:4]
        # Example: 'sales_123' -> 'sales_clean_a1b2'
        output_table_name = f"{original_file_part}_clean_{unique_suffix}"

        db_update_schema = rule_schema["update_cache_db"]
        db_update_rule = {
            "name": "update_cache_db",
            "endpoint": db_update_schema["endpoint"],
            "params": [
                # CRITICAL: Pass the unique output table name to the execution stub
                {"name": "table_name", "type": "string", "default": table_name, "value": output_table_name}
            ],
        }
        detected_rules.append(db_update_rule)

    print("--- Step 3. Handle Pipeline Status Check ---")
    status_match = re.search(r"(check status|get status|status of)\s+(pipe_\w+)", clean_prompt_lower)

    if status_match:
        pipeline_id = status_match.group(2)
        print(f"---ACTION: Checking status for Pipeline ID: {pipeline_id}---")

        api_result = get_pipeline_status(pipeline_id)
        status = api_result.get("status", "UNKNOWN")

        if status == "COMPLETED":
            details = api_result.get("details", {})
            return (
                f"✅ Pipeline **{pipeline_id}** is **COMPLETED**! 🎉\n\n"
                f"**Summary:**\n"
                f"* Rules Applied: {api_result.get('rules_applied', 0)}\n"
                f"* Final Row Count: {details.get('final_rows', 'N/A')}\n"
                f"* New Columns Created: {details.get('new_columns', 'N/A')}\n"
                f"* Analysis: {api_result.get('analysis_type')}\n"
            )
        elif status == "PROCESSING":
            return f"⏳ Pipeline **{pipeline_id}** is still **PROCESSING**... Please check again in a few seconds."
        else:
            return f"❌ Pipeline **{pipeline_id}** Status: **{status}**. Message: {api_result.get('message', 'Check the server logs for details.')}"

    print("--- Step 4. Handle Structured Rule Extraction for Review ---")
    if detected_rules and table_name:
        return {"action": "review_rules", "analysis": analysis, "rules": detected_rules, "table_name": table_name}

    # print("--- Step 5. Handle Inspection command ('show summary') ---")
    elif any(
        keyword in clean_prompt_lower
        for keyword in ["show summary", "what columns", "describe the data", "get info", "show data", "head", "tail"]
    ):
        print("Getting in show summary function")
        df = None
        data_source = f"Cache DB Table: {table_name}"
        print("data_source: {}".format(data_source))
        try:
            with get_db_session() as session:
                print("session: {}".format(session))
                print("table_name: {}".format(table_name))
                df = get_current_df(session, table_name)
                print("df.head(): \n{}".format(df.head()))
                print("df.shape: {}".format(df.shape))
        except Exception as e:
            return f"❌ Error loading data for inspection from DB: {str(e)}"

        if df is None or df.empty:
            return f"❌ **Data Inspection Failed.** The table **{table_name}** exists but contains **no data** or **no columns** to display. Please re-upload your file or check the previous pipeline execution status."

        print("--- DYNAMIC ROW DISPLAY LOGIC ---")
        display_rows = None
        rows_to_show = 10

        head_match = re.search(r"head\s+(\d+)", clean_prompt_lower)
        tail_match = re.search(r"tail\s+(\d+)", clean_prompt_lower)

        if head_match:
            rows_to_show = int(head_match.group(1))
            rows_to_show = max(1, rows_to_show)

            display_rows = df.head(rows_to_show).to_markdown(index=False)
            header = f"📊 **First {rows_to_show} Rows** ({data_source}):"

        elif tail_match:
            rows_to_show = int(tail_match.group(1))
            rows_to_show = max(1, rows_to_show)

            display_rows = df.tail(rows_to_show).to_markdown(index=False)
            header = f"📊 **Last {rows_to_show} Rows** ({data_source}):"

        if display_rows:
            return f"{header}\n\n" f"```\n{display_rows}\n```"

        print("--- DEFAULT SUMMARY LOGIC ---")
        summary_data = DataInspectionTool.get_summary_info(df)

        column_info_list = []
        info_lines = summary_data["info"].split("\n")

        for line in info_lines:
            line = line.strip()
            if line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 3:
                    col_name = parts[1]
                    non_null_count = parts[2]
                    dtype = parts[-1]
                    column_info_list.append(f"- **{col_name}**: {non_null_count} Non-Null, Type: {dtype}")

        return (
            f"📊 **DataFrame Summary** ({data_source}):\n"  # Single \n for tighter prose
            f"Shape: {summary_data['shape']}\n"  # Single \n for tighter prose
            f"Columns & Types:\n"  # Single \n for tighter prose
            f"{'\n'.join(column_info_list)}\n"  # Single \n for tighter prose
            f"**Missing Values** (per column):\n"
            f"```json\n{json.dumps(DataInspectionTool.check_missing_values(df), indent=2)}\n```"
        )

    # print("--- Step 6. Handle 'Show Rules' command ('show rules') ---")
    elif any(
        keyword in clean_prompt_lower
        for keyword in ["show rules", "available rules", "list rules", "what can i do with data"]
    ):

        cleansing_rules = []
        transform_rules = []

        for rule_name, schema in rule_schema.items():
            if rule_name == "update_cache_db":
                continue

            # Display rule name and example
            rule_info = f"- **`{rule_name}`**\n" f"  > *Example:* {schema.get('example', 'N/A')}"

            if schema["endpoint"].startswith("CLEAN:"):
                cleansing_rules.append(rule_info)
            elif schema["endpoint"].startswith("TRANSFORM:"):
                transform_rules.append(rule_info)

        response_message = (
            "📜 **Available Data Manipulation Rules**\n\n"
            "Here are the specific rules you can ask me to perform on your data. You can combine multiple rules in one prompt.\n\n"
            "## 🧹 Data Cleansing Rules\n"
            f"{'\n'.join(cleansing_rules)}\n\n"
            "## ✨ Data Transformation Rules\n"
            f"{'\n'.join(transform_rules)}"
        )
        return response_message

    # print("--- Step 7. Handle 'Help' command ('help') ---")
    elif any(
        keyword in clean_prompt_lower for keyword in ["help", "commands", "what commands", "start", "list commands"]
    ):

        response_message = (
            "📚 **Agent Command Guide**\n\n"
            "Here are the primary commands you can use:\n\n"
            "## 📥 Data Initialization\n"
            "- **Upload Data**: Use the **upload button** to load a CSV or Excel file.\n"
            "\n## 🔍 Data Inspection\n"
            "- **`show summary`**: Displays the shape, column types, and missing value counts.\n"
            "- **`head 10` / `tail 5`**: Shows the top or bottom rows.\n"
            "\n## ⚙️ Rule Management & Execution\n"
            "- **`show rules`**: **(NEW!)** Lists all available data cleansing and transformation rules **with examples**.\n"
            "- **`check status <pipeline_id>`**: Checks the completion status of an initiated pipeline job (e.g., `check status pipe_4c5990`).\n"
            "- **`clean nulls in Age and rename col1 to ID`**: (Example) Enter a prompt with rules you want to apply.\n"
            "- **`help`**: Shows this list of all primary commands."
        )
        return response_message

    return "I couldn't identify the specific pipeline or inspection action you want. Please be more explicit."
