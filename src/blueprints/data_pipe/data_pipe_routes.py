# src/blueprints/app_datapipe/data_pipe_routes.py

import json
import os
import inspect
from typing import Dict, Any, List

import pandas as pd
from flask import Blueprint, request, jsonify, current_app, session, render_template, redirect, url_for, flash
from flask_wtf import FlaskForm  # NEW: Import for forms
from wtforms import (
    SubmitField,
    RadioField,
    FormField,
    SelectField,
    FieldList,
    SelectMultipleField,
)  # NEW: Import for forms
from wtforms.validators import DataRequired  # NEW: Import for forms

from src.db_crud.pipeline_crud import (
    save_transformation_rules_crud,
    finalize_pipeline_release_crud,
    get_all_pipelines_crud,
    delete_pipeline_crud,
    create_pipeline_job_crud,
    ingest_pipeline_source_crud,
)
from src.models import db, PipelineJob, TransformationHistory

from src.app_datapipe.data_manipulation.data_analysis_suggester import DataAnalysisSuggester
from src.app_datapipe.data_pipe_helper_func import load_df_from_upload, load_df_from_db
from src.app_datapipe.forms import DataSourceForm, RuleTransformationForm, ReleasePipelineForm
from src.db_crud.cache_crud import cache_dataframe, load_cached_dataframe
from src.utils.data_rules import get_rules_by_category
from src.app_datapipe.data_manipulation.data_manipulation_tools import (
    DataCleansingTool,
    DataTransformationTool,
    DataAggregationTool,
)

data_pipe_bp = Blueprint("data_pipe_bp", __name__)

# Placeholder for the DataFrame during the user's session
current_df: pd.DataFrame = None


class ReleaseForm(FlaskForm):
    # Form used to submit the "Release Pipeline" action during transformation
    release_pipeline = SubmitField("Finalize & Release Pipeline")


class VisibilityForm(FlaskForm):
    # Form used on the final release page to set visibility
    visibility = RadioField(
        "Pipeline Visibility",
        choices=[("private", "Keep Private"), ("public", "Share Public")],
        default="private",
        validators=[DataRequired()],
    )
    confirm_release = SubmitField("Confirm Pipeline Release")


def execute_rule_on_df(df: pd.DataFrame, rule: Dict[str, Any]) -> pd.DataFrame:
    """Executes a single data manipulation rule on the DataFrame."""
    function_name = rule["function"]
    params = rule["params"].copy()  # Work on a copy

    # --- NEW: BRIDGE LOGIC FOR PIVOT DATA ---
    if function_name == "pivot_data":
        # Pop 'mappings' to avoid the "unexpected keyword" error found in previous trace
        raw_mappings = params.pop("mappings", [])
        agg_map = {m["column"]: m["function"] for m in raw_mappings if m.get("column")}
        params["value_agg_map"] = agg_map
    elif function_name == "melt_data":
        # No extra dictionary transformation is needed here because
        # id_vars and value_vars are already lists from SelectMultipleField.
        # We simply ensure the tool is called with these lists.
        pass
    elif function_name == "create_new_column":
        # Wrap the individual form fields into the List[Dict] format
        # that your specific tool function expects.
        params = {
            "mappings": [{"new_column_name": params.get("new_column_name"), "expression": params.get("expression")}]
        }
    # ----------------------------------------

    # FIX: Type Casting for numeric parameters
    for key, value in params.items():
        if isinstance(value, str):
            if value.isdigit():
                params[key] = int(value)
            elif value.replace(".", "", 1).isdigit() and "." in value:
                params[key] = float(value)

    # Simple reflection to find the correct tool class
    if function_name in dir(DataCleansingTool):
        Tool = DataCleansingTool
    elif function_name in dir(DataTransformationTool):
        Tool = DataTransformationTool
    elif function_name in dir(DataAggregationTool):
        Tool = DataAggregationTool
    else:
        print(f"Warning: Tool {function_name} not found in any tool class.")
        return df

    try:
        func = getattr(Tool, function_name)
        sig = inspect.signature(func)

        if "rule_params" in sig.parameters:
            return func(df=df.copy(), rule_params=params)
        else:
            return func(df=df.copy(), **params)

    except Exception as e:
        print(f"Error executing rule {function_name} with params {params}: {e}")
        raise RuntimeError(f"Rule Execution Failed: {function_name}") from e


def process_selected_rules(df: pd.DataFrame, selected_rules: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Applies a list of rule dictionaries (function name + params) sequentially
    to the DataFrame.
    """
    if df is None:
        raise ValueError("DataFrame is None. Cannot process rules.")

    print(f"--- Starting Rule Execution Pipeline for {len(selected_rules)} rules ---")
    processed_df = df.copy()

    for i, rule in enumerate(selected_rules):
        rule_name = rule.get("function", "Unknown Rule")
        print(f"[{i + 1}/{len(selected_rules)}] Executing: {rule_name}")

        try:
            processed_df = execute_rule_on_df(processed_df, rule)
            print(f"[{i + 1}/{len(selected_rules)}] SUCCESS. New shape: {processed_df.shape}")
        except RuntimeError as e:
            flash(f"Rule execution failed for '{rule_name}': {e}", "danger")
            print(f"Pipeline stopped due to error: {e}")
            return df  # Return original DF on failure

    print("--- Rule Execution Pipeline Complete ---")
    return processed_df


def get_suggested_rules_config(report) -> Dict[str, Dict[str, Any]]:
    """
    Extracts suggested rule function names and their corresponding parameters
    from the data analysis report.
    """
    suggested_config = {}

    for category in [
        "Suggested_Cleansing_Actions",
        "Suggested_Transformation_Actions",
        "Suggested_Aggregation_Actions",
    ]:
        for action in report.get(category, []):
            try:
                function_name = action["suggestion"]["function"]
                # Extract parameters dictionary (or an empty dict if none exist)
                params = action["suggestion"].get("params", {})

                # Store the function name and its suggested parameters
                suggested_config[function_name] = params
            except (KeyError, TypeError):
                continue

    return suggested_config


# --- Route Definitions (Omitted unchanged routes) ---
@data_pipe_bp.route("/pipe_creation", methods=["GET", "POST"])
def data_pipe_creation():
    print(">>>data_pipe_creation")
    return render_template("data_pipe/pipe-create-workbench.html")


@data_pipe_bp.route("/pipe_manage", methods=["GET", "POST"])
def data_pipe_manage():
    # Fetch all pipeline jobs from the DB
    raw_pipelines = get_all_pipelines_crud()
    enriched_pipelines = []

    for job in raw_pipelines:
        rule_details = []
        total_rules = 0

        # Access history entries ordered by round (assuming history relationship exists)
        # If no relationship is defined, use:
        # TransformationHistory.query.filter_by(job_id=job.job_id).order_by('round_number').all()
        history_entries = job.history.order_by("round_number").all() if hasattr(job, "history") else []

        for h_entry in history_entries:
            try:
                round_rules = json.loads(h_entry.rules_json) if h_entry.rules_json else []
            except (ValueError, TypeError):
                round_rules = []

            total_rules += len(round_rules)

            for r in round_rules:
                func_raw = r.get("function", "transformation")
                func_display = func_raw.replace("_", " ").title()
                params = r.get("params", {})

                # Logic leveraged from your snippet to identify targets
                cols = params.get("subset_columns")
                if isinstance(cols, list) and len(cols) == 0:
                    target = "All Columns"
                elif not cols and "mappings" in params:
                    cols = [m.get("column") for m in params["mappings"] if m.get("column")]
                    target = ", ".join(cols) if cols else "Dataset"
                else:
                    target = ", ".join(cols) if isinstance(cols, list) else str(cols) if cols else "Dataset"

                rule_details.append(f"Round {h_entry.round_number}: {func_display} on [{target}]")

        enriched_pipelines.append(
            {
                "table_name": job.table_name,
                "final_status": job.final_status,
                "rule_count": total_rules,
                "applied_rules": rule_details,
            }
        )

    return render_template("data_pipe/pipe-manage-workbench.html", pipelines=enriched_pipelines)


@data_pipe_bp.route("/delete_pipe/<tablename>", methods=["POST"])
def data_pipe_delete(tablename):

    if delete_pipeline_crud(tablename):
        flash(f"Pipeline '{tablename}' and its source data have been removed.", "success")
    else:
        flash(f"Error: Could not find pipeline '{tablename}'.", "danger")

    return redirect(url_for("data_pipe_bp.data_pipe_manage"))


@data_pipe_bp.route("/data_ingest", methods=["GET", "POST"])
def data_pipe_ingest_data():
    print(">>>data_pipe_ingest_data")
    global current_df
    current_df = None
    table_name = ""

    data_source_form = DataSourceForm()

    if data_source_form.validate_on_submit():
        data_source = data_source_form.data_source.data

        try:
            if data_source == "file":
                uploaded_file = data_source_form.data_file.data
                if not uploaded_file or not uploaded_file.filename:
                    raise ValueError("File source selected, but no file uploaded.")

                table_name = extract_basename_without_extension(uploaded_file.filename)
                print("table_name: {}".format(table_name))

                # 1. Load DF for immediate session use
                current_df = load_df_from_upload(uploaded_file)
                print("current_df.head(): \n{}".format(current_df.head()))
                print("current_df.shape: {}".format(current_df.shape))

                # 2. IMPORTANT: Reset file pointer before saving physically
                uploaded_file.seek(0)

                # 3. Ensure the main job record exists in sauca_db
                # from src.db_crud.pipeline_crud import create_pipeline_job_crud, ingest_pipeline_source_crud
                create_pipeline_job_crud(table_name)

                # 4. Handle physical save to src/data/uploads (with UUID) & log metadata
                ingest_pipeline_source_crud(table_name=table_name, source_type="file", uploaded_file=uploaded_file)

            elif data_source == "db":
                # Custom validation for your specific DB fields
                if not all(
                    [
                        data_source_form.host.data,
                        data_source_form.database.data,
                        data_source_form.user.data,
                        data_source_form.table_name.data,
                    ]
                ):
                    raise ValueError("Database source selected, but required connection fields are missing.")

                table_name = data_source_form.table_name.data
                current_df = load_df_from_db(data_source_form)

                # from src.db_crud.pipeline_crud import create_pipeline_job_crud, ingest_pipeline_source_crud
                create_pipeline_job_crud(table_name)

                # Map all Form fields to the DB config dictionary
                db_details = {
                    "db_type": data_source_form.db_type.data,
                    "host": data_source_form.host.data,
                    "port": data_source_form.port.data,
                    "database": data_source_form.database.data,
                    "user": data_source_form.user.data,
                    "table": table_name,
                    # Note: We usually don't store passwords in plain text JSON;
                    # consider an environment variable or secret manager for the actual password.
                }

                ingest_pipeline_source_crud(table_name=table_name, source_type="database", db_config=db_details)

        except Exception as e:
            session["error_message"] = f"Data Loading Error: {e}"
            return render_template("data_pipe/pipe-ingest-data.html", form=data_source_form)

        # Proceed to cache and redirect
        if current_df is not None and not current_df.empty:
            try:
                EXPIRATION_TIME = 60 * 5
                cache_dataframe(current_df, table_name=table_name, expires_in_seconds=EXPIRATION_TIME)

                session[f"pipe_status_{table_name}"] = "In Progress"
                session[f"pipe_round_{table_name}"] = 1

                return redirect(url_for("data_pipe_bp.data_pipe_transform_data", tablename=table_name))

            except Exception as e:
                session["error_message"] = f"Caching Error: {e}"

    return render_template("data_pipe/pipe-ingest-data.html", form=data_source_form)


@data_pipe_bp.route("/data_transform", methods=["GET", "POST"])
def data_pipe_transform_data():
    print(">>>data_pipe_transform_data")
    table_name = request.args.get("tablename")
    print("table_name: {}".format(table_name))

    df = load_cached_dataframe(table_name)
    print("df.head(): \n{}".format(df.head()))
    print("df.shape: {}".format(df.shape))

    if df is None:
        flash("Data not found. The cache may have expired.", "danger")
        return redirect(url_for("data_pipe_bp.data_pipe_ingest_data"))

    pipe_round_key = f"pipe_round_{table_name}"
    current_round = session.get(pipe_round_key, 1)

    form = RuleTransformationForm()
    release_form = ReleasePipelineForm()

    # --- 1. PREPARE DTYPE-SPECIFIC CHOICES ---
    all_choices = [(col, col) for col in df.columns]

    # Numeric: int, float
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    num_choices = [(c, c) for c in num_cols]

    # Categorical: strings/objects (excluding things that look like dates)
    cat_cols = [c for c in df.columns if pd.api.types.is_object_dtype(df[c]) and "date" not in c.lower()]
    cat_choices = [(c, c) for c in cat_cols]

    # 1. Identify actual datetime objects
    actual_dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    # 2. Identify "Potential" dates based on header names (Common in fresh CSVs)
    potential_dt_cols = [
        c
        for c in df.columns
        if any(word in c.lower() for word in ["date", "time", "timestamp", "created", "updated"])
        and c not in actual_dt_cols  # Don't duplicate
    ]

    # 3. Combine them for the UI dropdown
    dt_cols = actual_dt_cols + potential_dt_cols
    dt_choices = [(c, c) for c in dt_cols]

    # 4. Final Fallback: If still empty, give the user everything
    if not dt_choices:
        dt_choices = all_choices

    # Metadata for JS smart-defaults
    column_metadata = {col: "numeric" if col in num_cols else "string" for col in df.columns}

    # --- 2. POPULATE DROPDOWNS (Strict Type-Safety) ---
    for field_name, field in form._fields.items():
        if not isinstance(field, FormField):
            continue

        # A. Define the Pool
        if field_name in ["clip_outliers", "fill_missing_with_agg", "set_precision_point"]:
            target_choices = num_choices
        elif field_name in ["apply_string_case", "strip_whitespace", "remove_noise", "convert_dict_to_json"]:
            target_choices = cat_choices
        elif field_name in ["split_date_column", "convert_datetime_format"]:
            target_choices = dt_choices
        else:
            target_choices = all_choices

        # B. Force Population of the 'column' field (This fixes Filter Data)
        # We look inside the subform (field.form) for the actual field
        subform = field.form

        if field_name == "pivot_data":
            # Rows and Columns can be anything
            subform.index_cols.choices = all_choices
            subform.columns_col.choices = all_choices
            # Nested values should ideally be numeric
            for entry in subform.mappings:
                entry.column.choices = num_choices if num_choices else all_choices

        if field_name == "melt_data":
            subform.id_vars.choices = all_choices
            subform.value_vars.choices = all_choices

        # Apply to the 'column' field directly (Filter Rule)
        if hasattr(subform, "column"):
            subform.column.choices = target_choices

        # Apply to 'group_columns' (SelectMultipleField)
        if hasattr(subform, "group_columns"):
            subform.group_columns.choices = all_choices

        # Apply to 'subset_columns'
        if hasattr(subform, "subset_columns"):
            subform.subset_columns.choices = all_choices

        # C. Handle FieldLists (Mappings)
        if hasattr(field.form, "mappings"):
            for entry in field.form.mappings:
                if hasattr(entry, "column"):
                    entry.column.choices = target_choices

    # --- 3. INTELLIGENCE LAYER (GET) ---
    if request.method == "GET":
        suggester = DataAnalysisSuggester(df)
        findings = suggester.analyze()

        for rule_key, data in findings.items():
            if hasattr(form, rule_key):
                subform = getattr(form, rule_key).form
                subform.selected.data = True
                cols = list(set(data.get("columns", [])))

                if not cols:
                    continue

                if rule_key == "drop_missing_values":
                    subform.subset_columns.data = cols

                elif rule_key == "strip_whitespace":
                    subform = form.strip_whitespace
                    subform.selected.data = True
                    # Filter AI suggested cols to only include those that are actually categorical
                    valid_cols = [c[0] for c in cat_choices]
                    subform.subset_columns.data = [c for c in cols if c in valid_cols]

                elif hasattr(subform, "mappings"):
                    while len(subform.mappings) > 0:
                        subform.mappings.pop_entry()

                    for col in cols:
                        # 1. Append a new blank entry
                        new_entry = subform.mappings.append_entry()

                        # 2. IMPORTANT: You must re-assign the choices to the NEW entry specifically
                        if rule_key in ["clip_outliers", "fill_missing_with_agg"]:
                            new_entry.column.choices = num_choices
                        elif rule_key in ["apply_string_case", "strip_whitespace"]:
                            new_entry.column.choices = cat_choices
                        else:
                            new_entry.column.choices = all_choices

                        # 3. Now set the data
                        new_entry.column.data = col

                        # 4. Set Rule-Specific Defaults
                        if rule_key == "fill_missing_values":
                            while len(subform.mappings) > 0:
                                subform.mappings.pop_entry()

                            for col in cols:
                                new_entry = subform.mappings.append_entry()
                                # We must re-inject choices for the 'column' dropdown
                                new_entry.column.choices = all_choices
                                new_entry.column.data = col

                                # Intelligence: Default to 'Mean' for numbers, '0' for others
                                if col in num_cols:
                                    new_entry.action.data = "Mean"
                                else:
                                    new_entry.action.data = "0"
                        elif rule_key == "fill_missing_with_agg":
                            new_entry.agg_function.data = "mean"
                        elif rule_key == "clip_outliers":
                            new_entry.lower_percentile.data = 5.0
                            new_entry.upper_percentile.data = 95.0

                # Rule 3: Global String-based fields (like Strip Whitespace)
                elif hasattr(subform, "subset_columns"):
                    subform.subset_columns.data = ", ".join(cols)

                subform.selected.description = f"AI Suggested for: {', '.join(cols)}"

    # --- 3. HANDLE FORM SUBMISSION ---
    if request.method == "POST":
        print("Received POST request!")
        if "release_pipeline" in request.form:
            return redirect(url_for("data_pipe_bp.data_pipe_release_pipeline", tablename=table_name))  #

        form.filter_data.form.column.choices = all_choices

        for field_name, field in form._fields.items():
            if isinstance(field, FormField):
                # 1. Handle Multi-selects
                if hasattr(field.form, "subset_columns"):
                    field.form.subset_columns.choices = all_choices

                # 2. Handle Single Selects (THIS IS WHERE FILTER WAS MISSING)
                if hasattr(field.form, "column"):
                    # This catches filter_data, replace_cell_values (if flat), etc.
                    field.form.column.choices = all_choices

                # 3. Handle specific single fields inside the subform loop
                for sub_field in field.form:
                    if isinstance(sub_field, (SelectField, SelectMultipleField)):
                        s_name = sub_field.short_name
                        # ONLY overwrite column-selection fields
                        if s_name in [
                            "column",
                            "subset_columns",
                            "agg_column",
                            "index_col",
                            "columns_col",
                            "values_col",
                        ]:
                            # Use dt_choices for split date, otherwise all_choices
                            sub_field.choices = dt_choices if field_name == "split_date_column" else all_choices
                        # Leave 'operator', 'how_condition', etc. alone!

                # 4. Handle Mappings
                if hasattr(field.form, "mappings"):
                    for entry in field.form.mappings:
                        if hasattr(entry, "column"):
                            entry.column.choices = all_choices

                # 5. Handle pivot_data
                if field_name == "pivot_data":
                    field.form.index_cols.choices = all_choices
                    field.form.columns_col.choices = all_choices
                    for entry in field.form.mappings:
                        entry.column.choices = all_choices  # or num_choices

        if form.validate_on_submit():
            print("Received form submit!")
            selected_rules_config = []
            for field_name, subform_field in form._fields.items():
                if isinstance(subform_field, FormField) and subform_field.form.selected.data:

                    # Convert Form data to Rule Parameters
                    subform = subform_field.form
                    params = {}

                    for k, v in subform._fields.items():
                        if k in ["selected", "csrf_token"]:
                            continue

                        # Handle FieldList (mappings) as a list of dicts
                        if isinstance(v, FieldList):
                            params[k] = [entry.data for entry in v.entries]
                        else:
                            params[k] = v.data

                    selected_rules_config.append({"function": field_name, "params": params})  #

            if selected_rules_config:
                try:
                    processed_df = process_selected_rules(df, selected_rules_config)

                    cache_dataframe(processed_df, table_name)  #
                    save_transformation_rules_crud(table_name, selected_rules_config, current_round)  #

                    session[pipe_round_key] = current_round + 1
                    flash(f"Round {current_round} applied successfully.", "success")
                    return redirect(url_for("data_pipe_bp.data_pipe_transform_data", tablename=table_name))

                except Exception as e:
                    flash(f"Transformation Error: {str(e)}", "danger")
        else:
            print("Form Errors for submit:", form.errors)
    else:
        print("Form Errors for Post:", form.errors)

    return render_template(
        "data_pipe/pipe-transform-data.html",
        form=form,
        column_metadata=column_metadata,
        all_choices=all_choices,
        num_choices=num_choices,
        cat_choices=cat_choices,
        dt_choices=dt_choices,
        release_form=release_form,
        current_round=current_round,
        table_name=table_name,
        current_df_json=df.head(100).to_json(orient="records"),  #
    )


@data_pipe_bp.route("/release_pipeline", methods=["GET", "POST"])
def data_pipe_release_pipeline():
    print(">>>data_pipe_release_pipeline")

    table_name = request.args.get("tablename")
    form = VisibilityForm()

    # Load the absolute latest data from your transformation rounds
    df = load_cached_dataframe(table_name)
    if df is None:
        flash(f"No final transformed data found for: {table_name}. Please complete transformation rounds.", "danger")
        return redirect(url_for("web_bp.pipe_workbench"))

    if form.validate_on_submit():
        visibility = form.visibility.data

        # Use the migrated CRUD function
        finalize_pipeline_release_crud(table_name, visibility)

        # Cleanup: Clear the transformation round counter for this specific table
        session.pop(f"pipe_round_{table_name}", None)

        flash(
            f"Pipeline '{table_name}' successfully released and set to **{visibility.upper()}**. It is ready for use.",
            "success",
        )

        # Redirect to the main workbench/list view as requested
        return redirect(url_for("data_pipe_bp.data_pipe_manage"))

    # If GET, render the final confirmation page
    return render_template(
        "data_pipe/pipe-release-pipeline.html",
        form=form,
        table_name=table_name,
        current_df_json=df.head(100).to_json(orient="records"),
        column_names=df.columns.tolist(),
    )


def extract_basename_without_extension(original_filename) -> str:
    if not original_filename:
        return "untitled_file"

    base_name = os.path.basename(original_filename)
    root, ext = os.path.splitext(base_name)

    return root


def get_rule_parameters(ToolClass, function_name) -> List[Dict]:
    """Uses reflection to get parameter names and types for a given static method."""
    method = getattr(ToolClass, function_name)
    sig = inspect.signature(method)
    params = []

    # Skip 'df' and 'self' (if it were not static)
    for name, param in sig.parameters.items():
        if name in ["df", "self", "axis", "format"]:  # 'axis' and 'format' are optional or better hardcoded for now
            continue

        param_info = {
            "name": name,
            "required": param.default is inspect.Parameter.empty,
            "annotation": str(param.annotation),
            # Simplified type inference for form rendering
            "html_type": "text",
        }

        # Simple heuristic to improve form input type
        if "int" in param_info["annotation"] or "float" in param_info["annotation"]:
            param_info["html_type"] = "number"
        elif name in [
            "column",
            "old_name",
            "new_name",
            "column_a",
            "column_b",
            "agg_column",
            "json_column",
            "group_columns",
            "id_vars",
            "value_vars",
        ]:
            # These are column names and should be a select field in the final implementation
            param_info["html_type"] = "select"
        elif name in ["agg_function", "operation_type", "case_type", "operator"]:
            # These are choice fields
            param_info["html_type"] = "choice"
        elif "bool" in param_info["annotation"]:
            param_info["html_type"] = "checkbox"

        params.append(param_info)

    return params


def get_all_rules_metadata() -> Dict:
    """Combines rule function names, docstrings, and parameter info."""
    metadata = {}

    # Define the mapping between categories and tool classes
    category_to_tool = {
        "Cleansing": DataCleansingTool,
        "Transformation": DataTransformationTool,
        "Aggregation": DataAggregationTool,
    }

    # Loop through the static methods of each tool class
    for category, ToolClass in category_to_tool.items():
        for func_name, func in inspect.getmembers(ToolClass, inspect.isfunction):
            # Only consider methods that are rules (e.g., have a docstring starting with "Rule:")
            doc = func.__doc__
            if doc and doc.strip().startswith("Rule:"):
                metadata[func_name] = {
                    "docstring": doc.split("\n")[0].replace("Rule: ", "").strip(),
                    "category": category,
                    "function_name": func_name,
                    "parameters": get_rule_parameters(ToolClass, func_name),
                }

    return metadata
