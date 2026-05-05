# app/blueprints/data_viz_routes.py
import json

import numpy as np
import pandas as pd
from flask import Blueprint, request, jsonify, current_app, session, render_template, flash, redirect, url_for

from src.app_datascience.pipe_engine import PipeEngine
from src.app_viz.forms import DashboardForm
from src.app_viz.library.plots_bokeh.dashboard_creator import BokehVisualizer
from src.db_crud.cache_crud import load_cached_dataframe

data_viz_bp = Blueprint("data_viz_bp", __name__)


# Helper function to convert column list to WTForms choices format
def prepare_choices(columns):
    """Converts a list of column names into [('name', 'Name'), ...] for WTForms choices."""
    return [(col, col) for col in columns]


# Helper function to group columns by type
def get_column_groups(df):
    """Groups DataFrame columns into numerical, categorical, and datetime types."""
    numerical_cols = []
    categorical_cols = []
    datetime_cols = []

    for col in df.columns:
        # Ignore internal SQLAlchemy/Pandas columns
        if col in ["_sa_instance_state", "id", "Id", "index"]:
            continue

        dtype = df[col].dtype

        if np.issubdtype(dtype, np.number):
            numerical_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            datetime_cols.append(col)
        elif dtype == object or pd.api.types.is_categorical_dtype(dtype):
            # Treat object/string columns as categorical
            categorical_cols.append(col)
        # Fallback for other types (e.g., boolean) - treat as categorical for simplicity
        else:
            categorical_cols.append(col)

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "all": numerical_cols + categorical_cols + datetime_cols,
    }


# Helper function to create grouped choices
def create_grouped_choices(column_groups, include_placeholder=True):
    """
    Creates choices in the WTForms optgroup format:
    [
      ('Group Label 1', [('value1', 'label1'), ...]),
      ...
    ]
    Columns within each group are sorted ascending.
    """
    grouped_choices = []

    # The order of the groups here determines the display order in the dropdown
    groups_to_process = {
        "Numerical": sorted(column_groups["numerical"]),
        "Datetime": sorted(column_groups["datetime"]),
        "Categorical": sorted(column_groups["categorical"]),
    }

    if include_placeholder:
        # Placeholder/default selection should be a flat choice
        grouped_choices.append(("", "Select Column"))

    for label, cols in groups_to_process.items():
        if cols:
            # Filter out empty groups before appending
            grouped_choices.append((label, prepare_choices(cols)))

    return grouped_choices


# Helper function to get the first valid column name from the grouped choices (skipping placeholder)
def get_first_valid_column(choices, preferred_group=None):
    """
    Finds the first valid choice. If a preferred_group label is provided,
    it tries to find the first choice in that group first.
    """

    # 1. Check for preferred group first
    if preferred_group:
        for item in choices:
            group_label = item[0]
            group_choices = item[1]

            # Check for the specific group label and ensure it's a non-empty list
            if group_label == preferred_group and isinstance(group_choices, list) and group_choices:
                return group_choices[0][0]

    # 2. Fallback: Return the first choice in the first available non-empty group
    for item in choices:
        # If it's a flat choice (like the placeholder), skip
        if not isinstance(item[1], list):
            continue

        group_choices = item[1]

        # Check if it's a list (which denotes an optgroup) and not empty
        if isinstance(group_choices, list) and group_choices:
            return group_choices[0][0]

    return ""


def extract_plot_parameters(df):
    """
    Extract data from the source and prepares all column choices and type maps.
    :return: df, x_metric_choices, y_metric_choices, widget_column_choices, all_hover_choices, overlay_choices, summary_choices, column_type_map
    """
    print("Data retrieval started.")

    if df is None:
        return redirect(url_for("data_viz_bp.app_viz_data_ingest"))

    # 1.1. Remove Index/Internal Columns
    columns_to_drop = ["_sa_instance_state", "id"]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    # Ensure all datetime columns are properly converted
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col])

    # 2. Categorize Columns
    column_groups = get_column_groups(df)

    # 3. Prepare Form Choices - Grouped and Sorted

    # X and Y Metrics remain grouped
    x_metric_choices = create_grouped_choices(column_groups, include_placeholder=True)
    y_metric_choices = create_grouped_choices(column_groups, include_placeholder=True)

    # Sort All columns (used for flat selects)
    all_cols_sorted = sorted(column_groups["all"])
    # --- Widget Column Choices (Single Select, Grouped) ---
    # Needs a placeholder 'Select Column'
    widget_column_choices = create_grouped_choices(column_groups, include_placeholder=True)

    # --- Hover Metrics Choices (Multi Select, Grouped) ---
    # Does NOT need a placeholder
    all_hover_choices = create_grouped_choices(column_groups, include_placeholder=False)

    # --- Overlay Choices (Multi Select, Grouped with 'n/a') ---
    grouped_overlay_choices = create_grouped_choices(column_groups, include_placeholder=False)
    overlay_choices = [("none", "n/a (No Overlay)")] + grouped_overlay_choices

    # --- Summary Choices (Multi Select, Grouped with 'n/a') ---
    grouped_summary_choices = create_grouped_choices(column_groups, include_placeholder=False)
    summary_choices = [("none", "n/a (No Summary)")] + grouped_summary_choices

    # --- Plot Type Choices (Manually Grouped and Ordered) ---
    # Grouped and ordered ascending by plot name
    plot_type_choices = [
        # Group 1: Aggregated/Statistical Charts
        (
            "Aggregated/Statistical",
            [
                ("boxplot", "Box/Whisker Plot"),
                ("hbar", "Horizontal Bar Chart"),
                ("hbar_dodge", "Dodged Horizontal Bar"),
                ("hbar_stack", "Horizontal Stacked Bar Chart"),
                ("vbar", "Vertical Bar Chart"),
                ("vbar_dodge", "Dodged Vertical Bar"),
                ("vbar_stack", "Vertical Stacked Bar Chart"),
            ],
        ),
        # Group 2: Trend/Continuous Charts
        (
            "Trend/Continuous",
            [
                ("line", "Line Chart"),
                ("step", "Step Line Plot"),
                ("varea", "Vertical Area Chart"),
                ("varea_step", "Vertical Step Area"),
                ("band", "Band Chart"),
            ],
        ),
        # Group 3: Scatter/Glyph Charts
        (
            "Scatter/Glyph",
            [
                ("circle", "Circle Plot"),
                ("scatter", "Scatter Plot"),
                ("hex", "Hexagon Marker"),
            ],
        ),
        # Group 4: Heatmap/Tile Charts
        (
            "Heatmap/Tile",
            [
                ("heatmap", "Heatmap (Requires Categorical X, Categorical Y)"),
                ("histogram", "Histogram (Requires Numerical Y)"),
                ("box_annotation", "Box Annotations (Requires Categorical X, Numerical Y)"),
            ],
        ),
        # Group 5: Circular Charts
        (
            "Circular",
            [
                ("pie", "Pie Chart"),
                ("donut", "Donut Chart"),
            ],
        ),
        # Group 6: Technical Glyph Charts
        (
            "Technical/Glyph",
            [
                ("rect", "Rectangle"),
                ("ellipse", "Ellipse"),
                ("ray", "Ray"),
            ],
        ),
    ]

    # Map for JS to know column types (remains the same)
    column_type_map = {}
    for group, cols in column_groups.items():
        if group != "all":
            for col in cols:
                column_type_map[col] = group.capitalize()

    # NEW RETURN SIGNATURE: Added plot_type_choices
    return (
        x_metric_choices,
        y_metric_choices,
        widget_column_choices,
        all_hover_choices,
        overlay_choices,
        summary_choices,
        column_type_map,
        plot_type_choices,
    )


def extract_data_pipe_details(raw_projects):
    """
    Helper to transform SQLAlchemy PipelineJob objects into a
    UI-ready list of dictionaries with extracted rule details.
    """
    projects = []
    for job in raw_projects:
        rule_details = []
        total_rules = 0
        history_entries = job.history.order_by("round_number").all()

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
                cols = params.get("subset_columns")

                if isinstance(cols, list) and len(cols) == 0:
                    target = "All Columns"
                elif not cols and "mappings" in params:
                    cols = [m.get("column") for m in params["mappings"] if m.get("column")]
                    target = ", ".join(cols) if cols else "Dataset"
                else:
                    target = ", ".join(cols) if isinstance(cols, list) else "Dataset"

                rule_details.append(f"Round {h_entry.round_number}: {func_display} on [{target}]")

        projects.append(
            {
                "job_id": job.job_id,
                "table_name": job.table_name,
                "updated_at": job.updated_at,
                "rule_count": total_rules,
                "rule_details": rule_details,
            }
        )
    return projects


@data_viz_bp.route("/viz_data_ingest", methods=["GET", "POST"])
def app_viz_data_ingest():
    """
    Ingests data by utilizing the PipeEngine to reconstruct the dataframe.
    Redirects to Pipe Creation if no pipes are found.
    """
    engine = PipeEngine()
    preview_html = None
    selected_id = None

    # 1. Fetch released projects first to check for existence
    raw_projects = engine.get_released_projects()

    # 2. Redirect Logic: If no pipes exist, the user cannot ingest data
    if not raw_projects:
        flash("No Data Pipes detected. Please create and release a Data Pipe before starting an experiment.", "warning")
        return redirect(url_for("data_pipe_bp.data_pipe_creation"))

    if request.method == "POST":
        selected_id = request.form.get("job_id")

        if selected_id:
            # Reconstruct: Replays transformation rules and caches the result
            engine.reconstruct_dataframe(selected_id)

            # Load: Retrieve the cleaned dataframe from the cache.
            cleaned_df = load_cached_dataframe(table_name=f"cache_{selected_id}")

            if cleaned_df is not None:
                session["active_job_id"] = selected_id
                # Generate a preview for the UI
                preview_html = cleaned_df.head(10).to_html(classes="table table-hover table-sm text-success small")
            else:
                preview_html = "<div class='alert alert-danger'>Data loading from cache failed.</div>"

    # 3. Format projects for the dropdown if they exist
    projects = extract_data_pipe_details(raw_projects)

    return render_template(
        "data_viz/data-viz-ingest.html", projects=projects, preview_df=preview_html, selected_id=selected_id
    )


@data_viz_bp.route("/dashboard_creation", methods=["GET", "POST"])
def dashboard_creation():
    # --- 1. Data Retrieval and Choice Preparation ---
    job_id = session.get("active_job_id")
    table_name = f"cache_{job_id}"
    df = load_cached_dataframe(table_name=table_name)

    if df is None:
        return redirect(url_for("data_viz_bp.app_viz_data_ingest"))

    (
        x_metric_choices,
        y_metric_choices,
        widget_column_choices,
        all_hover_choices,
        overlay_choices,
        summary_choices,
        column_type_map,
        plot_type_choices,
    ) = extract_plot_parameters(df)

    default_plot_title = "Dashboard Plot 1"
    # Determine default selected hover metrics:
    # Must use flat list of all columns to find the default 3 values
    all_cols_flat = []
    # Iterate through grouped hover choices to flatten the list of available columns
    for group_label, cols in all_hover_choices:
        if isinstance(cols, list):
            all_cols_flat.extend([col[0] for col in cols])
        else:  # Handle flat choices if any, though all_hover_choices shouldn't have them based on creation
            all_cols_flat.append(group_label)

    # Use the first 3 columns as defaults for hover metrics
    default_hover_metrics_values = all_cols_flat[:3]

    # Correct: Default overlay selection is a list ['none'] for the SelectMultipleField
    default_overlay_selection_value = [overlay_choices[0][0]]  # This is ['none'] (a list)

    script = ""
    div = ""
    plot_title = "Dashboard Preview"

    # Use request.form by default, but allow modification if it's a POST
    form_data = request.form if request.method == "POST" else None

    # MODIFIED DEFAULT LOGIC: X-axis defaults to the first 'Categorical' column
    default_x_metric = get_first_valid_column(x_metric_choices, preferred_group="Categorical")

    # Y-axis defaults to the overall first column found (e.g., Numerical)
    default_y_metric = get_first_valid_column(y_metric_choices)

    # --- 2. CRITICAL FIX: Intercept submitted data and inject/clean defaults for initial fields ---
    if request.method == "POST":
        # Create a mutable copy of the submitted form data
        form_data = request.form.copy()

        # Field names for the *initial* trace (index 0) in the *initial* plot (index 0)
        x_metric_key = "plots-0-x_metric"
        y_metric_key = "plots-0-traces-0-y_metric"
        overlay_key = "plots-0-traces-0-overlay_selections"
        hover_metrics_key = "plots-0-custom_hover_metrics"

        # Default x_metric to the first available *categorical* column
        if x_metric_key in form_data and not form_data.get(x_metric_key):
            form_data[x_metric_key] = default_x_metric

        # Default y_metric to the first available column from the new group structure
        if y_metric_key in form_data and not form_data.get(y_metric_key):
            form_data[y_metric_key] = default_y_metric

        # 2a. Default overlay to ['none'] (multi-select field)
        # Check if the key is missing or if the list of submitted values is empty
        if overlay_key not in form_data or not form_data.getlist(overlay_key):
            form_data.setlist(overlay_key, default_overlay_selection_value)

        # 2b. CRITICAL FIX: REMOVED FAULTY DEFENSIVE CHECK
        # The previous 'elif' block was incorrectly overwriting multi-select values
        # with only the first item in the list. Removing it allows Flask-WTF to
        # correctly parse the full list from the MultiDict.

        # Default custom_hover_metrics (multi-select field)
        if hover_metrics_key not in form_data or not form_data.getlist(hover_metrics_key):
            form_data.setlist(hover_metrics_key, default_hover_metrics_values)

        # Default custom_hover_metrics (multi-select field)
        if hover_metrics_key not in form_data or not form_data.getlist(hover_metrics_key):
            form_data.setlist(hover_metrics_key, default_hover_metrics_values)

    # Instantiate the form using the potentially modified data (or empty form if GET)
    # --- 1. Form Data Handling (Initialize with POST data or empty dict for GET) ---
    form = DashboardForm(form_data)

    def populate_form_choices():
        # Populate choices (must be done after form instantiation and before rendering)

        # --- SUMMARY SELECTIONS ---
        form.summary_selections.choices = summary_choices
        # Default logic: If no data, select ['none']
        if not form.summary_selections.data:
            form.summary_selections.data = ["none"]
            if request.method == "GET":
                form.summary_selections.process_data(form.summary_selections.data)

        for i, plot_field in enumerate(form.plots):
            plot_field.plot_title.data = plot_field.plot_title.data or default_plot_title
            # X-Axis choices are now grouped
            plot_field.x_metric.choices = x_metric_choices
            plot_field.custom_hover_metrics.choices = all_hover_choices

            # Set default X metric if empty, using the derived default
            if not plot_field.x_metric.data and default_x_metric:
                plot_field.x_metric.data = default_x_metric

            # Set default custom_hover_metrics if empty (only for the first plot)
            if i == 0 and not plot_field.custom_hover_metrics.data:
                plot_field.custom_hover_metrics.data = default_hover_metrics_values
                if request.method == "GET":
                    plot_field.custom_hover_metrics.process_data(plot_field.custom_hover_metrics.data)

            for j, trace_field in enumerate(plot_field.traces):
                # Populate choices for trace fields
                trace_field.plot_type.choices = plot_type_choices
                trace_field.y_metric.choices = y_metric_choices
                trace_field.overlay_selections.choices = overlay_choices

                # Set default Y metric if empty, using the derived default
                if not trace_field.y_metric.data and default_y_metric:
                    trace_field.y_metric.data = default_y_metric

                # Set overlay default to ['none'] if empty (GET method only relies on this for defaults)
                if i == 0 and j == 0 and not trace_field.overlay_selections.data:
                    trace_field.overlay_selections.data = default_overlay_selection_value
                    if request.method == "GET":
                        trace_field.overlay_selections.process_data(trace_field.overlay_selections.data)

        for widget_field in form.widgets:
            widget_field.widget_column.choices = widget_column_choices

    populate_form_choices()

    print("form populated: {}".format(form.data))
    # --- 3. Handle Form Submission (POST Request) ---
    if request.method == "POST":
        if form.validate_on_submit():
            visualizer = BokehVisualizer(df)

            script, div, plot_title = visualizer.render_dashboard(form.data)

            flash("Dashboard generated successfully!", "success")

        else:
            # Handle Validation Errors and Navigation
            error_step = 1
            if any(k.startswith("plots") for k in form.errors.keys()):
                error_step = 2
            elif any(k.startswith("widgets") for k in form.errors.keys()):
                error_step = 3

            flash(error_step, "error_step_id")

            print(f"Form validation failed. Auto-navigating to Step {error_step}. Errors:")
            for field, errors in form.errors.items():
                print(f"  Field '{field}': {errors}")

    # --- 4. Render Template ---
    return render_template(
        "data_viz/dashboard_show.html",
        form=form,
        script=script,
        div=div,
        title="Dashboard",
        plot_title=plot_title,
        widget_template_options=widget_column_choices,
        x_metric_choices=x_metric_choices,
        y_metric_choices=y_metric_choices,
        all_hover_choices=all_hover_choices,
        overlay_choices=overlay_choices,
        column_type_map=column_type_map,
        # ADDED: plot_type_choices
        plot_type_choices=plot_type_choices,
    )
