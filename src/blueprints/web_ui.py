# src/blueprints/web_ui.py

from flask import Blueprint, render_template
from flask_wtf import FlaskForm  # Assuming this is required by base.html


class EmptyForm(FlaskForm):
    """A minimal form required to satisfy {{ form.csrf_token }} in the template (e.g., in base.html)."""

    pass


web_bp = Blueprint("web_bp", __name__)


@web_bp.route("/")
@web_bp.route("/pipe-workbench")
def pipe_workbench():
    # 1. Instantiate and pass the form object (fixes the previous form error)
    form = EmptyForm()

    # 2. Pass empty data structures for the DataTables table on the landing page
    empty_data_json = "[]"
    empty_column_names = []

    # Renders the Data Pipe page
    return render_template(
        "data_pipe/pipe-workbench.html",
        form=form,  # Passed to satisfy base.html/csrf checks
        current_df_json=empty_data_json,  # Data for the table
        column_names=empty_column_names,  # Column names for fallback
    )


@web_bp.route("/ds-workbench")
def ds_workbench():
    # Renders the Data Science page, which extends base.html
    return render_template("data_science/ds-workbench.html")


@web_bp.route("/dashboard-workbench")
def dashboard_workbench():
    # Renders the Dashboard page
    return render_template("data_viz/dashboard-workbench.html")


@web_bp.route("/settings")
def settings():
    # Renders the Settings page
    return render_template("settings.html")


@web_bp.route("/about")
def about_page():
    # Renders the about page
    return render_template("sauca_about.html")


@web_bp.route("/user_guide")
def user_guide_page():
    return render_template("sauca_user_guide.html")


@web_bp.route("/license")
def license_page():
    # Renders the license page
    return render_template("sauca_legal_license.html")


@web_bp.route("/help")
def help_page():
    # Renders the Help page
    return render_template("help.html")


@web_bp.route("/login")
def login():
    # Renders the Login page
    return render_template("login.html")
