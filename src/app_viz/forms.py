# forms.py

from flask_wtf import FlaskForm
from wtforms import (
    SelectField as BaseSelectField,
    SelectMultipleField as BaseSelectMultipleField,
    SubmitField,
    FieldList,
    FormField,
    StringField,
)
from wtforms.validators import DataRequired, Optional


class GroupedSelectField(BaseSelectField):
    """
    Custom SelectField that handles WTForms grouped choices format for validation
    and rendering (via _forms_macros.html).
    """

    def iter_choices(self):
        """
        Iterate through choices. This method is used by validators (like AnyOf,
        implicitly used by DataRequired for SelectField) to find valid values.
        It needs to flatten the grouped choices and yield a 4-element tuple
        for compatibility with the base Select widget.
        """
        for value, label_or_group in self.choices:
            if isinstance(label_or_group, list):
                # This is a group, iterate through the inner choices
                for inner_value, inner_label in label_or_group:
                    # FIX: Yield 4 elements: (value, label, selected, render_kw)
                    yield (inner_value, inner_label, self.data == inner_value, {})
            else:
                # This is a flat choice
                # FIX: Yield 4 elements: (value, label, selected, render_kw)
                yield (value, label_or_group, self.data == value, {})

    def pre_validate(self, form):
        """
        Since SelectField usually validates against choices, we must override the
        default behavior that checks all choices only if we intend to allow
        values outside the choices (we don't).

        By overriding iter_choices, the base SelectField validation should now work.
        """
        super(GroupedSelectField, self).pre_validate(form)


class GroupedSelectMultipleField(BaseSelectMultipleField):
    """
    Custom SelectMultipleField that handles WTForms grouped choices format for
    validation and rendering (via _forms_macros.html).
    """

    def iter_choices(self):
        """
        Iterate through choices, flattening the grouped format.
        Needs to yield a 4-element tuple for compatibility with the base Select widget.
        """
        if self.data is None:
            self.data = []

        for value, label_or_group in self.choices:
            if isinstance(label_or_group, list):
                # This is a group, iterate through the inner choices
                for inner_value, inner_label in label_or_group:
                    selected = self.data is not None and inner_value in self.data
                    # FIX: Yield 4 elements: (value, label, selected, render_kw)
                    yield (inner_value, inner_label, selected, {})
            else:
                # This is a flat choice
                selected = self.data is not None and value in self.data
                # FIX: Yield 4 elements: (value, label, selected, render_kw)
                yield (value, label_or_group, selected, {})

    def pre_validate(self, form):
        """
        Similar to GroupedSelectField, ensure the base validation works with the
        overridden iter_choices.
        """
        super(GroupedSelectMultipleField, self).pre_validate(form)


# --- 1. Trace Settings Form (Nested) ---
class TraceSettingsForm(FlaskForm):
    """Settings for a single line/bar/scatter trace on a plot canvas."""

    plot_type = GroupedSelectField(
        "Plot Type",
        choices=[],  # Dynamically populated with grouped plot types
        default="vbar",
        validators=[DataRequired()],
    )

    y_metric = GroupedSelectField(
        "Y-Axis Metric", choices=[], validators=[DataRequired()]  # Dynamically populated with grouped columns
    )

    # Added as a GroupedSelectMultipleField
    overlay_selections = GroupedSelectMultipleField(
        "Overlay/Grouping Column(s)",
        choices=[],  # Dynamically populated with grouped columns + 'none'
        validators=[Optional()],
        description="Categorical or time column(s) to group/color traces by (e.g., Year, Product).",
    )

    trace_color = BaseSelectField(
        "Trace Color",
        choices=[
            ("blue", "Blue"),
            ("red", "Red"),
            ("green", "Green"),
            ("purple", "Purple"),
            ("orange", "Orange"),
            ("brown", "Brown"),
            ("pink", "Pink"),
        ],
        default="blue",
        validators=[DataRequired()],
    )

    legend_location = BaseSelectField(
        "Legend Location",
        choices=[
            ("top_right", "Top Right"),
            ("top_left", "Top Left"),
            ("bottom_right", "Bottom Right"),
            ("bottom_left", "Bottom Left"),
            ("center_right", "Center Right"),
        ],
        default="top_right",
        validators=[DataRequired()],
    )


# --- 2. Plot Canvas Form (Nested) ---
class PlotCanvasForm(FlaskForm):
    """Settings for the overall plot canvas (axes, title, etc.)."""

    plot_title = StringField("Plot Title", validators=[DataRequired()])

    x_metric = GroupedSelectField(
        "X-Axis Metric",
        choices=[],  # Dynamically populated with grouped columns
        validators=[DataRequired()],
        description="Required X-axis shown in x-axis tooltip.",
    )

    # Added as a GroupedSelectMultipleField
    custom_hover_metrics = GroupedSelectMultipleField(
        "Custom Hover Metrics",
        choices=[],  # Dynamically populated with grouped columns
        validators=[Optional()],
        description="Additional columns to show in the hover tooltips.",
    )

    # FieldList for one or more traces
    traces = FieldList(FormField(TraceSettingsForm), min_entries=1, max_entries=5, label="Plot Traces")


# --- 3. Widget Settings Form (Nested) ---
class WidgetSettingsForm(FlaskForm):
    """Settings for a single interactive filtering widget."""

    widget_type = BaseSelectField(
        "Widget Type",
        choices=[
            ("select", "Single Select"),
            ("multi_select", "Multi Select"),
            ("slider", "Range Slider (Numerical/Time)"),
        ],
        default="select",
        validators=[DataRequired()],
    )

    widget_column = GroupedSelectField(
        "Column to Filter",
        choices=[],  # Must be dynamically populated with available data columns
        validators=[DataRequired()],
    )

    csrf_token = StringField(render_kw={"type": "hidden", "class": "csrf_token_hidden"})


# --- 4. Main Dashboard Form ---
class DashboardForm(FlaskForm):
    """The main form containing shared controls and dynamic components."""

    # Shared Controls
    layout_template = BaseSelectField(
        "Dashboard Layout",
        choices=[
            ("column", "Stacked (Column)"),
            ("row", "Side-by-Side (Row)"),
            ("grid", "Grid (Square)"),
            ("nested", "Metrics Top, Plots Grid, Table Bottom"),
        ],
        default="column",
        validators=[DataRequired()],
    )

    # Allow user to add summary of selected columns to dashboard
    summary_selections = GroupedSelectMultipleField(
        "Dashboard Summary Columns",
        choices=[],
        validators=[Optional()],
        description="Select column names to display summary in the dashboard.",
    )

    # Dynamic Component 1: Plots
    plots = FieldList(
        FormField(PlotCanvasForm),  # FieldList of Plot Canvas containers
        min_entries=1,
        max_entries=5,
        label="Dashboard Plots",
    )

    # Dynamic Component 2: Widgets
    widgets = FieldList(
        FormField(WidgetSettingsForm),
        min_entries=0,  # Allows for zero widgets
        max_entries=4,
        label="Dashboard Widgets",
    )

    submit = SubmitField("Generate Dashboard")
