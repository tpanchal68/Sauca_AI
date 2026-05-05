# src/app_datapipe/forms.py

from flask_wtf import FlaskForm
from wtforms import (
    StringField,
    BooleanField,
    FileField,
    PasswordField,
    RadioField,
    FloatField,
    IntegerField,
    SelectField,
    SubmitField,
    FormField,
    SelectMultipleField,
    widgets,
    FieldList,
)
from wtforms.validators import DataRequired, Optional, Length
from flask_wtf.file import FileAllowed


class DataSourceForm(FlaskForm):
    """
    Unified form for selecting data source (File or Database)
    and providing necessary connection/upload details with dynamic field visibility.
    """

    # 1. Source Selection Field (The selector that controls visibility)
    data_source = SelectField(
        "Data Source Type",
        choices=[
            ("", "--- Select Source Type ---"),
            ("file", "CSV / Excel File Upload"),
            ("db", "Database Connection"),
        ],
        validators=[DataRequired(message="Please select a data source type.")],
    )

    # --- File Upload Fields (For 'file' source) ---
    data_file = FileField(
        "Select CSV or Excel File",
        validators=[Optional(), FileAllowed(["csv", "xlsx", "xls"], "CSV or Excel files only!")],
    )

    # --- Database Connection Fields (For 'db' source) ---
    db_type = SelectField(
        "Database Type",
        choices=[("postgres", "PostgreSQL"), ("mysql", "MySQL - Not Implemented")],
        validators=[Optional()],
    )
    host = StringField("Host", validators=[Optional()])
    port = StringField("Port", default="5432", validators=[Optional(), Length(max=5)])
    database = StringField("Database Name", validators=[Optional()])
    user = StringField("User", validators=[Optional()])
    password = PasswordField("Password", validators=[Optional()])
    table_name = StringField("Table Name", validators=[Optional()])

    submit = SubmitField("Load Data")


class VisibilityForm(FlaskForm):
    # Form used on the final release page to set visibility
    visibility = RadioField(
        "Pipeline Visibility",
        choices=[("private", "Keep Private"), ("public", "Share Public")],
        default="private",
        validators=[DataRequired()],
    )
    confirm_release = SubmitField("Confirm Pipeline Release")


class ReleasePipelineForm(FlaskForm):
    release_pipeline = SubmitField("Release Pipeline")


# --- SHARED ENTRY FORMS ---


class MappingEntryForm(FlaskForm):
    column = SelectField("Column", choices=[], validators=[Optional()])
    value = StringField("Value", validators=[Optional()])


class ReplaceEntryForm(FlaskForm):
    column = SelectField("Column", choices=[])
    old_value = StringField("Find")
    new_value = StringField("Replace")


class AggregationMappingForm(FlaskForm):
    column = SelectField("Metric Column", choices=[])
    function = SelectField(
        "Function",
        choices=[
            ("sum", "Sum"),
            ("mean", "Average"),
            ("median", "Median"),
            ("count", "Count (Rows)"),
            ("nunique", "Count (Unique)"),
            ("min", "Minimum"),
            ("max", "Maximum"),
            ("std", "Standard Deviation"),
            ("first", "First Entry"),
            ("last", "Last Entry"),
        ],
    )


class PivotValueMappingForm(FlaskForm):
    column = SelectField("Value Column", choices=[])
    function = SelectField(
        "Function",
        choices=[
            ("sum", "Sum"),
            ("mean", "Average"),
            ("median", "Median"),
            ("count", "Count (Rows)"),
            ("nunique", "Count (Unique)"),
            ("min", "Minimum"),
            ("max", "Maximum"),
            ("std", "Standard Deviation"),
            ("first", "First Entry"),
            ("last", "Last Entry"),
        ],
    )


# --- CLEANSING RULES (Multi-Column Enabled) ---


class DropMissingValuesForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Columns to Check", choices=[], validators=[Optional()])
    how_condition = SelectField(
        "Drop condition",
        choices=[
            ("any", "Drop if ANY selected column is missing"),
            ("all", "Drop only if ALL selected columns are missing"),
        ],
        default="any",
    )


class FillMissingValuesForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class MappingEntry(FlaskForm):
        # Dropdown 1: The Column
        column = SelectField("Column", choices=[])

        # Dropdown 2: The Logic (Replacing the old 'value' StringField)
        action = SelectField(
            "Action",
            choices=[
                ("0", "Fixed Value (Auto)"),  # Logic will handle 0 vs 'None'
                ("Mean", "Mean"),
                ("Interpolate", "Interpolate"),
                ("Previous", "Forward Fill"),
                ("Next", "Backward Fill"),
            ],
        )

    mappings = FieldList(FormField(MappingEntry), min_entries=1)


class FillMissingWithAggForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class AggEntry(FlaskForm):
        column = SelectField("Column", choices=[])
        agg_function = SelectField("Method", choices=[("mean", "Mean"), ("median", "Median"), ("mode", "Mode")])

    mappings = FieldList(FormField(AggEntry), min_entries=1)


class RemoveNoiseForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Columns", choices=[], validators=[Optional()])
    noise_type = SelectMultipleField(
        "Type",
        choices=[
            ("html", "Remove HTML Tags"),
            ("special_chars", "Special Characters"),
            ("numeric", "Numbers"),
            ("excessive_spaces", "Excess Whitespace"),
        ],
    )


class SetPrecisionForm(FlaskForm):
    """Renamed from RoundNumbers to avoid pipeline round confusion"""

    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Numeric Columns", choices=[], validators=[Optional()])
    decimals = IntegerField("Decimal Places", default=2)


class DeleteDuplicatesForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Subset Columns (Optional)", choices=[], validators=[Optional()])


class ClipOutliersForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class ClipEntry(FlaskForm):
        column = SelectField("Column", choices=[])
        lower_percentile = FloatField("Lower %", default=5.0)
        upper_percentile = FloatField("Upper %", default=95.0)

    mappings = FieldList(FormField(ClipEntry), min_entries=1)


class StripWhitespaceForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    # Changed from StringField to SelectMultipleField
    subset_columns = SelectMultipleField("Columns to Strip", choices=[], validators=[Optional()])


# --- TRANSFORMATION RULES (Multi-Column Enabled) ---


class RenameColumnForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class RenameEntry(FlaskForm):
        column = SelectField("Old Name", choices=[])
        new_name = StringField("New Name")

    mappings = FieldList(FormField(RenameEntry), min_entries=1)


class ConvertColumnDtypeForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class DtypeEntry(FlaskForm):
        column = SelectField("Column", choices=[])
        target_dtype = SelectField(
            "Target Type",
            choices=[
                ("int64", "Integer"),
                ("float64", "Float"),
                ("str", "String"),
                ("bool", "Boolean"),
                ("datetime64[ns]", "Datetime"),
            ],
        )

    mappings = FieldList(FormField(DtypeEntry), min_entries=1)


class SplitDateColumnForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    column = SelectField("Date Column", choices=[], validators=[Optional()])


class DropColumnsForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Columns to Delete", choices=[], validators=[Optional()])


class ExtractFeaturesForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Columns to Keep", choices=[], validators=[Optional()])


class ConvertDatetimeFormatForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class DateEntry(FlaskForm):
        column = SelectField("Column", choices=[])
        format = SelectField(
            "Format",
            choices=[
                ("%Y-%m-%d", "Date Only (2025-12-22)"),
                ("%Y-%m-%d %H:%M:%S", "DateTime (2025-12-22 15:00:00)"),
                ("%Y-%m-%d %H:%M:%S %Z%z", "DateTime + Timezone"),
                ("%d/%m/%Y %H:%M", "European (22/12/2025 15:00)"),
                ("custom", "Custom Pandas Format"),
            ],
        )
        custom_format = StringField("Custom Format")  # Hidden by JS unless 'custom' selected

    mappings = FieldList(FormField(DateEntry), min_entries=1)


class ApplyStringCaseForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class CaseEntry(FlaskForm):
        column = SelectField("Column", choices=[], validate_choice=False, validators=[Optional()])
        case_type = SelectField(
            "Case",
            choices=[
                ("lower", "lower"),
                ("upper", "UPPER"),
                ("title", "Title"),
                ("capitalize", "Capitalize"),
                ("swapcase", "Swapcase"),
            ],
        )

    mappings = FieldList(FormField(CaseEntry), min_entries=1)


class ReplaceValueForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    mappings = FieldList(FormField(ReplaceEntryForm), min_entries=1)


class CreateNewColumnForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    new_column_name = StringField("New Column Name", validators=[Optional()])
    expression = StringField("Formula (e.g., ColA + ColB)", validators=[Optional()])


class FilterDataForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    column = SelectField("Column", validators=[Optional()])
    operator = SelectField(
        "Operator",
        choices=[
            ("==", "Equals"),
            ("!=", "Not Equals"),
            (">", "Greater Than"),
            ("<", "Less Than"),
            (">=", "Greater or Equal"),
            ("<=", "Less or Equal"),
            ("contains", "Contains"),
            ("not contains", "Not Contains"),
        ],
    )
    value = StringField("Value", validators=[Optional()])


class NormalizeJsonForm(FlaskForm):
    selected = BooleanField("Apply Rule")

    class JsonEntry(FlaskForm):
        column = SelectField("JSON Column", choices=[])
        prefix = StringField("Prefix")

    mappings = FieldList(FormField(JsonEntry), min_entries=1)


class ConvertDictToJsonForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    subset_columns = SelectMultipleField("Columns", choices=[], validators=[Optional()])


# --- RESHAPING RULES ---


class MeltDataForm(FlaskForm):
    selected = BooleanField("Apply Melt")
    id_vars = SelectMultipleField("Identifier Columns (Keep Fixed)")
    value_vars = SelectMultipleField("Value Columns (To Unpivot)")
    var_name = StringField("New Column Name for Headers", default="Variable")
    value_name = StringField("New Column Name for Values", default="Value")


class PivotDataForm(FlaskForm):
    selected = BooleanField("Apply Pivot")
    index_cols = SelectMultipleField("Index (Rows)", choices=[])
    columns_col = SelectField("Columns (To Pivot)", choices=[])
    mappings = FieldList(FormField(PivotValueMappingForm), min_entries=1)
    show_totals = BooleanField("Add Totals (Margins)", default=False)


# --- AGGREGATION RULES ---


class GroupAndAggregateForm(FlaskForm):
    selected = BooleanField("Apply Rule")
    group_columns = SelectMultipleField("Group By Columns (Comma-separated)", validators=[Optional()])
    # FieldList allows multiple metric/function pairs
    mappings = FieldList(FormField(AggregationMappingForm), min_entries=1)


# --- MASTER FORM ---


class RuleTransformationForm(FlaskForm):
    drop_missing_values = FormField(DropMissingValuesForm)
    fill_missing_values = FormField(FillMissingValuesForm)
    fill_missing_with_agg = FormField(FillMissingWithAggForm)
    remove_noise = FormField(RemoveNoiseForm)
    set_precision_point = FormField(SetPrecisionForm)
    delete_duplicates = FormField(DeleteDuplicatesForm)
    clip_outliers = FormField(ClipOutliersForm)
    strip_whitespace = FormField(StripWhitespaceForm)
    rename_column_headers = FormField(RenameColumnForm)
    convert_column_dtype = FormField(ConvertColumnDtypeForm)
    split_date_column = FormField(SplitDateColumnForm)
    drop_columns = FormField(DropColumnsForm)
    extract_feature_columns = FormField(ExtractFeaturesForm)
    convert_datetime_format = FormField(ConvertDatetimeFormatForm)
    apply_string_case = FormField(ApplyStringCaseForm)
    replace_cell_values = FormField(ReplaceValueForm)
    create_new_column = FormField(CreateNewColumnForm)
    filter_data = FormField(FilterDataForm)
    normalize_json_column = FormField(NormalizeJsonForm)
    convert_dict_to_json = FormField(ConvertDictToJsonForm)
    melt_data = FormField(MeltDataForm)
    pivot_data = FormField(PivotDataForm)
    group_and_aggregate = FormField(GroupAndAggregateForm)
    submit = SubmitField("Apply Transformations")
