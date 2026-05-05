from flask_wtf import FlaskForm
from wtforms import StringField, SelectField, SelectMultipleField, SubmitField, HiddenField, IntegerRangeField
from wtforms.validators import DataRequired, Optional


class AutoModelForm(FlaskForm):
    """Simplified form for AI-recommended strategies."""

    mode = HiddenField("mode", default="auto")
    analysis_id = HiddenField("analysis_id", validators=[DataRequired()])
    submit = SubmitField("Launch AI Strategy")


class ExpertModelForm(FlaskForm):
    """
    Detailed form for manual model engineering.
    Updated with Drawer support to distinguish between task types.
    """

    mode = HiddenField("mode", default="manual")

    # NEW: Captures the active UI drawer (Intent)
    # This is hidden because it's controlled by the large buttons in the UI
    drawer_type = HiddenField("drawer_type", default="regression")

    # 1. Algorithm Selection
    model_class = SelectField(
        "1. Algorithm Selection",
        choices=[],
        validators=[DataRequired()],
        render_kw={"class": "form-select bg-dark text-white border-secondary", "id": "expertModelSelect"},
    )

    # 2. Data Target Outcome Column
    target_col = SelectField(
        "2. Target (Y)",
        choices=[],
        validators=[Optional()],  # Optional for Unsupervised drawer
        render_kw={"class": "form-select bg-dark text-white border-secondary", "id": "targetSelect"},
    )

    # 3. Datetime Column Selection
    date_col = SelectField(
        "3. Time Dimension (Date Time)",
        choices=[],
        validators=[Optional()],
        render_kw={"class": "form-select bg-dark text-white border-secondary", "id": "dateSelect"},
    )

    # 3. Treatment Column Selection
    treatment_col = SelectField(
        "3. Treatment Column",
        choices=[],
        validators=[Optional()],
        render_kw={"class": "form-select bg-dark text-white border-secondary", "id": "dateSelect"},
    )

    # 4. Data Feature Selection
    features = SelectMultipleField(
        "4. Features (X)",
        choices=[],
        default=[],
        validators=[DataRequired()],
    )

    # 5. Data Scaler
    scaler_type = SelectField(
        "5. Scaling Strategy",
        choices=[
            ("standard", "StandardScaler (Default)"),
            ("minmax", "MinMaxScaler (Best for Anomalies)"),
            ("robust", "RobustScaler (Outlier Resistant)"),
            ("none", "None (Raw Data)"),
        ],
        default="standard",
        render_kw={"class": "form-select bg-dark text-white border-secondary"},
    )

    # 6. Data Partitioning Sliders
    split_train = IntegerRangeField(
        "Training Set Size (%)",
        default=70,
        render_kw={"class": "form-range custom-range-train", "min": "50", "max": "90", "id": "rangeTrain"},
    )

    split_val = IntegerRangeField(
        "Validation Set Size (%)",
        default=15,
        render_kw={"class": "form-range custom-range-val", "min": "5", "max": "25", "id": "rangeVal"},
    )

    submit = SubmitField("Initialize Training Pipeline")
