import pytest
import pandas as pd
from bokeh.models import Select, DataTable, RangeSlider
from bokeh.layouts import Column
from src.app_viz.library.plots_bokeh.dashboard_creator import BokehVisualizer


@pytest.fixture
def sample_df():
    """Provides a standardized DataFrame for visualizer testing."""
    data = {
        'sales_revenue': [100.5, 200.0, 150.75, 300.2],
        'region_name': ['North', 'South', 'North', 'West'],
        'transaction_date': pd.to_datetime(['2026-01-01', '2026-01-02', '2026-01-03', '2026-01-04']),
        'is_valid': [True, False, True, True]
    }
    return pd.DataFrame(data)


@pytest.fixture
def visualizer(app, sample_df):
    """
    Provides an initialized BokehVisualizer instance within the app context.
    'app' is automatically injected from your conftest.py.
    """
    with app.app_context():
        return BokehVisualizer(sample_df)


def test_initialization_with_app_context(visualizer):
    """Verify ColumnDataSource integrity inside the Flask test context."""
    assert len(visualizer.source.data['sales_revenue']) == 4
    assert 'region_name' in visualizer.original_data


def test_column_grouping(visualizer):
    """Ensure automated column classification is accurate."""
    groups = visualizer.column_groups
    assert 'sales_revenue' in groups['numerical']
    assert 'region_name' in groups['categorical']
    assert groups['type_map']['transaction_date'] == 'datetime'


@pytest.mark.parametrize("input_name, expected", [
    ("total_revenue", "Total Revenue"),
    ("process_id", "Process Id"),
])
def test_format_column_name(visualizer, input_name, expected):
    """Test string formatting for UI labels."""
    assert visualizer._format_column_name(input_name) == expected


def test_widget_creation_logic(visualizer):
    """Verify Select and RangeSlider generation."""
    form_data = {
        "widgets": [
            {"widget_type": "select", "widget_column": "region_name"},
            {"widget_type": "rangeslider", "widget_column": "sales_revenue"}
        ]
    }
    widgets = visualizer._create_widgets(form_data)

    assert len(widgets) == 2
    assert isinstance(widgets[0], Select)
    assert isinstance(widgets[1], RangeSlider)
    assert widgets[1].start == 100.5


def test_data_table_composition(visualizer):
    """Check that the data table is wrapped in the expected Column layout."""
    layout = visualizer._create_data_table()
    assert isinstance(layout, Column)
    # Checks for: Header Div, DataTable, Footer Div
    assert len(layout.children) == 3
    assert isinstance(layout.children[1], DataTable)


def test_summary_panel_html(visualizer):
    """Ensure summary panel generates valid statistical strings."""
    summary_cols = ['sales_revenue']
    div = visualizer._generate_summary_panel(summary_cols)
    assert "Sales Revenue" in div.text
    assert "Total:" in div.text
