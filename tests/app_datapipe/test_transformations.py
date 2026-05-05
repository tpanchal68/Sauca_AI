import pytest
import pandas as pd
import numpy as np
from src.app_datapipe.library.transformations import TransformationLibrary

@pytest.fixture
def dirty_df():
    """Standardized test data for transformation logic."""
    return pd.DataFrame({
        "A": [1, 2, np.nan],
        "B": [" lower ", "UPPER", "Title"],
        "C": [10.12345, 20.6789, 30.0]
    })

def test_drop_missing_values(dirty_df):
    """Test dropping rows with NaNs."""
    rule = {
        "function": "drop_missing_values",
        "params": {"subset_columns": ["A"], "how_condition": "any"}
    }
    result = TransformationLibrary.apply_rule(dirty_df, rule)
    assert len(result) == 2

def test_apply_string_case(dirty_df):
    """Test converting string columns to upper case."""
    rule = {
        "function": "apply_string_case",
        "params": {"mappings": [{"column": "B", "case_type": "upper"}]}
    }
    result = TransformationLibrary.apply_rule(dirty_df, rule)
    assert result["B"].iloc[0] == " LOWER " # Note: leading/trailing spaces remain

def test_set_precision_point(dirty_df):
    """Test rounding numeric columns."""
    rule = {
        "function": "set_precision_point",
        "params": {"subset_columns": ["C"], "decimals": 1}
    }
    result = TransformationLibrary.apply_rule(dirty_df, rule)
    assert result["C"].iloc[0] == 10.1

def test_rename_column_headers(dirty_df):
    """Test renaming logic via the library interpreter."""
    rule = {
        "function": "rename_column_headers",
        "params": {"mappings": [{"column": "A", "new_name": "Alpha"}]}
    }
    result = TransformationLibrary.apply_rule(dirty_df, rule)
    assert "Alpha" in result.columns
    assert "A" not in result.columns
