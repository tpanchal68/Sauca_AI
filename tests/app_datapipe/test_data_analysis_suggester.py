import pytest
import pandas as pd
from src.app_datapipe.data_manipulation.data_analysis_suggester import DataAnalysisSuggester


def test_suggester_noise_detection():
    """Verify that the engine detects HTML and special characters."""
    df = pd.DataFrame({
        "html_col": ["<div>Hello</div>", "Safe text"],
        "clean_col": ["No issues", "Also fine"]
    })
    suggester = DataAnalysisSuggester(df)
    findings = suggester.analyze()

    assert "remove_noise" in findings
    assert "html_col" in findings["remove_noise"]["columns"]
    assert "HTML tags detected" in findings["remove_noise"]["reasons"]


def test_suggester_groupable_detection():
    # Create 100 rows so that 2 unique values is < 5% of total rows
    data = {
        "category": ["A"] * 50 + ["B"] * 50,
        "value": range(100)
    }
    df = pd.DataFrame(data)
    suggester = DataAnalysisSuggester(df)
    findings = suggester.analyze()

    assert "group_and_aggregate" in findings


def test_suggester_duplicate_detection():
    """Verify the global duplicate row finding."""
    df = pd.DataFrame({"A": [1, 1], "B": [2, 2]})
    suggester = DataAnalysisSuggester(df)
    findings = suggester.analyze()

    assert "delete_duplicates" in findings
    assert "Global" in findings["delete_duplicates"]["columns"]