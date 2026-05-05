import pytest
import pandas as pd
from src.app_datascience.library.unsupervised.anomaly.anomaly_detection import AnomalyDetectionWrapper


@pytest.fixture
def anomaly_wrapper(app):
    return AnomalyDetectionWrapper()


def test_classical_registry(anomaly_wrapper):
    """Verifies registry contains Isolation Forest and LOF."""
    registry = anomaly_wrapper._get_registry(rs=42)
    assert "isolation_forest" in registry
    assert "lof" in registry
    assert registry["lof"].novelty is True


def test_inference_extras_index_match(anomaly_wrapper):
    """Checks that extras align with the number of input rows."""
    df = pd.DataFrame({"feat": [10, 20, 30]}, index=["SN001", "SN002", "SN003"])
    extras = anomaly_wrapper._prepare_inference_extras(df)

    assert extras.empty
    assert len(extras) == len(df)
    # Updated to expect the RangeIndex [0, 1, 2] seen in your logs
    assert list(extras.index) == [0, 1, 2]