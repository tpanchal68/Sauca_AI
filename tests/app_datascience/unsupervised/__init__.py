import pytest
import pandas as pd
import numpy as np
from src.app_datascience.library.unsupervised.anomaly.anomaly_detection import AnomalyDetectionWrapper

@pytest.fixture
def anomaly_wrapper():
    return AnomalyDetectionWrapper()

def test_classical_registry(anomaly_wrapper):
    """Verifies registry contains Isolation Forest and LOF."""
    registry = anomaly_wrapper._get_registry(rs=42)
    assert "isolation_forest" in registry
    assert "lof" in registry
    # Ensure LOF is configured for novelty detection to allow predict()
    assert registry["lof"].novelty is True

def test_inference_extras_index_match(anomaly_wrapper):
    """Checks that extras return an empty DF indexed to input."""
    df = pd.DataFrame({"feat": [1, 2, 3]}, index=["a", "b", "c"])
    extras = anomaly_wrapper._prepare_inference_extras(df)
    assert extras.empty
    assert len(extras) == len(df)
    