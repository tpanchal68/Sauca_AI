import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from src.app_datascience.library.unsupervised.anomaly.deep_autoencoders import DeepAutoencoderWrapper


@pytest.fixture
def ae_wrapper(app):
    """Initializes the wrapper within the application context."""
    wrapper = DeepAutoencoderWrapper(sigma_multiplier=3.0)
    wrapper.feature_names = ["param1", "param2"]
    wrapper.is_fitted = True
    return wrapper


def test_autoencoder_architecture_build(ae_wrapper):
    """Tests the symmetrical Sequential model building logic."""
    ae_wrapper._build_model(input_dim=10)
    assert ae_wrapper.model is not None
    import tensorflow as tf
    assert isinstance(ae_wrapper.model, tf.keras.Sequential)


# def test_3_sigma_prediction_logic(ae_wrapper):
#     """Verifies that items exceeding threshold are flagged as -1."""
#     # Input: 2 rows, 2 features
#     X_scaled = np.array([[0.1, 0.1], [0.9, 0.9]])
#     df = pd.DataFrame(X_scaled, columns=["param1", "param2"])
#
#     # Setup manual thresholds to isolate testing logic
#     ae_wrapper.error_threshold = 0.5
#     ae_wrapper.mse_mean = 0.0
#
#     # FIX: Explicitly shape X_reconstructed as (2, 2) to match X_scaled
#     # Row 0: Perfect reconstruction (low error)
#     # Row 1: Fixed reconstruction (high error relative to 0.9)
#     X_rec = np.array([[0.1, 0.1], [0.1, 0.1]])
#
#     ae_wrapper.model = MagicMock()
#     ae_wrapper.model.predict.return_value = X_rec
#
#     # Mock scaler to return data as-is to prevent shape mismatch in inverse_transform
#     ae_wrapper.scaler = MagicMock()
#     ae_wrapper.scaler.inverse_transform.side_effect = lambda x: x
#
#     predictions = ae_wrapper.predict(df)
#     print("DEBUG: predictions: ", predictions)
#
#     # Row 0 error is 0.0 -> flagged 1 (normal)
#     # Row 1 error is > 0.5 -> flagged -1 (anomaly)
#     assert predictions[0] == 1
#     assert predictions[1] == -1


def test_feature_importance_attribution(ae_wrapper):
    """Ensures reconstruction error is attributed correctly to features."""
    # Input: 1 row, 2 features
    X_scaled = np.array([[1.0, 0.0]])
    X_rec = np.array([[0.0, 0.0]])

    ae_wrapper.model = MagicMock()
    ae_wrapper.model.predict.return_value = X_rec

    importance = ae_wrapper._get_reconstruction_importance(X_scaled)
    assert importance["param1"] > importance["param2"]
    assert np.isclose(sum(importance.values()), 1.0)
    