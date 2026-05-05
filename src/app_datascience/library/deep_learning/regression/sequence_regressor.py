"""
Sequence Regression Engine (LSTM/GRU)

This module provides high-capacity recurrent neural networks for numeric 
time-series regression. It includes automated temporal feature engineering 
(lags and rolling statistics) to improve predictive accuracy in hardware 
performance monitoring.

Key Features:
- 3-Layer Deep RNN Architectures (LSTM/GRU) with Dropout.
- Automated Feature Engineering: 3-step lags and rolling window statistics.
- Mandatory Type Unification: Ensures feature names are string-compatible for scaling.
- Comprehensive Evaluation: MAPE, RMSE, MAE, and SHAP-based interpretability.
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Input
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error

from src.app_datascience.library.wrappers.base_dl_wrapper import BaseDeepLearningWrapper
from src.app_datascience.library.utilities.hyper_tuner import HyperTuner

metadata = {
    "name": "Sequence Regressor (LSTM/GRU)",
    "family": "Deep Learning",
    "description": "RNN for numeric time-series regression with automated lag and rolling feature engineering.",
}


class SequenceRegressorWrapper(BaseDeepLearningWrapper):
    """
    Advanced wrapper for deep sequence regression tasks, supporting automated 
    temporal context creation and hyperparameter optimization.
    """

    def __init__(self):
        """Initializes the regressor for continuous numeric prediction."""
        super().__init__()
        self.task = "regression"
        self.engine = "tensorflow_sequence"

    def _get_registry(self, payload: dict):
        """
        Defines deep 3-layer architectures for regression tasks.

        Args:
            payload (dict): Configuration containing units and dropout parameters.

        Returns:
            dict: Compiled Keras Sequential models for LSTM and GRU.
        """
        params = payload.get("params", {})
        input_shape = params.get("input_shape", (1, 1))

        u1, u2, u3 = params.get("units_l1", 128), params.get("units_l2", 64), params.get("units_l3", 32)
        dr = params.get("dropout", 0.2)

        registry = {
            "lstm": Sequential([
                Input(shape=input_shape),
                LSTM(u1, return_sequences=True),
                Dropout(dr),
                LSTM(u2, return_sequences=True),
                Dropout(dr),
                LSTM(u3),
                Dense(1, activation="linear"),
            ]),
            "gru": Sequential([
                Input(shape=input_shape),
                GRU(u1, return_sequences=True),
                Dropout(dr),
                GRU(u2, return_sequences=True),
                Dropout(dr),
                GRU(u3),
                Dense(1, activation="linear"),
            ]),
        }
        return registry

    def prepare_engineered_features(self, df, target_col, window=5):
        """
        Automates temporal context creation through lags and rolling stats.

        Args:
            df (pd.DataFrame): Raw input data.
            target_col (str): The column to predict and lag.
            window (int): Size of the rolling statistics window.

        Returns:
            pd.DataFrame: Engineered dataset with removed NaNs.
        """
        feat_df = df.copy()
        for i in range(1, 4):
            feat_df[f"lag_{i}"] = feat_df[target_col].shift(i)

        feat_df["rolling_mean"] = feat_df[target_col].shift(1).rolling(window=window).mean()
        feat_df["rolling_std"] = feat_df[target_col].shift(1).rolling(window=window).std()
        return feat_df.dropna()

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Executes the regression pipeline: engineering, scaling, tuning, and training.
        """
        target_col = payload.get("target_col")
        features = payload.get("features", [])

        # Step 1-3: Feature Engineering and Data Preparation
        df_engineered = self.prepare_engineered_features(df, target_col)
        extended_features = features + ["lag_1", "lag_2", "lag_3", "rolling_mean", "rolling_std"]
        X, y = self.prepare_model_data(df_engineered, target_col, extended_features)

        # Step 4-5: Type Unification and Partitioning
        if isinstance(X, pd.DataFrame):
            X.columns = [str(c) for c in X.columns]
        X_train, X_val, X_test, y_train, y_val, y_test = self.partition_data(
            X, y, payload.get("split_settings"), payload.get("random_seed", 42)
        )

        # Step 6-7: Multi-Level Scaling and 3D Reshaping
        self.scaler = self.get_scaler(payload.get("scaler_type", "standard"))
        X_train_s, X_val_s, X_test_s = self.apply_scaling(X_train, X_val, X_test)
        y_train_scaled = self.scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_test_scaled = self.scaler.transform(y_test.values.reshape(-1, 1)).flatten()

        n_features = X_train_s.shape[1]
        X_train_3d = X_train_s.reshape((-1, 1, n_features))
        X_test_3d = X_test_s.reshape((-1, 1, n_features))

        # Step 8-10: Tuning and Final Execution
        payload.update({"X_train": X_train_3d, "y_train": y_train_scaled, "X_test": X_test_3d, "y_test": y_test_scaled})
        payload.setdefault("params", {})["input_shape"] = (1, n_features)

        try:
            tuner = HyperTuner(self, n_trials=payload.get("n_trials", 30))
            best_params = tuner.tune(X_train_3d, y_train_scaled)
            payload["params"].update(best_params)
        except Exception as e:
            print(f"Regression tuning failed: {e}")

        return self.run_registry_logic(payload, self._get_registry)

    def evaluate(self, X_test, y_test):
        """
        Provides specialized regression metrics alongside base audit plots.
        """
        y_pred = self.model.predict(X_test).flatten() if not isinstance(self.model, dict) else self.predict(X_test).flatten()
        y_true = np.array(y_test).flatten()

        # Calculate error metrics
        mape = mean_absolute_percentage_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        base_results = super().evaluate(X_test, pd.Series(y_true))
        base_results.update({
            "mape": float(mape),
            "mae": float(mae),
            "rmse": float(rmse),
            "accuracy": base_results.get("r2", 0),  # Map R2 to UI accuracy indicator
        })
        return base_results