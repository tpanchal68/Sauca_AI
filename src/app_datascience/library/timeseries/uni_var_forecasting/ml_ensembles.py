# src/app_datascience/library/timeseries/uni_var_forecasting/ml_ensembles.py

import pandas as pd
import numpy as np
from sklearn.ensemble import VotingRegressor, RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_timeseries_wrapper import BaseTimeSeriesWrapper

# Metadata for the Śauca.AI Engine Registry
metadata = {
    "name": "ML Windowing Ensemble",
    "family": "Machine Learning Forecasters",
    "description": "Ensemble forecasting using a Voting Regressor with individual member tuning.",
}


class MLEnsembleTimeSeriesWrapper(BaseTimeSeriesWrapper):
    """
    Standardized wrapper for univariate ensemble time-series forecasting.

    This class uses a sliding window approach to generate stationary features (percent changes)
    and predicts the 'Delta' from the current state. By using a Voting Regressor
    combining RF, GBT, and Extra Trees, it reduces variance and improves stability for
    hardware parametric forecasting[cite: 1, 14].
    """

    def __init__(self, window_size=5):
        """
        Initializes the ML Ensemble wrapper.

        Args:
            window_size (int): The number of historical lags to include in
                the feature set. Defaults to 5.
        """
        super().__init__()
        self.engine = "ml_ensemble_forecaster"
        self.window_size = window_size

    def _get_registry(self, rs: int):
        """
        Returns the raw individual models for the ensemble.

        Args:
            rs (int): Random seed for ensemble reproducibility.

        Returns:
            dict: A dictionary of un-tuned Scikit-learn regressor instances.
        """
        return {
            "rf": RandomForestRegressor(random_state=rs),
            "gbt": GradientBoostingRegressor(random_state=rs),
            "et": ExtraTreesRegressor(random_state=rs),
        }

    def predict(self, X):
        """
        Reconstructs absolute values from predicted deltas.

        The model predicts the change from the previous step. This method
        adds that predicted change back to the 'anchor' (lag_1) to return
        a meaningful physical value.

        Args:
            X (pd.DataFrame): Input features containing the 'lag_1' anchor.

        Returns:
            pd.Series: The reconstructed absolute forecast.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted.")

        # Get deltas from the ensemble via the base wrapper logic
        y_pred_delta = super().predict(X)

        # Final Forecast = Anchor (lag_1) + Predicted_Delta
        return X["lag_1"] + y_pred_delta

    def create_windowed_features(self, df, target_col):
        """
        Generates stationary percentage change lags and raw anchors.

        This method transforms raw time-series data into a supervised learning
        format by creating sliding window lags. It ensures the data
        is stationary to improve the convergence of tree-based models.

        Args:
            df (pd.DataFrame): The input time-series data.
            target_col (str): The name of the column to forecast.

        Returns:
            tuple: (X, y) DataFrames ready for training.
        """
        data = df.copy()

        # Generate Raw Anchor Lag for Delta Reconstruction
        data["lag_1"] = data[target_col].shift(1)

        # Generate Stationary features (Percentage Changes)
        data["target_pct_change"] = data[target_col].pct_change()

        feature_cols = ["lag_1"]

        # Create Lags of the percentage changes
        for i in range(1, self.window_size + 1):
            col_name = f"lag_pct_{i}"
            data[col_name] = data["target_pct_change"].shift(i)
            feature_cols.append(col_name)

        # Add Trend & Exogenous features
        data["trend"] = np.arange(len(data))
        feature_cols.append("trend")

        # Include additional exogenous features from the dataset
        exog_cols = [c for c in df.columns if c != target_col]
        for col in exog_cols:
            if col not in feature_cols:
                feature_cols.append(col)

        # Drop NaNs created by shifts and pct_change
        data = data.dropna()

        X = data[feature_cols]
        y = data[target_col]
        self.feature_names = feature_cols

        return X, y

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the ensemble forecasting pipeline with performance tracking.

        Workflow:
        1. Preprocessing: Converts raw series into windowed stationary features.
        2. Hyperparameter Tuning: Independently tunes each ensemble member
           (RF, GBT, ET) to predict the 'Delta'.
        3. Final Training: Fits the VotingRegressor on the training deltas.
        4. Evaluation: Reconstructs absolute values and calculates accurate
           MAPE, RMSE, and proxy Accuracy metrics.
        5. Contribution Analysis: Calculates individual member performance to
           evaluate ensemble diversity.

        Args:
            payload (dict): Configuration for targeting, splitting, and tuning.
            df (pd.DataFrame, optional): The raw dataset.

        Returns:
            dict: Comprehensive evaluation results including best parameters
                and model contributions.
        """
        target_col = payload.get("target_col")
        rs = payload.get("random_seed", 42)

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            df = self.prepare_ts_data(df, payload, multivariate=True)
            X_full, y_full = self.create_windowed_features(df, target_col)

            train_pct = float(payload.get("split_settings", {}).get("train", 70)) / 100
            split_idx = int(len(X_full) * train_pct)

            X_train, X_test = X_full.iloc[:split_idx], X_full.iloc[split_idx:]
            y_train, y_test = y_full.iloc[:split_idx], y_full.iloc[split_idx:]
            self.feature_names = X_full.columns.tolist()

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            registry = self._get_registry(rs)
            self.ensemble_members = list(registry.keys())
            tuned_estimators = []
            all_best_params = {}

            for name, model_instance in registry.items():
                try:
                    self.model = model_instance
                    self.engine = "tree" if name in ["rf", "et"] else "boost"

                    # Tune against deltas for stationary prediction
                    y_train_tuning = y_train - X_train["lag_1"]

                    tuner = HyperTuner(self, n_trials=payload.get("n_trials", 15), seed=rs)
                    best_params = tuner.tune(X_train, y_train_tuning)

                    self.model.set_params(**best_params)
                    all_best_params[name] = best_params
                    tuned_estimators.append((name, self.model))
                except Exception as e:
                    tuned_estimators.append((name, model_instance))

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            y_train_delta = y_train - X_train["lag_1"]
            self.model = VotingRegressor(estimators=tuned_estimators)
            self.model.fit(X_train, y_train_delta)
            self.is_fitted = True

        # --- EVALUATION & DIAGNOSTICS ---
        y_pred_delta = self.model.predict(X_test)
        y_pred_reconstructed = X_test["lag_1"] + y_pred_delta

        evaluation = self.evaluate(X=X_test, y=y_test)

        # Recalculate metrics for absolute scale interpretability
        y_true_vals = np.asarray(y_test).ravel()
        y_pred_vals = np.asarray(y_pred_reconstructed).ravel()

        mape = mean_absolute_percentage_error(y_true_vals, y_pred_vals)
        rmse = np.sqrt(mean_squared_error(y_true_vals, y_pred_vals))
        accuracy = max(0, 1 - mape)

        evaluation.update(
            {
                "Accuracy": float(round(accuracy, 4)),
                "MAPE": float(round(mape, 4)),
                "RMSE": float(round(rmse, 4)),
                "sample_results": self._generate_ts_table(y_test, y_pred_reconstructed),
            }
        )

        # Contribution Analysis
        model_contributions = {}
        for name, fitted_expert in zip(self.ensemble_members, self.model.estimators_):
            sub_abs = X_test["lag_1"] + fitted_expert.predict(X_test)
            sub_rmse = np.sqrt(mean_squared_error(y_test, sub_abs))
            model_contributions[name] = round(float(sub_rmse), 4)

        evaluation.update(
            {
                "best_params": all_best_params,
                "model_contribution": model_contributions,
                "ensemble_members": self.ensemble_members,
                "task": "regression",
            }
        )

        self.save_model(evaluation)
        return evaluation
