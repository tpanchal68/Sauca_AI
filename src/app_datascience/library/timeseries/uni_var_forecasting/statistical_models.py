# src/app_datascience/library/timeseries/uni_var_forecasting/statistical_models.py
from pmdarima import auto_arima
import pandas as pd
import numpy as np
from src.app_datascience.library.wrappers.base_timeseries_wrapper import BaseTimeSeriesWrapper

# Metadata for the Śauca.AI Engine Registry
metadata = {
    "name": "Auto-ARIMA Forecaster",
    "family": "Statistical Models",
    "require_date_col": True,
    "description": "Automated ARIMA/SARIMA model selection (Univariate).",
}


class StatisticalForecasterWrapper(BaseTimeSeriesWrapper):
    """
    Standardized wrapper for automated statistical time-series forecasting.

    This class leverages the pmdarima library to automatically identify the
    optimal (p, d, q) parameters for ARIMA models and (P, D, Q, m) for
    seasonal models. It serves as a high-precision baseline for
    univariate hardware parametric signals.
    """

    def __init__(self, seasonal=True, m=12):
        """
        Initializes the Auto-ARIMA wrapper.

        Args:
            seasonal (bool): Whether to enable seasonal (SARIMA) components.
                Defaults to True.
            m (int): The period for seasonal components (e.g., 12 for monthly,
                7 for daily). Defaults to 12.
        """
        super().__init__()
        self.engine = "pmdarima_auto_arima"
        self.seasonal = seasonal
        self.m = m

    def _get_registry(self, rs: int):
        """
        Returns the registry containing the core statistical function.

        Args:
            rs (int): Random seed (not directly used by pmdarima but maintained
                for API consistency).

        Returns:
            dict: Mapping of 'auto_arima' to the pmdarima function.
        """
        return {"auto_arima": auto_arima}

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the automated statistical modeling pipeline.

        Workflow:
        1. Preprocessing: Forces a univariate data structure and applies
           time-based splitting to prevent data leakage.
        2. Hyperparameter Search: Uses a stepwise search algorithm to
           efficiently find the model with the lowest AIC/BIC score.
        3. Final Training: Fits the optimal ARIMA/SARIMA model.
        4. Evaluation: Generates forecasts and calculates standard
           regression metrics (RMSE, MAE, R2).

        Args:
            payload (dict): Configuration including 'target_col', 'scaler_type',
                and 'split_settings'.
            df (pd.DataFrame, optional): The raw dataset.

        Returns:
            dict: Evaluation results, execution metrics, and serialized model artifacts.
        """
        target_col = payload.get("target_col", "target")
        rs = payload.get("random_seed", 42)
        scaler_type = payload.get("scaler_type", "standard")
        split_settings = payload.get("split_settings", {"train": 70, "val": 15, "test": 15})

        # Set feature names for consistent SHAP/Audit logging
        self.feature_names = [target_col]

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            if hasattr(self, "set_scaler"):
                self.set_scaler(scaler_type)

            # Force Univariate structure for statistical modeling
            df = self.prepare_ts_data(df, payload, multivariate=False)
            train_df, test_df = self.time_split(df, split_settings)

        # --- PHASE 2: REGISTRY SETUP ---
        with self.timer.record("hyperparameter_tuning"):
            model_func = self._get_registry(rs)["auto_arima"]

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            # Automated stepwise model selection
            self.model = model_func(
                train_df[target_col],
                seasonal=self.seasonal,
                m=self.m,
                stepwise=True,
                suppress_warnings=True,
                error_action="ignore",
            )
            self.is_fitted = True

            # Generate forecast for the test horizon
            forecast = self.predict(test_df)

        # --- EVALUATION ---
        eval_res = self.evaluate(test_df[target_col], forecast)

        print(f">>> Finalizing run for {self.current_job_id}. Saving artifacts...")
        self.save_model(eval_res)

        return eval_res

    def predict(self, X: pd.DataFrame):
        """
        Generates robust forecasts based solely on the requested horizon.

        This method is 'date-blind' to prevent crashes during batch processing
        or complex SHAP evaluations. It uses the length of X to determine
        how many periods into the future to forecast.

        Args:
            X (pd.DataFrame): Input data used only to determine forecast length.

        Returns:
            np.array: The forecasted values.
        """
        if self.model is None:
            raise ValueError("Model not fitted.")

        n_periods = int(len(X))

        # Predict based on number of periods without requiring exogenous X
        y_pred = self.model.predict(n_periods=n_periods)

        return np.asarray(y_pred)
