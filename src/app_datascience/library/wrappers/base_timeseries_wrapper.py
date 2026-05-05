# src/app_datascience/library/wrappers/base_timeseries_wrapper.py
import pandas as pd
import numpy as np
import re
from typing import List, Dict

from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

from .base_wrapper import BaseDSWrapper
from src.app_datascience.library.utilities.datetime_convert_util import DateTimeTransformer
from ..diagnostics.explainability.model_explainer import ModelExplainer
from ..diagnostics.performance.model_auditor import ModelAuditor


class BaseTimeSeriesWrapper(BaseDSWrapper):
    """
    Abstract blueprint for Time Series models within Śauca.AI.

    Provides specialized logic for temporal data preparation, automated
    timestamp aggregation, and unified evaluation across statistical and
    machine learning engines.
    """

    def __init__(self):
        """
        Initializes the Time Series wrapper with temporal task settings.
        """
        super().__init__()
        self.task = "timeseries"
        self.category = "TIME SERIES"  # CRUCIAL: Triggers the new HyperTuner logic
        self.dt_transformer = DateTimeTransformer()

    def prepare_ts_data(self, df: pd.DataFrame, payload: dict, multivariate: bool = False) -> pd.DataFrame:
        """
        Standardizes time series data preparation and resolves duplicate timestamps.

        Includes dynamic date conversion (e.g., 1964 -> 1964-01-01) and type-aware
        aggregation for overlapping manufacturing logs.

        Args:
            df (pd.DataFrame): The raw input dataset.
            payload (dict): Configuration containing date_col, target_col, and agg_map.
            multivariate (bool): Whether to include exogenous features in the output.

        Returns:
            pd.DataFrame: A date-indexed dataframe sorted chronologically.
        """
        # Initialize centralized paths from BaseDSWrapper
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        date_col = payload.get("date_col")
        target_col = payload.get("target_col")
        features = payload.get("features", [])
        features = [x for x in features if x != date_col]
        features = [x for x in features if x != target_col]

        # 1. SMART FILTERING
        print("multivariate: {}".format(multivariate))
        active_features = features if multivariate else []
        df = df[[date_col, target_col] + active_features].copy()
        # print("df.head(): \n", df.head())
        print("df.shape: ", df.shape)
        if isinstance(df, pd.DataFrame):
            print("df is a DataFrame!")
        else:
            print("df is a numpy array!")

        # print("df[date_col].unique().tolist(): {}".format(df[date_col].unique().tolist()))

        # 2. DYNAMIC DATE CONVERSION (Handles 1964 -> 1964-01-01)
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            sample = str(df[date_col].dropna().iloc[0]) if not df[date_col].empty else ""
            if re.match(r"^\d{4}$", sample):
                df[date_col] = pd.to_datetime(df[date_col].astype(str), format="%Y")
            else:
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce", infer_datetime_format=True)

        # print("df[date_col].unique().tolist(): {}".format(df[date_col].unique().tolist()))
        # 3. AGGREGATION BRAIN (Fixes the "Duplicate Timestamp" issue)
        if df[date_col].duplicated().any():
            # Use the agg_map from payload if provided, otherwise build one dynamically
            payload_agg_map = payload.get("agg_map")

            if payload_agg_map:
                agg_map = payload_agg_map
            else:
                # DYNAMIC TYPE-AWARE AGGREGATION
                agg_map = {target_col: "sum"}
                for feat in active_features:
                    if feat in df.columns:
                        # Check if the column is numeric (float or int)
                        if pd.api.types.is_numeric_dtype(df[feat]):
                            agg_map[feat] = "mean"
                        else:
                            # For strings/categories, 'mean' crashes. Use 'first' instead.
                            agg_map[feat] = "first"

            # Collapse the rows into unique time steps
            df = df.groupby(date_col).agg(agg_map).reset_index()

        # 4. Final Prep
        df = df.sort_values(by=date_col)
        df = df.set_index(date_col, drop=True)
        return df

    def time_split(self, df: pd.DataFrame, split_settings: dict):
        """
        Performs a chronological train/test split to prevent temporal leakage.
        """
        train_pct = float(split_settings.get("train", 70)) / 100
        split_idx = int(len(df) * train_pct)
        return df.iloc[:split_idx], df.iloc[split_idx:]

    def evaluate(self, X: pd.DataFrame, y: pd.Series = None) -> dict:
        """
        Generalized evaluation supporting both ARIMA and ML Ensemble engines.

        Calculates MAPE, RMSE, and an approximate AIC for non-statistical models
        to ensure consistency across the Śauca.AI dashboard[cite: 1, 15].

        Args:
            X (pd.DataFrame or pd.Series): Features for ML or Ground Truth for ARIMA.
            y (pd.Series, optional): Ground Truth for ML or Predictions for ARIMA.

        Returns:
            dict: Performance metrics, residual plots, and explainability data[cite: 14, 15].
        """
        # Defensive check for model_type or engine
        m_type = getattr(self, "model_type", "")
        engine = getattr(self, "engine", "")

        # 1. Distinguish between Statistical (ARIMA) and ML (Ensemble)
        if m_type == "Arima" or engine == "statsmodels" or isinstance(X, pd.Series):
            # ARIMA / Statsmodels Case
            y_true = X
            y_pred = y
            # Create dummy features for the Auditor/SHAP since ARIMA has no X matrix
            X_eval = pd.DataFrame({"time_index": np.arange(len(y_true))}, index=getattr(y_true, "index", None))
        else:
            # ML Ensemble Case (X is DataFrame of features, y is Truth)
            X_eval = X
            y_true = y
            # Ensure we have predictions
            y_pred = self.predict(X_eval)

        # 2. Standardize y_true as a Series for the rest of the method
        if not isinstance(y_true, pd.Series):
            y_true = pd.Series(y_true, index=getattr(X_eval, "index", range(len(y_true))))

        y_true_vals = np.asarray(y_true).ravel()
        y_pred_vals = np.asarray(y_pred).ravel()

        # 3. Initialize Unified Structure (Strictly matching your requested mapping)
        results = {
            "status": "Success",
            "engine": engine,
            "model_type": self.model.__class__.__name__,
            "model_name": getattr(self, "model_name", "Unknown"),
            "task": self.task,
            "category": "TIME SERIES",
            "ensemble_members": getattr(self, "ensemble_members", []),
            "audit_plots": {},
        }

        # 4. Performance Metrics
        mape = mean_absolute_percentage_error(y_true_vals, y_pred_vals)
        mse = mean_squared_error(y_true_vals, y_pred_vals)
        rmse = np.sqrt(mse)
        ui_accuracy = max(0, 1 - mape)

        # 4.1 AIC/BIC Logic (Native vs. Calculated)
        aic_val = getattr(self.model, "aic", None)
        if callable(aic_val):
            aic_score = aic_val()
        elif aic_val is not None:
            aic_score = aic_val
        else:
            # Manually calculate Approximate AIC for Ensembles
            # Formula: n * log(MSE) + 2k (k = number of features)
            n = len(y_true_vals)
            k = X_eval.shape[1]
            if mse > 0:
                aic_score = n * np.log(mse) + 2 * k
            else:
                aic_score = "N/A"

        results.update(
            {
                "Accuracy": float(round(ui_accuracy, 4)),
                "MAPE": float(round(mape, 4)),
                "RMSE": float(round(rmse, 4)),
                "AIC": float(round(aic_score, 2)) if isinstance(aic_score, (int, float, np.float64)) else "N/A",
                "r2": float(round(ui_accuracy, 4)),
                "mae": float(round(mape, 4)),
                "rmse": float(round(rmse, 4)),
            }
        )

        # 5. Diagnostics (Nested in audit_plots)
        auditor = ModelAuditor(self)
        try:
            results["audit_plots"]["residuals"] = auditor.check_residuals(X_eval, y_true_vals)
        except Exception as e:
            print(f"Auditor Error: {e}")
            results["audit_plots"]["residuals"] = None

        # 6. Explainability
        try:
            explainer = ModelExplainer(model_wrapper=self)
            exp_data = explainer.explain_global(X_eval)
            results["explanation_plot"] = exp_data.get("plot", "")
            results["feature_importance"] = self._process_importance(exp_data)
        except Exception as e:
            print(f"SHAP Error: {e}")
            results["explanation_plot"] = None

        # 7. Final Snapshot
        results["sample_results"] = self._generate_ts_table(y_true, y_pred_vals)
        results["execution_metrics"] = self.timer.get_report()

        return results

    def _generate_ts_table(self, y_true: pd.Series, y_pred: np.array) -> str:
        """
        Generates a formatted HTML table for the UI with formatted currency/units.
        """
        # Create the DataFrame
        snapshot_df = pd.DataFrame(
            {"Actual": np.asarray(y_true).ravel(), "Forecast": np.asarray(y_pred).ravel()}, index=y_true.index
        ).tail(10)

        # 1. Format the Index (if it's datetime, show just the year/date)
        if pd.api.types.is_datetime64_any_dtype(snapshot_df.index):
            snapshot_df.index = snapshot_df.index.strftime("%Y-%m-%d")

        # 2. Return HTML with numeric formatting (Commas, 0 decimal places)
        return snapshot_df.to_html(
            classes="table table-dark table-sm table-hover table-borderless text-white small",
            border=0,
            justify="left",
            formatters={"Actual": lambda x: f"{x:,.0f}", "Forecast": lambda x: f"{x:,.0f}"},
        )
