# src/app_datascience/library/timeseries/multi_var_forecasting/ml_ensemble_vector_forecaster.py

import pandas as pd
import numpy as np
from sklearn.ensemble import VotingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_timeseries_wrapper import BaseTimeSeriesWrapper

# Metadata for the Śauca.AI Engine Registry
metadata = {
    "name": "ML Ensemble Vector Forecaster",
    "family": "Ensemble Learning",
    "description": "Multi-output voting ensemble (RF, XGB, ET) for vectorized delta forecasting.",
}


class MLEnsembleVectorWrapper(BaseTimeSeriesWrapper):
    """
    Standardized wrapper for multi-output ensemble time-series forecasting.

    This class implements a 'Delta-based' forecasting strategy using a voting
    ensemble of tree-based models. It is optimized for hardware
    parametric data, predicting the relative change in multiple sensors
    simultaneously to identify shifts in manufacturing quality.
    """

    def __init__(self, window_size=5):
        """
        Initializes the Ensemble Forecaster.

        Args:
            window_size (int): The number of lag steps (deltas) to use as
                input features. Defaults to 5.
        """
        super().__init__()
        self.window_size = window_size
        self.multivariate = True
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

    def _get_registry(self, rs: int):
        """
        Returns the set of base estimators for the voting ensemble.

        Args:
            rs (int): Random seed for reproducibility.

        Returns:
            dict: Mapping of model keys ('rf', 'gbt', 'et') to initialized
                Scikit-learn/XGBoost regressor objects.
        """
        return {
            "rf": RandomForestRegressor(random_state=rs),
            "gbt": XGBRegressor(random_state=rs, tree_method="hist"),
            "et": ExtraTreesRegressor(random_state=rs),
        }

    def predict(self, X_scaled):
        """
        Generates predictions and transforms them back to the original scale.

        Args:
            X_scaled (np.array): Scaled input feature matrix.

        Returns:
            np.array: Forecasted values in the original units.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        y_pred_scaled = self.model.predict(X_scaled)
        return self.target_scaler.inverse_transform(y_pred_scaled)

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the end-to-end Ensemble training and evaluation pipeline.

        Workflow:
        1. Preprocessing: Generates dynamic temporal features and shifts data
           to create 'Deltas' for all numeric features[cite: 1, 14].
        2. Vectorization: Constructs a multi-output target vector containing
           numeric deltas and categorical OHE states.
        3. Tuning: Iteratively tunes hyperparameters for each ensemble member
           using the HyperTuner.
        4. Ensemble Training: Fits a MultiOutput Voting Regressor.
        5. Error Analysis: Identifies the 'Worst 5' deviations to assist in
           hardware root cause analysis[cite: 1, 14].

        Args:
            payload (dict): Configuration for features, random seeds,
                and tuning parameters.
            df (pd.DataFrame, optional): Raw input dataset.

        Returns:
            dict: Performance metrics (R2, RMSE, MAE), confusion matrix for
                categoricals, and feature importance.
        """
        self._setup_run_directories(payload)
        selected_features = payload.get("features", [])
        rs = payload.get("random_seed", 42)

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            cat_features = df[selected_features].select_dtypes(include=["object", "category"]).columns.tolist()
            num_features = df[selected_features].select_dtypes(include=[np.number]).columns.tolist()

            agg_map = {feat: "mean" for feat in selected_features}
            for feat in cat_features:
                agg_map[feat] = "first"
            payload["agg_map"] = agg_map
            payload["target_col"] = selected_features[0] if selected_features else None

            df = self.prepare_ts_data(df, payload, multivariate=True)
            df, temporal_cols = self._add_dynamic_temporal_features(df)

            df_processed = pd.get_dummies(df[selected_features + temporal_cols], columns=cat_features)
            processed_cols = df_processed.columns.tolist()
            ohe_map = {cat: [c for c in processed_cols if c.startswith(f"{cat}_")] for cat in cat_features}

            anchor_cols, delta_cols = [], []
            for feat in num_features:
                anchor_col = f"{feat}_anchor"
                df_processed[anchor_col] = df_processed[feat].shift(1)
                df_processed[f"{feat}_delta"] = df_processed[feat] - df_processed[anchor_col]
                anchor_cols.append(anchor_col)
                delta_cols.append(f"{feat}_delta")

            feature_cols = anchor_cols.copy()
            for feat in num_features:
                for i in range(1, self.window_size + 1):
                    lag_col = f"{feat}_lag_{i}"
                    df_processed[lag_col] = df_processed[f"{feat}_delta"].shift(i)
                    feature_cols.append(lag_col)

            feature_cols.extend(temporal_cols)
            for dummy_list in ohe_map.values():
                feature_cols.extend(dummy_list)

            df_final = df_processed.dropna()
            valid_dates = df_final.index
            y_cols = delta_cols + [col for sublist in ohe_map.values() for col in sublist]

            X = self.feature_scaler.fit_transform(df_final[feature_cols].values)
            y = self.target_scaler.fit_transform(df_final[y_cols].values)

            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            test_dates = valid_dates[split_idx:]

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            registry = self._get_registry(rs)
            tuned_estimators = []
            all_best_params = {}
            tune_size = min(len(X_train), 1000)
            X_tune, y_tune = X_train[-tune_size:], y_train[-tune_size:]

            for name, model_instance in registry.items():
                self.model = model_instance
                self.engine = "boost" if name == "gbt" else "tree"
                try:
                    tuner = HyperTuner(self, n_trials=10, seed=rs)
                    best_params = tuner.tune(X_tune, y_tune[:, 0])
                    model_instance.set_params(**best_params)
                    all_best_params[name] = best_params
                except Exception as e:
                    all_best_params[name] = {}
                tuned_estimators.append((name, model_instance))

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            ensemble = VotingRegressor(estimators=tuned_estimators)
            self.model = MultiOutputRegressor(ensemble)
            self.model.fit(X_train, y_train)
            self.is_fitted = True

        # --- PHASE 4: EVALUATION ---
        with self.timer.record("evaluation"):
            y_pred_raw = self.predict(X_test)
            y_true_raw = self.target_scaler.inverse_transform(y_test)

            num_count = len(num_features)
            anchors_test = self.feature_scaler.inverse_transform(X_test)[:, :num_count]
            y_pred_abs = anchors_test + y_pred_raw[:, :num_count]
            y_true_abs = anchors_test + y_true_raw[:, :num_count]

            y_t_prim, y_p_prim = y_true_abs[:, 0], y_pred_abs[:, 0]
            r2 = r2_score(y_t_prim, y_p_prim)

            target_metrics = {
                col: float(round(r2_score(y_true_raw[:, i], y_pred_raw[:, i]), 4)) for i, col in enumerate(y_cols)
            }
            recon_results = self._reconstruct_results(
                test_dates, y_true_abs, y_pred_abs, y_true_raw, y_pred_raw, num_features, ohe_map
            )

            errors = np.abs(y_t_prim - y_p_prim)
            worst_indices = np.argsort(errors)[-5:][::-1]
            error_analysis = [
                {
                    "date": recon_results[idx]["Date"],
                    "actual": float(round(y_t_prim[idx], 2)),
                    "pred": float(round(y_p_prim[idx], 2)),
                    "diff": float(round(errors[idx], 2)),
                }
                for idx in worst_indices
            ]

            if ohe_map:
                cat_name = list(ohe_map.keys())[0]
                y_t_cat = [row[f"Actual_{cat_name}"] for row in recon_results]
                y_p_cat = [row[f"Pred_{cat_name}"] for row in recon_results]
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_t_cat, y_p_cat, average="weighted", zero_division=0
                )
                cm = confusion_matrix(y_t_cat, y_p_cat).tolist()
            else:
                precision = recall = f1 = 0
                cm = []

            evaluation = {
                "accuracy": float(round(max(0, r2), 4)),
                "rmse": float(round(np.sqrt(mean_squared_error(y_t_prim, y_p_prim)), 4)),
                "mae": float(round(np.mean(errors), 4)),
                "target_breakdown": target_metrics,
                "error_analysis": error_analysis,
                "Precision": float(round(precision, 4)),
                "Recall": float(round(recall, 4)),
                "F1 Score": float(round(f1, 4)),
                "Confusion Matrix": cm,
                "sample_results": recon_results[:50],
                "best_params": all_best_params,
                "execution_metrics": self.timer.get_report(),
                "feature_importance": self._get_feature_importance(feature_cols),
                "task": "regression",
            }

        self.save_model(evaluation)
        return evaluation

    def _reconstruct_results(self, dates, y_true_abs, y_pred_abs, y_true_raw, y_pred_raw, num_features, ohe_map):
        """
        Utility to map scaled vectorized deltas back to absolute values and labels.
        """
        results = []
        for i in range(len(y_true_abs)):
            raw_idx = dates[i]
            try:
                if isinstance(raw_idx, (int, float, np.integer)) and raw_idx > 30000:
                    date_str = pd.to_datetime(raw_idx, unit="D", origin="1899-12-30").strftime("%Y-%m-%d %H:%M")
                elif hasattr(raw_idx, "strftime"):
                    date_str = raw_idx.strftime("%Y-%m-%d %H:%M")
                else:
                    date_str = str(raw_idx)
            except:
                date_str = str(raw_idx)

            row = {"Date": date_str}
            for j, feat in enumerate(num_features):
                row[f"Actual_{feat}"] = round(float(y_true_abs[i, j]), 4)
                row[f"Pred_{feat}"] = round(float(y_pred_abs[i, j]), 4)

            curr_idx = len(num_features)
            for cat, dummy_cols in ohe_map.items():
                indices = list(range(curr_idx, curr_idx + len(dummy_cols)))
                row[f"Actual_{cat}"] = dummy_cols[np.argmax(y_true_raw[i, indices])].replace(f"{cat}_", "")
                row[f"Pred_{cat}"] = dummy_cols[np.argmax(y_pred_raw[i, indices])].replace(f"{cat}_", "")
                curr_idx += len(dummy_cols)
            results.append(row)
        return results

    def _add_dynamic_temporal_features(self, df):
        """Encodes cyclical time features (hour sine/cosine) for the model."""
        if not isinstance(df.index, pd.DatetimeIndex):
            return df, []
        t_df, cols = df.copy(), []
        if df.index.hour.nunique() > 1:
            t_df["h_sin"], t_df["h_cos"] = np.sin(2 * np.pi * df.index.hour / 24), np.cos(
                2 * np.pi * df.index.hour / 24
            )
            cols += ["h_sin", "h_cos"]
        return t_df, cols

    def _get_feature_importance(self, feature_names):
        """Averages Gini/Gain importance across all ensemble members for the primary target."""
        try:
            voting_ensemble = self.model.estimators_[0]
            all_importances = []
            for name, est in voting_ensemble.named_estimators_.items():
                if hasattr(est, "feature_importances_"):
                    all_importances.append(est.feature_importances_)
                elif hasattr(est, "get_score"):
                    scores = est.get_score(importance_type="gain")
                    imp = [scores.get(f"f{i}", 0) for i in range(len(feature_names))]
                    all_importances.append(imp)

            if not all_importances:
                return {}
            avg_importance = np.mean(all_importances, axis=0)
            importance_dict = dict(zip(feature_names, avg_importance.tolist()))
            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:15])
        except Exception as e:
            print(f"Importance extraction failed: {e}")
            return {}
