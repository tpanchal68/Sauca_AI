# src/app_datascience/library/timeseries/multi_var_forecasting/lstm_vector_forecaster.py

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from src.app_datascience.library.wrappers.base_timeseries_wrapper import BaseTimeSeriesWrapper
from src.app_datascience.library.utilities.hyper_tuner import HyperTuner

# Metadata for the Śauca.AI engine registry
metadata = {
    "name": "LSTM Vector Forecaster",
    "family": "Deep Learning",
    "description": "Tuned Multivariate LSTM for Delta-based vector prediction with Gradient Sensitivity importance.",
}


class LSTMVectorWrapper(BaseTimeSeriesWrapper):
    """
    Standardized wrapper for LSTM/GRU-based multivariate time series forecasting.

    This class provides a unified interface for recurrent architectures that
    capture long-term temporal dependencies. By predicting
    'deltas' (relative changes), the model remains robust against signal drift
    in semiconductor manufacturing environments.
    """

    def __init__(self, window_size=10):
        """
        Initializes the LSTM/GRU forecaster.

        Args:
            window_size (int): The historical lookback window for each
                sequential sample. Defaults to 10.
        """
        super().__init__()
        self.window_size = window_size
        self.scaler = StandardScaler()
        self.engine = "tensorflow_sequence"
        self.task = "regression"
        self.is_fitted = False
        self.n_features = 0
        self.last_X_test = None

    def _get_registry(self, payload: dict = None):
        """
        Constructs the recurrent architecture registry.

        This method dynamically builds LSTM or GRU models based on
        hyperparameter choices, supporting stacked layers and dropout for
        regularization.

        Args:
            payload (dict, optional): Contains architectural parameters like
                'units_l1', 'units_l2', and 'dropout'.

        Returns:
            dict: Mapping of 'lstm' and 'gru' keys to their respective
                compiled Keras models.
        """
        params = payload.get("params", {}) if payload else {}
        n_out = params.get("num_classes", self.n_features)
        input_shape = (self.window_size, self.n_features)

        def build_model(layer_type):
            return Sequential(
                [
                    Input(shape=input_shape),
                    layer_type(params.get("units_l1", 32), return_sequences=True),
                    Dropout(params.get("dropout", 0.1)),
                    layer_type(params.get("units_l2", 16)),
                    Dense(n_out),
                ]
            )

        return {"lstm": build_model(LSTM), "gru": build_model(GRU)}

    def _get_feature_importance(self, feature_names):
        """
        Calculates feature importance via Gradient Sensitivity.

        By computing the gradient of the prediction output with respect
        to the input tensor, this method identifies which hardware parameters
        (e.g., voltage, temperature) are the primary drivers of the
        forecasted trend.

        Args:
            feature_names (list): Labels for the input features.

        Returns:
            dict: Top 15 features ranked by mean absolute gradient.
        """
        try:
            if self.last_X_test is None or not self.is_fitted:
                return {}

            X_sample = tf.convert_to_tensor(self.last_X_test[:100], dtype=tf.float32)

            with tf.GradientTape() as tape:
                tape.watch(X_sample)
                preds = self.model(X_sample)
                primary_target_preds = preds[:, 0]

            grads = tape.gradient(primary_target_preds, X_sample)
            abs_grads = tf.abs(grads)
            importance_vals = tf.reduce_mean(abs_grads, axis=[0, 1]).numpy()
            importance_dict = dict(zip(feature_names, importance_vals.tolist()))

            return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:15])
        except Exception as e:
            print(f"Importance extraction failed: {e}")
            return {}

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the end-to-end recurrent forecasting pipeline.

        Workflow:
        1. Preprocessing: Generates Delta-sequences and applies scaling.
        2. Hyperparameter Tuning: Identifies the optimal architecture (LSTM vs GRU)
           and hidden unit counts.
        3. Final Training: Trains the selected architecture with EarlyStopping.
        4. Evaluation & Reconstruction: Reverts Delta-predictions to absolute
           values for yield-tracking dashboards.

        Args:
            payload (dict): Configuration including 'n_trials' for tuning
                and feature selection.
            df (pd.DataFrame, optional): Raw dataset.

        Returns:
            dict: Comprehensive evaluation metrics, feature importance,
                and reconstructed absolute forecasts.
        """
        self._setup_run_directories(payload)
        selected_features = payload.get("features", [])

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            num_features = df[selected_features].select_dtypes(include=[np.number]).columns.tolist()
            cat_features = df[selected_features].select_dtypes(include=["object", "category"]).columns.tolist()

            df_abs = pd.get_dummies(df[selected_features], columns=cat_features)
            processed_cols = df_abs.columns.tolist()
            ohe_map = {cat: [c for c in processed_cols if c.startswith(f"{cat}_")] for cat in cat_features}

            df_delta = df_abs[num_features].diff().dropna()
            df_ohe = df_abs.iloc[1:].drop(columns=num_features)

            target_cols = [f"{f}_delta" for f in num_features] + df_ohe.columns.tolist()
            self.n_features = len(target_cols)

            scaled_values = self.scaler.fit_transform(np.hstack([df_delta.values, df_ohe.values]))

            num_samples = len(scaled_values) - self.window_size
            X = np.array([scaled_values[i : i + self.window_size] for i in range(num_samples)])
            y = scaled_values[self.window_size :]

            split = int(len(X) * 0.8)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]
            test_dates = df_delta.index[self.window_size + split :]

            self.last_X_test = X_test

        # --- PHASE 2: TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            tf.keras.backend.clear_session()
            tuner = HyperTuner(self, n_trials=payload.get("n_trials", 5))
            best_params = tuner.tune(X_train, y_train)

            final_params = {
                "params": {**best_params, "num_classes": self.n_features, "lr": best_params.get("lr", 0.001)}
            }
            arch_choice = best_params.get("architecture", "gru")

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            tf.keras.backend.clear_session()
            self.model = self._get_registry(final_params)[arch_choice]
            self.model.compile(optimizer=Adam(learning_rate=final_params["params"]["lr"]), loss="mse")

            es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
            self.model.fit(
                X_train, y_train, validation_split=0.1, epochs=100, batch_size=128, callbacks=[es], verbose=0
            )
            self.is_fitted = True

        # --- PHASE 4: EVALUATION ---
        with self.timer.record("evaluation"):
            y_pred_scaled = self.model.predict(X_test, batch_size=256)
            y_pred_raw = self.scaler.inverse_transform(y_pred_scaled)
            y_true_raw = self.scaler.inverse_transform(y_test)

            num_dim = len(num_features)
            anchors = df_abs.loc[test_dates].shift(1).fillna(method="bfill")[num_features].values
            y_pred_abs = anchors + y_pred_raw[:, :num_dim]
            y_true_abs = anchors + y_true_raw[:, :num_dim]

            recon_results = self._reconstruct_results(
                test_dates, y_true_abs, y_pred_abs, y_true_raw, y_pred_raw, num_features, ohe_map
            )

            r2_val = r2_score(y_true_abs[:, 0], y_pred_abs[:, 0])
            evaluation = {
                "accuracy": float(round(max(0, r2_val), 4)),
                "rmse": float(round(np.sqrt(mean_squared_error(y_true_abs[:, 0], y_pred_abs[:, 0])), 4)),
                "sample_results": recon_results[:50],
                "feature_importance": self._get_feature_importance(target_cols),
                "best_params": best_params,
                "execution_metrics": self.timer.get_report(),
                "task": "regression",
            }

        self.save_model(evaluation)
        return evaluation

    def _reconstruct_results(self, dates, y_true_abs, y_pred_abs, y_true_raw, y_pred_raw, num_features, ohe_map):
        """
        Maps scaled delta predictions back to human-readable absolute values.

        This utility handles the complex task of reversing the differencing (deltas)
        and One-Hot Encoding (OHE) applied during preprocessing[cite: 13, 14]. It
        ensures that time-series indices—whether timestamps or Excel-style
        integers—are formatted correctly for manufacturing yield reports.

        Args:
            dates (Index): The temporal index (dates/IDs) for the test samples.
            y_true_abs (np.array): Actual absolute values for numeric features.
            y_pred_abs (np.array): Predicted absolute values for numeric features.
            y_true_raw (np.array): Scaled/encoded actual values for all features.
            y_pred_raw (np.array): Scaled/encoded predicted values for all features.
            num_features (list): Names of the numerical columns.
            ohe_map (dict): Mapping of categorical features to their OHE columns.

        Returns:
            list: A list of dictionaries, each representing a readable forecast row.
        """
        results = []
        for i in range(len(y_true_abs)):
            raw_idx = dates[i]
            # Handle various date formats, including Excel-style float dates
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

            # Reconstruct Numeric Comparisons
            for j, feat in enumerate(num_features):
                row[f"Actual_{feat}"] = round(float(y_true_abs[i, j]), 4)
                row[f"Pred_{feat}"] = round(float(y_pred_abs[i, j]), 4)

            # Reconstruct Categorical Classifications from OHE Vectors
            curr_idx = len(num_features)
            for cat, dummy_cols in ohe_map.items():
                indices = list(range(curr_idx, curr_idx + len(dummy_cols)))
                # Extract the highest-probability class from the OHE vector
                row[f"Actual_{cat}"] = dummy_cols[np.argmax(y_true_raw[i, indices])].replace(f"{cat}_", "")
                row[f"Pred_{cat}"] = dummy_cols[np.argmax(y_pred_raw[i, indices])].replace(f"{cat}_", "")
                curr_idx += len(dummy_cols)

            results.append(row)
        return results
