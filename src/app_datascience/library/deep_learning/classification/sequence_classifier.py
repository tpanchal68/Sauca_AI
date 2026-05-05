"""
Sequence Classification Engine (LSTM/GRU)

This module implements recurrent architectures for categorical sequence 
classification. It is optimized for hardware logging data where time-series 
patterns or sequential test events determine the final outcome.

Key Features:
- LSTM and GRU architecture support via TensorFlow/Keras.
- Automatic 3D data reshaping for sequence processing.
- Integrated SHAP explanations for deep learning transparency.
- Automated hyperparameter tuning for layer units and dropout rates.
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Input
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from src.app_datascience.library.wrappers.base_dl_wrapper import BaseDeepLearningWrapper
from src.app_datascience.library.utilities.hyper_tuner import HyperTuner

metadata = {
    "name": "Sequence Classifier (LSTM/GRU)",
    "family": "Deep Learning",
    "description": "Recurrent neural networks for categorical sequence classification.",
}


class SequenceModelWrapper(BaseDeepLearningWrapper):
    """
    Wrapper for TensorFlow-based sequence models, handling data prep, 
    tuning, and standardized evaluation.
    """

    def __init__(self):
        """Initializes the sequence classifier with classification tasks and label encoding."""
        super().__init__()
        self.task = "classification"
        self.engine = "tensorflow_sequence"
        self.label_encoder = LabelEncoder()

    def _get_registry(self, payload: dict):
        """
        Defines the available RNN architectures (LSTM and GRU).

        Args:
            payload (dict): Payload containing architecture parameters like units and dropout.

        Returns:
            dict: A registry of compiled Keras Sequential models.
        """
        params = payload.get("params", {})
        input_shape = params.get("input_shape", (1, 1))
        num_classes = params.get("num_classes", 2)

        registry = {
            "lstm": Sequential([
                Input(shape=input_shape),
                LSTM(params.get("units_l1", 64), return_sequences=True),
                Dropout(params.get("dropout", 0.2)),
                LSTM(params.get("units_l2", 32)),
                Dense(num_classes, activation="softmax"),
            ]),
            "gru": Sequential([
                Input(shape=input_shape),
                GRU(params.get("units_l1", 64), return_sequences=True),
                Dropout(params.get("dropout", 0.2)),
                GRU(params.get("units_l2", 32)),
                Dense(num_classes, activation="softmax"),
            ]),
        }
        return registry

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Executes the full DL pipeline: Scaling, 3D reshaping, tuning, and training.

        Args:
            payload (dict): Configuration for the run including split settings and features.
            df (pd.DataFrame, optional): The input dataset.

        Returns:
            dict: Results from the registry logic execution.
        """
        # Data Preparation and Encoding
        X, y = self.prepare_model_data(df, payload.get("target_col"), payload.get("features", []))
        y_encoded = self.label_encoder.fit_transform(y)
        num_classes = len(self.label_encoder.classes_)

        # Partitioning and Scaling
        X_train, X_val, X_test, y_train, y_val, y_test = self.partition_data(
            X, pd.Series(y_encoded), payload.get("split_settings"), payload.get("random_seed", 42)
        )
        self.scaler = self.get_scaler(payload.get("scaler_type", "standard"))
        X_train_s, X_val_s, X_test_s = self.apply_scaling(X_train, X_val, X_test)

        # Safe 3D Reshaping: Required for LSTM/GRU input (Samples, TimeSteps, Features)
        n_features = X_train_s.shape[1]

        def to_3d(data):
            arr = data.values if hasattr(data, "values") else data
            return arr.reshape((-1, 1, n_features))

        X_train_3d = to_3d(X_train_s)
        X_test_3d = to_3d(X_test_s)
        y_train_oh = to_categorical(y_train, num_classes=num_classes)
        y_test_oh = to_categorical(y_test, num_classes=num_classes)

        # Update payload for the internal Keras fit
        payload.update({"X_train": X_train_3d, "y_train": y_train_oh, "X_test": X_test_3d, "y_test": y_test_oh})
        payload.setdefault("params", {}).update({
            "architecture": payload.get("architecture", "lstm"),
            "input_shape": (1, n_features),
            "num_classes": num_classes,
        })

        # Hyperparameter Tuning using Optuna-based HyperTuner
        try:
            tuner = HyperTuner(self, n_trials=payload.get("n_trials", 20))
            best_params = tuner.tune(X_train_3d, y_train_oh)
            payload["params"].update(best_params)
        except Exception as e:
            print(f"Tuning failed: {e}")

        return self.run_registry_logic(payload, self._get_registry)

    def evaluate(self, X_test, y_test):
        """
        Performs high-fidelity evaluation including standardized metrics and audit plots.

        Syncs with the Base Wrapper to provide SHAP explanations and confusion matrices 
        for model auditing.
        """
        # Generate Predictions
        y_prob = self.model.predict(X_test) if not isinstance(self.model, dict) else self.predict(X_test)
        y_pred = np.argmax(y_prob, axis=1)
        y_true = np.argmax(y_test, axis=1) if len(y_test.shape) > 1 else y_test

        # Trigger Base Evaluate (SHAP and ModelAuditor)
        base_results = super().evaluate(X_test, pd.Series(y_true))

        # Standard Metric Refinement
        base_results.update({
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        })

        return base_results
    