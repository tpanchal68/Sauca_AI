# src/app_datascience/library/wrappers/base_wrapper.py
import base64
import datetime
import json
import string
import uuid
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import joblib
import os

from flask import current_app
from scipy import stats
from sklearn.base import is_classifier, is_regressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from src import db

# Import refactored diagnostics and shared visual utilities
from src.app_datascience.library.diagnostics.explainability.model_explainer import ModelExplainer
from src.app_datascience.library.diagnostics.performance.model_auditor import ModelAuditor
from src.app_datascience.library.utilities.task_timer import TaskTimer
from src.db_crud.analysis_crud import save_global_analysis, save_inference_batch
from src.models import ModelRunRecord


class BaseDSWrapper(ABC):
    """
    The universal interface for the Śauca.AI Expert Workbench[cite: 1, 15].

    Centralizes prediction, evaluation, and persistence logic across all
    supported machine learning tasks (Regression, Classification, Anomaly
    Detection, and Clustering)[cite: 15].
    """

    def __init__(self):
        """
        Initializes core attributes, TaskTimer for performance tracking, and
        sets up the central model export directory[cite: 15].
        """
        self.model = None
        self.is_fitted = False
        self.feature_names = []
        self.task = "unknown"
        self.engine = "generic"
        self.scaler = None
        self.ensemble_members = []
        self.model_name = "Generic Wrapper"
        self.execution_metrics = {}
        self.timer = TaskTimer()
        self.models_dir = current_app.config.get("MODELS_DIR", "src/exports/models")

        # New central path placeholders
        self.current_job_id = None
        self.model_run_id = None
        self.run_dir = None
        self.log_dir = None
        self.tb_dir = None

    def _setup_run_directories(self, payload: dict):
        """
        Standardizes the directory structure and handles versioning logic[cite: 15].

        Eliminates external registry.json dependency by using the database to
        calculate version numbers based on the current job_id[cite: 15].

        Args:
            payload (dict): Configuration containing the job_id[cite: 15].
        """
        # 1. Identify the Job and Group
        self.current_job_id = payload.get("job_id", "adhoc_run")
        # For 'Modify & Re-run', the group_id stays tied to the original data job
        self.group_id = self.current_job_id

        # 2. Determine Versioning via Database
        # Count existing entries to find the next version number
        existing_runs_count = ModelRunRecord.query.filter_by(group_id=self.group_id).count()
        self.current_version = existing_runs_count + 1

        # 3. Generate Unique Model Run ID
        # Format: engine_timestamp_v{version}
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_run_id = f"{self.engine}_{timestamp}_v{self.current_version}"

        # 4. Initialize Physical Structure (using 'src' as project root)
        # Structure: src/exports/models/{job_id}/{model_run_id}/
        self.run_dir = os.path.join(self.models_dir, self.current_job_id, self.model_run_id)
        os.makedirs(self.run_dir, exist_ok=True)

        # Storage pointer to be saved in DB
        self.storage_path = self.run_dir

        # 5. Initialize Sub-directories
        self.log_dir = os.path.join(self.run_dir, "logs")
        self.tb_dir = os.path.join(self.run_dir, "tb_data")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.tb_dir, exist_ok=True)

        print(f">>> Experiment Version {self.current_version} initialized at: {self.run_dir}")

    @abstractmethod
    def run(self, payload: dict) -> dict:
        """Abstract entry point for executing the model pipeline[cite: 15]."""
        pass

    def load_data(self, path: str) -> pd.DataFrame:
        """Loads data from a pointer. Supports CSV and Parquet."""
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        return pd.read_csv(path)

    def partition_data(self, X, y, split_settings, seed=42):
        """
        Splits data into Train, Validation, and Test sets based on provided
        percentages while ensuring reproducibility via seed[cite: 15].
        """
        self.split_settings = split_settings

        train_pct = split_settings.get("train", 70) / 100.0
        val_pct = split_settings.get("val", 15) / 100.0
        test_pct = split_settings.get("test", 15) / 100.0

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=train_pct, random_state=seed)

        if val_pct > 0:
            relative_val_pct = val_pct / (val_pct + test_pct)
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, train_size=relative_val_pct, random_state=seed
            )
        else:
            X_val, y_val = None, None
            X_test, y_test = X_temp, y_temp

        return X_train, X_val, X_test, y_train, y_val, y_test

    def get_scaler(self, scaler_type: str):
        """Standardized scaler factory."""
        if scaler_type == "minmax":
            return MinMaxScaler()
        elif scaler_type == "standard":
            return StandardScaler()
        elif scaler_type == "robust":
            return RobustScaler()
        return None

    def apply_scaling(self, X_train, X_val=None, X_test=None):
        """
        Fits the scaler on training data ONLY to prevent data leakage
        and transforms validation/test sets[cite: 15].
        """
        if self.scaler is None:
            return X_train, X_val, X_test

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val) if X_val is not None else None
        X_test_scaled = self.scaler.transform(X_test) if X_test is not None else None

        return X_train_scaled, X_val_scaled, X_test_scaled

    def prepare_model_data(self, df, target_col, selected_features):
        """
        Uses DSGateway to group columns and perform automated one-hot encoding
        on categorical features while preserving numeric precision[cite: 15].
        """

        from src.app_datascience.services.gateway import DSGateway

        gateway = DSGateway()

        X = df[selected_features].copy()
        y = df[target_col].copy() if target_col else None
        groups = gateway.analyze_and_group_columns(X)

        X_numeric = X[groups["numerical"]].copy()
        X_categorical = (
            pd.get_dummies(X[groups["categorical"]], drop_first=True) if groups["categorical"] else pd.DataFrame()
        )

        X_final = pd.concat([X_numeric, X_categorical], axis=1)
        self.feature_names = X_final.columns.tolist()

        return X_final, y

    def predict(self, X: pd.DataFrame):
        """
        Executes inference with support for single models and multi-model
        consensus for anomaly and clustering families[cite: 15].

        Includes automated scaling detection based on feature magnitude[cite: 15].
        """
        print("Base wrapper predict...")
        if not self.model or not self.is_fitted:
            raise ValueError("Model not fitted.")

        # 1. Scaling logic
        first_val = abs(X.iloc[0, 0]) if isinstance(X, pd.DataFrame) else abs(X[0, 0])
        X_input = self.scaler.transform(X) if (self.scaler and first_val > 10) else X

        # 2. Ensemble logic
        if hasattr(self, "expert_registry") and self.expert_registry:
            all_preds = []
            for name, exp in self.expert_registry.items():
                if hasattr(exp, "predict"):
                    all_preds.append(exp.predict(X_input))
                elif hasattr(exp, "labels_"):
                    all_preds.append(exp.labels_)

            preds = np.array(all_preds)  # Shape: (n_models, n_samples)

            # --- TASK SPECIFIC CONSENSUS ---
            if self.engine == "anomaly_family":
                # Anomaly: Sum and check sign (-1 is anomaly)
                return np.where(preds.sum(axis=0) < 0, -1, 1)
            else:
                # Clustering: Use the Mode (most frequent cluster ID)
                # This picks the cluster label the majority of models agree on
                mode_result, _ = stats.mode(preds, axis=0, keepdims=True)
                return mode_result.ravel()

        # 3. Standard fallback
        if not hasattr(self.model, "predict"):
            return self.model.labels_
        return self.model.predict(X_input)

    def evaluate(self, X: pd.DataFrame, y: pd.Series = None) -> dict:
        """
        Universal performance reporting and diagnostic generation[cite: 15].

        Calculates metrics (R2, Accuracy, F1, Silhouette) based on task type
        and triggers ModelAuditor for visual performance validation[cite: 15].
        """
        if not self.model or not self.is_fitted:
            return {"status": "Error", "message": "Model not fitted"}

        print("self.task: {}".format(self.task))
        # 1. Task Detection (Preserve specific overrides)
        is_anomaly_engine = getattr(self, "engine", "") in ["ae_standard", "anomaly_family"]

        if self.task in ["anomaly", "anomaly_detection"] or is_anomaly_engine:
            self.task = "anomaly"
        elif self.task not in ["clustering", "unsupervised"]:
            if is_classifier(self.model):
                self.task = "classification"
            elif is_regressor(self.model):
                self.task = "regression"

        # --- 2. SEQUENCE DATA & PROXY MANAGEMENT ---
        # Detect 3D Deep Learning data
        is_sequence = isinstance(X, np.ndarray) and X.ndim == 3
        X_orig = X
        # Create 2D diagnostic view for SHAP/UI
        X_diagnostic = X.reshape(X.shape[0], -1) if is_sequence else X
        X_eval = (
            pd.DataFrame(X_diagnostic, columns=self.feature_names)
            if isinstance(X_diagnostic, np.ndarray)
            else X_diagnostic.copy()
        )

        # Initial prediction for scoring logic
        y_pred = self.predict(X_orig)
        y_pred_flat = None

        # PREDICTION PROXY: Solves 'dict' object has no attribute 'predict' in SHAP
        class PredictProxy:
            def __init__(self, wrapper, is_seq):
                self.wrapper = wrapper
                self.is_seq = is_seq
                # SHAP explainer looks for model.predict; we point it here
                self.model = self
                # Attributes required by Auditor and Explainer metadata
                self.feature_names = getattr(wrapper, "feature_names", [])
                self.task = getattr(wrapper, "task", "unknown")
                self.engine = getattr(wrapper, "engine", "unknown")

            def predict(self, X_in):
                # Reshape 2D diagnostic data back to 3D for sequence models
                if self.is_seq and isinstance(X_in, (np.ndarray, pd.DataFrame)) and np.ndim(X_in) == 2:
                    X_final = np.array(X_in).reshape(X_in.shape[0], 1, -1)
                else:
                    X_final = X_in

                p = self.wrapper.predict(X_final)
                # Flatten multi-output (Samples, 6) to (Samples,) for metrics/residuals
                if hasattr(p, "shape") and len(p.shape) > 1:
                    return p[:, 0] if p.shape[1] > 1 else p.flatten()
                return np.array(p).flatten()

        proxy_wrapper = PredictProxy(self, is_sequence)
        auditor = ModelAuditor(proxy_wrapper)
        # --------------------------------------------

        results = {
            "status": "Success",
            "engine": getattr(self, "engine", "unknown"),
            "model_type": self.model.__class__.__name__ if not isinstance(self.model, dict) else "DeepLearningEnsemble",
            "model_name": self.model_name,
            "task": self.task,
            "ensemble_members": self.ensemble_members,
            "audit_plots": {},
        }

        # 1. Regression Metrics
        if self.task == "regression" and y is not None:
            y_true_flat = y.values.flatten() if hasattr(y, "values") else np.array(y).flatten()

            # Align predictions to ground truth length
            if hasattr(y_pred, "shape") and len(y_pred.shape) > 1:
                y_pred_flat = (
                    y_pred[:, 0] if y_pred.shape[1] > 1 and len(y_true_flat) == y_pred.shape[0] else y_pred.flatten()
                )
            else:
                y_pred_flat = np.array(y_pred).flatten()

            r2 = r2_score(y_true_flat, y_pred_flat)
            results.update(
                {
                    "r2": float(round(r2, 4)),
                    "Accuracy": float(round(r2, 4)),
                    "mae": float(round(mean_absolute_error(y_true_flat, y_pred_flat), 4)),
                    "rmse": float(round(np.sqrt(mean_squared_error(y_true_flat, y_pred_flat)), 4)),
                }
            )
            # Remove classification-specific keys to prevent '0' scores in UI
            for key in [
                "precision",
                "recall",
                "f1_score",
                "Precision",
                "Recall",
                "F1 Score",
                "confusion_matrix",
                "Confusion Matrix",
            ]:
                results.pop(key, None)
            # Auditor uses proxy to get (1517,) instead of (1517, 6)
            results["audit_plots"]["residuals"] = auditor.check_residuals(X_orig, y_true_flat)

        # 2. Classification Metrics
        elif self.task == "classification" and y is not None:
            y_true_flat = y.values.flatten() if hasattr(y, "values") else np.array(y).flatten()

            if hasattr(y_pred, "shape") and len(y_pred.shape) > 1:
                y_pred_flat = np.argmax(y_pred, axis=1) if y_pred.shape[1] > 1 else y_pred.flatten()
            else:
                y_pred_flat = np.array(y_pred).flatten()

            results.update(
                {
                    "accuracy": float(round(accuracy_score(y_true_flat, y_pred_flat.round()), 4)),
                    "f1_score": float(
                        round(f1_score(y_true_flat, y_pred_flat.round(), average="weighted", zero_division=0), 4)
                    ),
                    "precision": float(
                        round(precision_score(y_true_flat, y_pred_flat.round(), average="weighted", zero_division=0), 4)
                    ),
                    "recall": float(
                        round(recall_score(y_true_flat, y_pred_flat.round(), average="weighted", zero_division=0), 4)
                    ),
                    "confusion_matrix": confusion_matrix(y_true_flat, y_pred_flat.round()).tolist(),
                }
            )
            results["audit_plots"]["confusion_matrix"] = auditor.check_misclassifications(X_orig, y_true_flat)

        # 3. Anomaly Detection Metrics
        elif self.task in ["anomaly", "anomaly_detection"]:
            print("--- DEBUG: anomaly ---")
            # FIX: Populate y_pred_flat so the Auditor can iterate over it for colors
            y_pred_flat = y_pred.values.flatten() if hasattr(y_pred, "values") else np.array(y_pred).flatten()

            outliers = (y_pred == -1).sum()
            history = getattr(self, "training_history", {})
            results["audit_plots"]["learning_curve"] = auditor.check_learning_convergence(history)

            # --- INTEGRATION POINT: USE THE EXTRAS YOU JUST DEFINED ---
            # Call the method you just shared
            inference_extras = self._prepare_inference_extras(X_orig)
            print("--- DEBUG: Variable inference_extras type: {} ---".format(type(inference_extras)))
            print("--- DEBUG: Variable inference_extras keys: {} ---".format(list(inference_extras.keys())))

            if inference_extras is not None and "latent" in list(inference_extras.keys()):
                try:
                    print(">>> Generating Latent Plot from Inference Extras")
                    latent_coords_df = pd.DataFrame(list(inference_extras["latent"]))

                    # 2. Convert to NumPy for the 3D Plotter
                    latent_coords = latent_coords_df.values

                    # 3. Generate the plot
                    results["audit_plots"]["latent_plot"] = auditor.check_latent_space(latent_coords, y_pred_flat)
                except Exception as e:
                    print(f">>> Latent Plot Error: {e}")
            # ---------------------------------------------------------

            results.update(
                {
                    "anomaly_count": int(outliers),
                    "anomaly_percentage": float(round((outliers / len(y_pred)) * 100, 2)),
                    "Accuracy": float(round((y_pred == 1).mean(), 4)),
                    "anomaly_threshold": getattr(self, "error_threshold", 0.0),
                    "training_history": history,
                    "n_samples": len(y_pred),
                }
            )
            if 1 < len(np.unique(y_pred)) < len(X_eval):
                results["silhouette_score"] = float(round(silhouette_score(X_eval, y_pred), 4))

        # 4. Clustering/Unsupervised Fallback
        elif self.task in ["clustering", "unsupervised"]:
            unique_labels = len(np.unique(y_pred))
            if self.engine == "dimensionality_family" or hasattr(self.model, "components_"):
                results["audit_plots"]["explained_variance_plot"] = auditor.check_variance_explained(self.model)
                if hasattr(self, "transformed_data"):
                    results["audit_plots"]["projection_plot"] = auditor.check_projection_separation(
                        self.transformed_data
                    )
            elif 1 < unique_labels < len(X_eval):
                s_score = silhouette_score(X_eval, y_pred.flatten())
                results.update(
                    {
                        "silhouette_score": float(round(s_score, 4)),
                        "accuracy": float(round(s_score, 4)),
                        "n_clusters": int(unique_labels),
                    }
                )
                results["audit_plots"]["silhouette_plot"] = auditor.check_cluster_quality(X_eval, y_pred.flatten())

        # 5. Explainability (Pass proxy_wrapper to fix SHAP dict error)
        if self.engine == "ae_standard":
            # Use our custom reconstruction-based importance
            results["feature_importance"] = self._get_reconstruction_importance(X_orig)
            results["explanation_plot"] = ""  # SHAP plots are often messy for AEs anyway
        else:
            # Fallback to standard SHAP for other models
            explainer = ModelExplainer(model_wrapper=proxy_wrapper)
            exp_data = explainer.explain_global(X_eval)
            results["explanation_plot"] = exp_data.get("plot", "")
            results["feature_importance"] = self._process_importance(exp_data)

        # 6. Snapshot & Performance Report
        final_pred_view = y_pred_flat if y_pred_flat is not None else y_pred
        results["sample_results"] = self._generate_sample_html(X_eval, y, final_pred_view)
        results["execution_metrics"] = self.timer.get_report()
        results["split_settings"] = self.split_settings

        # 7. DATABASE PERSISTENCE HOOK
        # Capture current job ID (set by the Gateway/Pipeline)
        current_job_id = getattr(self, "current_job_id", "adhoc_run")
        print(f"--- DEBUG: Job ID: {current_job_id} ---")

        # Prepare specialized data (e.g., latent space from AE)
        # Note: Default implementation in base returns None
        inference_extras = self._prepare_inference_extras(X_orig)

        try:
            # Save Summary (R2, Metrics, Base64 Plots)
            save_global_analysis(current_job_id, results, self.task)

            # Save Row-Level Inference (Actual vs Predicted vs Residuals)
            save_inference_batch(
                job_id=current_job_id, X_eval=X_eval, y_true=y, y_pred=final_pred_view, extras_df=inference_extras
            )
        except Exception as e:
            print(f">>> Persistence Warning: {e}")

        return results

    def _prepare_inference_extras(self, X_eval):
        """
        Placeholder that specialized wrappers (like Autoencoder)
        override to provide latent space or residual data.
        """
        return None

    def _process_importance(self, exp_data):
        """Standardizes importance mapping between SHAP and native fallbacks."""
        if exp_data.get("values") is not None:
            try:
                # 1. Standardization: Convert to numpy array immediately.
                # This handles both SHAP Explanation objects and raw lists/arrays
                # without needing to call .values
                shap_array = np.array(exp_data["values"])

                # 2. Logic for multi-class (3D) vs single-output (2D)
                if len(shap_array.shape) == 3:
                    # Shape: [samples, features, classes] -> Mean of absolute values
                    importance = np.abs(shap_array).mean(axis=(0, 2))
                elif len(shap_array.shape) == 2:
                    # Shape: [samples, features] -> Mean across samples
                    importance = np.abs(shap_array).mean(axis=0)
                else:
                    # Fallback for 1D or unexpected shapes
                    importance = np.abs(shap_array)

                # 3. Zip with feature names (Ensure self.feature_names is not empty)
                return dict(zip(self.feature_names, importance.tolist()))

            except Exception as e:
                print(f"DEBUG: Error in _process_importance: {e}")
                return exp_data.get("fallback_importance", {})

        return exp_data.get("fallback_importance", {})

    def _get_ui_label_mapping(self) -> dict:
        """
        Centralized translation for Unsupervised outcomes.
        Maps raw mathematical output to human-readable UI strings.
        """
        # 1. Anomaly Detection Standard (SKLearn/Keras standard)
        if self.task in ["anomaly", "anomaly_detection"]:
            return {1: "Inlier", -1: "Outlier"}

        # 2. Clustering (0, 1, 2... -> Group A, Group B...)
        if self.task == "clustering":
            # Maps 0 -> Group A, 1 -> Group B, etc.
            return {i: f"Group {string.ascii_uppercase[i]}" for i in range(26)}

        return {}  # Default: No mapping needed for Supervised tasks

    def _get_ui_label_mapping(self) -> dict:
        """
        Centralized translation for Unsupervised outcomes.
        Maps raw mathematical output to human-readable UI strings.
        """
        # 1. Anomaly Detection Standard (1 = Inlier, -1 = Outlier)
        if self.task in ["anomaly", "anomaly_detection"]:
            return {1: "Inlier", -1: "Outlier"}

        # 2. Clustering (0 -> Group A, 1 -> Group B...)
        if self.task == "clustering":
            import string

            return {i: f"Group {string.ascii_uppercase[i]}" for i in range(26)}

        return {}

    def _generate_sample_html(self, X_eval, y, y_pred):
        """
        Generates the dark-themed HTML table for results snapshot.
        Updated to include Human-Readable labels and color-coded status for unsupervised tasks.
        """
        # Increase head to 8 for a better visual snapshot
        snapshot_df = X_eval.head(8).copy()

        if y is not None:
            y_vals = y.values if hasattr(y, "values") else np.array(y)
            snapshot_df["Actual"] = y_vals[:8]

        # --- Prediction Processing ---

        # 1. Dimensionality Reduction Coordinates
        if self.engine == "dimensionality_family" and hasattr(self, "transformed_data"):
            pc_cols = [f"PC{i + 1}" for i in range(self.transformed_data.shape[1])]
            pc_values = self.transformed_data[:8]
            snapshot_df["Predicted"] = [
                ", ".join([f"{col}: {val:.2f}" for col, val in zip(pc_cols, row)]) for row in pc_values
            ]

        # 2. Deep Learning Classification (Winning Labels)
        elif self.task == "classification" and hasattr(y_pred, "ndim") and y_pred.ndim > 1:
            snapshot_df["Predicted"] = np.argmax(y_pred[:8], axis=1)

        # 3. Multi-output Regression fallback
        elif hasattr(y_pred, "ndim") and y_pred.ndim > 1 and y_pred.shape[1] > 1:
            snapshot_df["Predicted"] = "Multi-dim Output"

        # 4. Standard Case + Unsupervised Label Translation
        else:
            raw_preds = y_pred[:8]
            mapping = self._get_ui_label_mapping()
            # Apply translation if it exists, otherwise keep raw value
            snapshot_df["Predicted"] = [mapping.get(p, p) for p in raw_preds]

        # --- HTML Styling & Color Injection ---

        html = snapshot_df.to_html(
            classes="table table-dark table-sm table-hover table-borderless text-white small",
            index=False,
            border=0,
            justify="left",
        )

        # Injecting CSS colors for 'Predicted' status column
        # Green for stable/normal states
        html = html.replace("<td>Inlier</td>", '<td><span class="text-success fw-bold">Inlier</span></td>')
        html = html.replace("<td>Group A</td>", '<td><span class="text-info fw-bold">Group A</span></td>')

        # Red/Warning for anomaly/different clusters
        html = html.replace("<td>Outlier</td>", '<td><span class="text-danger fw-bold">Outlier</span></td>')
        html = html.replace("<td>Group B</td>", '<td><span class="text-warning fw-bold">Group B</span></td>')

        return html

    def save_model(self, results: dict):
        """
        Final Registry-Free Implementation.
        Corrects the 'Empty File' issue by handling nested result dictionaries.
        """
        print(f">>> Initializing Registry-Free Save for {self.model_run_id}")

        # 1. EXTRACT DATA (Based on your uploaded registry.json structure)
        # The uploaded file shows data is inside 'metrics' and 'config'
        metrics_block = results.get("metrics", {})
        config_block = results.get("config", {})
        feature_list = results.get("feature_names", getattr(self, "feature_names", []))

        # 2. HANDLE 'THICK' DATA (HTML Tables)
        # This prevents the detailed_results.json from being empty
        sample_results_html = metrics_block.get("sample_results", "")

        # 3. DECODE IMAGES (Base64 -> PNG)
        audit_plots = metrics_block.get("audit_plots", {})
        for plot_name, b64_data in audit_plots.items():
            if b64_data and len(b64_data) > 100:  # Ensure it's a real image string
                try:
                    img_path = os.path.join(self.run_dir, f"{plot_name}.png")
                    with open(img_path, "wb") as f:
                        f.write(base64.b64decode(b64_data))
                    print(f"--- Saved Plot: {plot_name}.png")
                except Exception as e:
                    print(f"--- Error decoding plot {plot_name}: {e}")

        # 4. SAVE ASSETS TO HDD (The 'Thick' Folder)
        # We store the heavy HTML and full metrics dict here
        thick_payload = {
            "sample_results": sample_results_html,
            "full_metrics": metrics_block,
            "feature_names": feature_list,
        }

        with open(os.path.join(self.run_dir, "detailed_results.json"), "w") as f:
            json.dump(thick_payload, f)

        # Save the binary model object
        joblib.dump(self, os.path.join(self.run_dir, "model_bundle.joblib"))

        # 5. SAVE METADATA TO DATABASE (The 'Thin' Record)
        # Determine primary metric for sorting
        primary_metric = "Accuracy" if self.task == "classification" else "R2"
        metric_val = metrics_block.get(primary_metric.lower(), 0.0)

        new_entry = ModelRunRecord(
            job_id=self.current_job_id,
            group_id=self.group_id,
            version=self.current_version,
            model_run_id=self.model_run_id,
            storage_path=self.run_dir,
            task_type=self.task,
            engine=getattr(self, "engine", "unknown"),
            feature_names=json.dumps(feature_list),
            # Governance from 'config' block
            random_seed=config_block.get("random_seed"),
            split_settings_json=json.dumps(config_block.get("split_settings", {})),
            # Searchable metrics (ignoring the heavy HTML)
            summary_metrics=json.dumps(
                {k: v for k, v in metrics_block.items() if isinstance(v, (int, float, str)) and k != "sample_results"}
            ),
            config_params=json.dumps(config_block),
            primary_metric_name=primary_metric,
            primary_metric_value=float(metric_val),
            status="candidate",
        )

        db.session.add(new_entry)
        db.session.commit()

        print(f">>> DONE: {self.model_run_id} is fully stored (DB + HDD).")
        return self.run_dir

    def register_as_candidate(self, results, storage_path):
        """
        Creates an entry in the database so the Release Center can 'detect' it.
        """
        print(">>> Registering as Candidate")
        # Primary metric depends on task
        metric_map = {
            "regression": results.get("r2", 0),
            "classification": results.get("accuracy", 0),
            "anomaly": results.get("Accuracy", 0),
        }

        new_model = ModelRunRecord(
            job_id=self.current_job_id,
            storage_path=storage_path,
            task_type=self.task,
            engine=getattr(self, "engine", "unknown"),
            feature_names=json.dumps(self.feature_names),
            performance_score=float(metric_map.get(self.task, 0)),
            status="candidate",
            is_active=False,
        )
        db.session.add(new_model)
        db.session.commit()
