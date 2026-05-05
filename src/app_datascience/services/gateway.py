# src/app_datascience/services/gateway.py
"""
Data Science Gateway (DSGateway) for Śauca.AI.

Acts as the central orchestration layer that connects the UI to the
underlying Expert Workbench libraries. It manages model discovery,
full experiment execution, and row-level inference.
"""

import glob
import json
import os
import importlib

import joblib
import numpy as np
import pandas as pd
from flask import current_app

from src.app_datascience.library.governance.model_registry import ModelRegistry
from src.app_datascience.library.preprocessing.pipeline import DataPipeline
from src.app_datascience.library.diagnostics.explainability.model_explainer import ModelExplainer
from src.db_crud.cache_crud import load_cached_dataframe
from tensorflow.keras.models import load_model


class DSGateway:
    """
    Orchestrates the lifecycle of a data science experiment.

    Responsibilities include loading datasets, triggering preprocessing,
    resolving model wrappers via manifest discovery, and standardizing
    outputs for the dashboard.
    """

    def __init__(self):
        """Initializes the gateway with the model registry and manifest paths."""
        # Reference artifacts folder within 'src' as per preference
        data_science_dir = current_app.config.get("DATASCIENCE_DIR", "src/app_datascience")
        self.manifest_path = os.path.join(data_science_dir, "artifacts", "manifest.json")
        self.registry_util = ModelRegistry()

    def _load_manifest_data(self) -> dict:
        """
        Safely loads the manifest.json file, which serves as the Single Source
        of Truth (SSOT) for all available expert models.
        """
        if not os.path.exists(self.manifest_path):
            print(f"Warning: Manifest not found at {self.manifest_path}")
            return {"drawers": []}
        with open(self.manifest_path, "r") as f:
            return json.load(f)

    def get_feature_stats_map(self, df, target_col):
        """
        Calculates p-values using hypothesis testing to provide the UI with
        statistical relevance scores for features.
        """
        print("Getting Feature Stats Map...")

        explainer = ModelExplainer(model_wrapper=None)
        stats_list = explainer.perform_hypothesis_testing(df, target_col)
        # print("stats_list: ", stats_list)
        return {item["feature"]: float(item["p_value"]) for item in stats_list}

    def analyze_and_group_columns(self, df: pd.DataFrame) -> dict:
        """
        Groups DataFrame columns by their data type (Numerical, Categorical, Datetime).
        This categorization is used by the UI to populate selection 'buckets'.
        """
        return {
            "numerical": df.select_dtypes(include=["number"]).columns.tolist(),
            "categorical": df.select_dtypes(include=["object", "category"]).columns.tolist(),
            "datetime": df.select_dtypes(include=["datetime"]).columns.tolist(),
        }

    def get_enriched_expert_models(self) -> list:
        """
        Discovers and flattens model definitions from the manifest for the UI.

        Ensures metadata like 'resource_profile' is normalized to prevent
        frontend rendering errors.
        """
        print("Gateway: Fetching and enriching expert models...")
        manifest = self._load_manifest_data()
        expert_models = []

        for drawer in manifest.get("drawers", []):
            drawer_name = drawer.get("name", "General")

            def find_models_recursive(data_block):
                if "models" in data_block:
                    for model in data_block["models"]:
                        # Extract metadata from manifest or use empty dict
                        raw_meta = model.get("metadata", {})

                        expert_models.append(
                            {
                                "id": model["id"],
                                "class_name": model.get("class_name"),
                                "friendly_name": model["name"],
                                "category_label": drawer_name.upper(),
                                "wrapper_module": model["wrapper_module"],
                                "metadata": {
                                    "description": model.get("description", ""),
                                    # ROOT CAUSE FIX: Ensure the key exists for Jinja
                                    "resource_profile": raw_meta.get(
                                        "resource_profile", {"memory_intensity": "Medium"}
                                    ),
                                },
                            }
                        )

                for sub in data_block.get("sub_drawers", []):
                    find_models_recursive(sub)
                for group in data_block.get("functional_groups", []):
                    find_models_recursive(group)

            find_models_recursive(drawer)

        return expert_models

    def run_full_experiment(self, payload: dict):
        """
        Executes the end-to-end ML pipeline: Preprocessing -> Task Inference ->
        Model Training -> Diagnostics -> Registration.

        Args:
            payload (dict): User configuration from the UI (table_name, target_col, selected_features, etc.).
        """
        print("Gateway: Running full experiment...")
        print("--- DEBUG: payload: {} ---".format(payload))
        table_name = payload.get("table_name")
        raw_df = load_cached_dataframe(table_name)
        # print("raw_df.head(): ", raw_df.head())
        # print("raw_df.shape: ", raw_df.shape)
        # print("raw_df.dtypes: ", raw_df.dtypes)

        if raw_df is None:
            raise ValueError(f"Cache table '{table_name}' not found.")

        # --- PREPROCESSING ---
        pipeline = DataPipeline(datetime_mappings=payload.get("datetime_mappings"))
        pipeline_results = pipeline.run(payload, df=raw_df)
        if pipeline_results.get("status") != "success":
            raise RuntimeError("Data Preprocessing Pipeline failed.")

        clean_df = pipeline_results["data"]
        # print("clean_df.head(): ", clean_df.head())
        # print("clean_df.shape: ", clean_df.shape)

        # --- MODEL RESOLUTION ---
        models = self.get_enriched_expert_models()
        selected_class = payload.get("model_class")
        model_meta = next((m for m in models if m["class_name"] == selected_class), None)

        if not model_meta:
            raise ValueError(f"Model {selected_class} not found in manifest.")

        payload["model_name"] = model_meta.get("friendly_name", "Expert Model")
        module = importlib.import_module(model_meta["wrapper_module"])
        wrapper_class = getattr(module, model_meta["class_name"])
        wrapper = wrapper_class()

        # --- TASK INFERENCE ---
        explicit_task = payload.get("task_type", "").lower()
        drawer_type = payload.get("drawer_type", "").lower()
        engine_name = model_meta.get("wrapper_module", "").lower()

        if (
            explicit_task == "unsupervised"
            or any(x in drawer_type for x in ["anomaly", "unsupervised", "clustering", "dim_red"])
            or any(x in engine_name for x in ["ae", "autoencoder", "pca", "dim_red"])
        ):
            wrapper.task = "unsupervised"
        else:
            wrapper.task = explicit_task if explicit_task else "regression"

        # --- EXECUTION ---
        results = wrapper.run(payload, df=clean_df)

        # --- STANDARDIZATION FOR UI & REGISTRY ---
        results["category"] = model_meta.get("category_label", "Analysis")
        results["model_name"] = model_meta.get("friendly_name", "Expert Model")

        if wrapper.task == "unsupervised":
            results["drawer"] = "unsupervised"
            # Standardize supervised placeholders
            for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
                results[metric] = "-"

            # --- SUB-TASK SPECIFIC METRICS ---
            engine = results.get("engine", "").lower()
            if "dimensionality" in engine or "pca" in engine:
                # PCA doesn't have silhouette, it has Explained Variance
                results["raw_metrics"] = {
                    "Explained Variance": f"{results.get('explained_variance', 0) * 100:.2f}%",
                    "Components": results.get("n_components", 2),
                    "Method": results.get("model_type", "PCA"),
                }
                # Use Loadings as Feature Importance if the wrapper provided them
                if not results.get("feature_importance") and hasattr(wrapper, "get_loadings"):
                    results["feature_importance"] = wrapper.get_loadings()
            else:
                # Clustering / Anomaly Specifics
                results["raw_metrics"] = {
                    "silhouette_score": results.get("silhouette_score", results.get("silhouette", 0)),
                    "reconstruction_mse": results.get("mse", 0),
                    "n_clusters": results.get("n_clusters", 0),
                }
        else:
            results["drawer"] = "supervised"
            results["Accuracy"] = results.get("accuracy", results.get("Accuracy", 0))
            results["Precision"] = results.get("precision", results.get("Precision", 0))
            results["Recall"] = results.get("recall", results.get("Recall", 0))
            results["F1 Score"] = results.get("f1_score", results.get("F1 Score", 0))

        # Confusion Matrix Logic
        if "Confusion Matrix" not in results:
            results["Confusion Matrix"] = results.get("confusion_matrix", [])

        if results.get("Confusion Matrix"):
            results["matrix_total"] = int(np.sum(results["Confusion Matrix"]))

        # Interpretability & Snapshots
        results["explanation_plot"] = results.get("explanation_plot")
        results["feature_importance"] = results.get("feature_importance", {})

        if "sample_results" not in results:
            results["sample_results"] = results.get("snapshot_html", "")

        # Log to registry
        self.registry_util.log_experiment(wrapper, results)
        print(f"Gateway: Finished {results['model_name']} ({wrapper.task}).")

        return results

    def get_comparison_leaderboard(self):
        """
        Retrieves historical experiment runs from the database and groups
        them by task type for comparison in the UI leaderboard.
        """
        runs = self.registry_util.get_raw_runs()

        output = {"classification": [], "regression": [], "clustering": []}

        for r in runs:
            # Reconstruct the dict structure expected by ds-leaderboard.html
            entry = {
                "timestamp": r.created_at.strftime("%Y-%m-%d %H:%M"),
                "engine": r.engine,
                "model_run_id": r.model_run_id,
                "version": r.version,
                "feature_names": json.loads(r.feature_names) if r.feature_names else [],
                "metrics": json.loads(r.summary_metrics) if r.summary_metrics else {},
                "config": {
                    "random_seed": r.random_seed,
                    "split_settings": json.loads(r.split_settings_json) if r.split_settings_json else {},
                },
            }

            # Map to UI categories
            task = r.task_type
            if task == "classification":
                output["classification"].append(entry)
            elif task == "regression":
                output["regression"].append(entry)
            else:
                output["clustering"].append(entry)

        return output

    def predict_row_vector(self, model_run_id, storage_path, df, target_index):
        """
        Orchestrates single-row inference by reloading a serialized Model Bundle.

        This reconstructs the stateful wrapper (including fitted scalers) to
        ensure the inference data is processed identically to the training data.
        """
        import os
        import joblib

        # 1. Load the stateful Model Bundle (The serialized Wrapper instance)
        bundle_path = os.path.join(storage_path, "model_bundle.joblib")
        if not os.path.exists(bundle_path):
            # Fallback for deep learning models if they aren't in the main bundle
            raise FileNotFoundError(f"Inference bundle missing at {bundle_path}")

        # This re-instantiates the specific Wrapper with its fitted scaler and feature_names
        wrapper = joblib.load(bundle_path)

        # 2. Extract and Align the data row
        # df is the cleaned dataframe reconstructed by the PipeEngine
        raw_row = df.iloc[[target_index]]

        # Align features to exactly what the model expects
        X_input = raw_row[wrapper.feature_names]

        # 3. Execution
        # wrapper.predict() handles internal scaling and ensemble logic automatically
        prediction_raw = wrapper.predict(X_input)

        # 4. Extract Extras (MSE, Latent Space, Probs)
        # Calls the hook you defined in BaseDSWrapper
        extras = wrapper._prepare_inference_extras(X_input)

        # 5. Label Mapping
        label_mapping = wrapper._get_ui_label_mapping()
        display_label = label_mapping.get(prediction_raw[0], str(prediction_raw[0]))

        # Helper to ensure numpy types don't break JSON serialization in the route
        def to_native(val):
            if isinstance(val, (np.ndarray, list)):
                return [float(x) for x in (val.tolist() if hasattr(val, "tolist") else val)]
            if isinstance(val, (np.float32, np.float64, np.int64)):
                return float(val)
            return val

        return {
            "predicted_value": to_native(prediction_raw[0]),
            "display_label": display_label,
            "latent_or_probs": to_native(extras) if extras is not None else None,
            "engine": wrapper.engine,
            "task": wrapper.task,
            "row_index": target_index,
        }
