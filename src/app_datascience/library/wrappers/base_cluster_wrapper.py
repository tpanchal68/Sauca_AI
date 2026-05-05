# src/app_datascience/library/wrappers/base_cluster_wrapper.py
from abc import abstractmethod
import pandas as pd

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class BaseClusteringWrapper(BaseDSWrapper):
    """
    Base class for Unsupervised Clustering models within Śauca.AI.

    Extends BaseDSWrapper to handle clustering-specific workflows where no
    target labels are present, enabling automated pattern discovery in
    hardware parametric data.
    """

    def __init__(self):
        """
        Initializes the Clustering wrapper with unsupervised task settings.
        """
        super().__init__()
        self.task = "unsupervised"
        self.engine = "clustering_engine"

    @abstractmethod
    def _get_registry(self, rs: int):
        """
        Abstract method to return the available clustering algorithms for this wrapper.

        Args:
            rs (int): Random seed for reproducible cluster initialization.
        """
        pass

    def run(self, payload: dict) -> dict:
        """
        Standardized execution pipeline to match DSGateway expectations.

        Orchestrates the entire clustering lifecycle: data loading, scaling,
        optimal hyperparameter discovery (e.g., k-selection), and silhouette-based
        evaluation[cite: 13, 14].

        Args:
            payload (dict): Configuration containing model info, parameters, and data paths.

        Returns:
            dict: Evaluation results, timing metrics, and model artifacts.
        """

        # 1. INITIALIZE PATHS
        # Centralizes logs and run artifacts within the modular src structure.
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        model_id = payload["model_info"]["id"]
        params = payload.get("params", {})
        features = params.get("features", [])
        scaler_type = params.get("scaler_type", "standard")
        rs = params.get("random_state", 42)

        # --- PHASE 1: PREPROCESSING ---
        # Robust data loading and feature extraction.
        with self.timer.record("data_preprocessing"):
            df = self.load_data(payload["data_path"])
            X, _ = self.prepare_model_data(df, None, features)

            if X.empty:
                return {"status": "Error", "message": "Input feature set is empty."}

            self.feature_names = X.columns.tolist()

            # Initialize specific clustering model from the registry.
            registry = self._get_registry(rs)
            self.model = registry.get(model_id, list(registry.values())[0])
            self.scaler = self.get_scaler(scaler_type)
            X_scaled = self.scaler.fit_transform(X)

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        # Uses Optuna-based HyperTuner to find optimal cluster counts or densities[cite: 13, 14].
        with self.timer.record("hyperparameter_tuning"):
            try:
                tuner = HyperTuner(self, n_trials=payload.get("n_trials", 10), seed=rs)
                best_params = tuner.tune(X_scaled)
                self.model.set_params(**best_params)
            except Exception as e:
                print(f"Clustering tuning failed: {e}")

        # --- PHASE 3: FINAL TRAINING ---
        # Executes the fit logic based on specific algorithm capabilities.
        with self.timer.record("final_training"):
            if hasattr(self.model, "fit_predict"):
                self.model.fit_predict(X_scaled)
            else:
                self.model.fit(X_scaled)

            self.is_fitted = True

        # --- EVALUATION & PERSISTENCE ---
        # Silhouette scoring and model serialization.
        eval_res = self.evaluate(X_scaled)

        print(f">>> Finalizing run for {self.current_job_id}. Saving artifacts...")
        self.save_model(eval_res)

        return eval_res
