# src/app_datascience/library/wrappers/base_unsupervised_wrapper.py

from abc import abstractmethod

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class BaseUnsupervisedWrapper(BaseDSWrapper):
    """
    Intermediate blueprint for all unsupervised-specific models in Śauca.AI.

    This wrapper standardizes the lifecycle for Clustering, Anomaly Detection,
    and Dimensionality Reduction, inheriting core persistence and prediction
    logic from the BaseDSWrapper.
    """

    def __init__(self):
        """
        Initializes the unsupervised engine with a default StandardScaler.
        """
        super().__init__()
        self.task = "unsupervised"
        self.scaler = StandardScaler()
        self.engine = "unsupervised_engine"

    @abstractmethod
    def _get_registry(self, rs: int):
        """
        Abstract method to be implemented by specific unsupervised families.
        Must return a dictionary of model instances for ensemble processing.
        """
        pass

    def _build_model(self, input_dim):
        """
        Optional hook for dynamic or neural models (e.g., Autoencoders).
        Overridden by subclasses to define architecture based on feature dimensions.
        """
        pass

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Standardized unsupervised pipeline with TaskTimer instrumentation.

        Orchestrates data cleaning, hyperparameter optimization via HyperTuner,
        and multi-strategy fitting (Classical, Neural, or Dimensionality Reduction).

        Args:
            payload (dict): Run configuration including features, scaling, and n_trials.
            df (pd.DataFrame, optional): Input dataset. Loads from cache if None.

        Returns:
            dict: Evaluation results including best parameters and execution metrics.
        """
        print("Running unsupervised model...")

        # 1. Parameter Extraction

        # Initialize centralized paths from BaseDSWrapper
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        features = payload.get("features", [])
        scaler_type = payload.get("scaler_type", "none")
        rs = payload.get("random_seed", 42)
        split_settings = payload.get("split_settings") or {"train": 70, "val": 15, "test": 15}

        print("self.task in run method: ", self.task)

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            if df is None:
                from src.db_crud.cache_crud import load_cached_dataframe

                df = load_cached_dataframe(payload.get("table_name"))

            X, _ = self.prepare_model_data(df, None, features)
            if X.empty:
                return {"status": "Error", "message": "No valid features found."}

            self.feature_names = X.columns.tolist()

            # Partitioning & Scaling
            dummy_y = pd.Series(np.zeros(len(X)))
            X_train, X_val, X_test, _, _, _ = self.partition_data(X, dummy_y, split_settings, rs)

            self.scaler = self.get_scaler(scaler_type)
            # Ensure we capture all three scaled sets
            X_train_scaled, X_val_scaled, X_test_scaled = self.apply_scaling(X_train, X_val, X_test)

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            registry = self._get_registry(rs)
            all_best_params = {}
            self.ensemble_members = []

            if registry is not None:
                # Classical Ensemble Logic (Clustering, Anomaly Detection)
                self.ensemble_members = list(registry.keys())
                tuned_experts = {}

                for name, model_instance in registry.items():
                    try:
                        print(f"Optimizing {name} parameters...")
                        self.model = model_instance
                        tuner = HyperTuner(self, n_trials=payload.get("n_trials", 10), seed=rs)
                        best_params = tuner.tune(X_train_scaled)
                        self.model.set_params(**best_params)
                        all_best_params[name] = best_params
                        tuned_experts[name] = self.model
                    except Exception as e:
                        print(f"Tuning skipped for {name}: {e}")
                        tuned_experts[name] = model_instance

                # Resolve the main model reference
                self.model = list(tuned_experts.values())[0]
                self.expert_registry = tuned_experts
            else:
                # For Autoencoders, we ensure architecture is ready
                if not hasattr(self, "model") or self.model is None:
                    input_dim = X_train.shape[1]
                    self._build_model(input_dim)

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            try:
                # Specialist Case A: Association Rules
                if callable(self.model) and not hasattr(self.model, "fit"):
                    X_input = X_train_scaled > 0 if isinstance(X_train_scaled, np.ndarray) else X_train_scaled > 0
                    self.results_df = self.model(X_input, min_support=0.05, use_colnames=True)
                    self.is_fitted = True

                # Specialist Case B: Neural Autoencoders
                elif hasattr(self.model, "compile") and X_val_scaled is not None:
                    self.model.fit(
                        X_train_scaled,
                        X_train_scaled,
                        validation_data=(X_val_scaled, X_val_scaled),
                        epochs=payload.get("epochs", 100),
                        verbose=0,
                    )
                    self.is_fitted = True

                # Specialist Case D: Dimensionality Reduction (FIXED ATTRIBUTE ERROR)
                elif self.engine == "dimensionality_family":
                    model_display = payload.get("model_type", "Dimensionality Model")
                    print(f"Executing Dimensionality Reduction: {model_display}...")
                    # fit_transform captures coordinates for the sample table
                    self.transformed_data = self.model.fit_transform(X_train_scaled)
                    self.is_fitted = True

                # Case C: Classical Ensemble/Consensus Fit
                elif hasattr(self, "expert_registry"):
                    for name, expert in self.expert_registry.items():
                        print(f"Fitting expert: {name}...")
                        expert.fit(X_train_scaled)
                    self.is_fitted = True

                # Fallback: Single Classical fit
                elif hasattr(self.model, "fit"):
                    self.model.fit(X_train_scaled)
                    self.is_fitted = True

            except Exception as e:
                self.is_fitted = False
                return {"status": "Error", "message": f"Training failed: {str(e)}"}

        # --- PHASE 4: EVALUATION ---
        X_eval = pd.DataFrame(X_train_scaled, columns=self.feature_names)
        eval_res = self.evaluate(X_eval)

        # Inject Dimensionality-Specific Data back into results
        if self.engine == "dimensionality_family":
            # Safely grab n_components
            eval_res["n_components"] = getattr(self.model, "n_components_", getattr(self.model, "n_components", 2))

            if hasattr(self.model, "explained_variance_ratio_"):
                eval_res["explained_variance"] = float(np.sum(self.model.explained_variance_ratio_))

            # Calculate Loadings for the UI bar chart
            if hasattr(self.model, "components_"):
                loadings = np.abs(self.model.components_).sum(axis=0)
                loadings = loadings / (loadings.sum() + 1e-9)
                eval_res["feature_importance"] = dict(zip(self.feature_names, loadings.tolist()))

        eval_res["best_params"] = all_best_params
        eval_res["ensemble_members"] = self.ensemble_members
        eval_res["execution_metrics"] = self.timer.get_report()

        # This triggers the joblib.dump and the ModelRegistry DB insertion
        print(f">>> Finalizing run for {self.current_job_id}. Saving artifacts...")
        self.save_model(eval_res)

        return eval_res
