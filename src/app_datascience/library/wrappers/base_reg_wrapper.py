# src/app_datascience/library/wrappers/base_regression_wrapper.py

from abc import abstractmethod
import pandas as pd
from sklearn.ensemble import VotingRegressor

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.db_crud.cache_crud import load_cached_dataframe
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class BaseRegressionWrapper(BaseDSWrapper):
    """
    Base class for Ensemble Regression models within Śauca.AI.

    Standardizes the regression pipeline, including target clipping for GLM
    compatibility, per-expert hyperparameter tuning, and ensemble averaging.
    """

    def __init__(self):
        """
        Initializes the Regression wrapper with default task settings.
        """
        super().__init__()
        self.task = "regression"
        self.engine = "regression_engine"

    @abstractmethod
    def _get_registry(self, rs: int):
        """
        Abstract method to return a dictionary of regressor instances for the ensemble.

        Args:
            rs (int): Random seed for reproducibility.
        """
        pass

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Executes the end-to-end regression ensemble pipeline.

        This method orchestrates data cleaning, scaling, individual expert
        optimization via HyperTuner, and final ensemble fitting[cite: 13, 15].

        Args:
            payload (dict): Configuration containing targets, features, and tuning trials.
            df (pd.DataFrame, optional): Input dataset. If None, it must be loaded elsewhere.

        Returns:
            dict: Evaluation results, best parameters for all members, and timing metrics[cite: 14, 15].
        """
        print("Run regression for given wrapper...")

        # 1. Setup & Directory Initialization
        # Centralizes logs and run artifacts[cite: 14, 15].
        self._setup_run_directories(payload)

        target_col = payload.get("target_col", "target")
        features = payload.get("features", [])
        scaler_type = payload.get("scaler_type", "none")
        split_settings = payload.get("split_settings", {"train": 70, "val": 15, "test": 15})
        rs = payload.get("random_seed", 42)

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            # Cleaning and target preparation.
            df.dropna(subset=[target_col], inplace=True)
            df[features] = df[features].fillna(0)
            X, y = self.prepare_model_data(df, target_col, features)

            # GLM Compatibility: Gamma and Poisson regressors require y > 0.
            if (y <= 0).any():
                print("Target contains non-positive values. Clipping for GLM compatibility.")
                y = y.clip(lower=1e-9)

            # Partitioning and Scaling.
            X_train, X_val, X_test, y_train, y_val, y_test = self.partition_data(X, y, split_settings, rs)
            self.scaler = self.get_scaler(scaler_type)
            X_train_scaled, X_val_scaled, X_test_scaled = self.apply_scaling(X_train, X_val, X_test)

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            # Optimization loop for each expert in the ensemble committee.
            registry = self._get_registry(rs)
            self.ensemble_members = list(registry.keys())
            tuned_estimators = []
            all_best_params = {}

            for name, model_instance in registry.items():
                try:
                    self.model = model_instance
                    # Use Optuna-based tuner to optimize individual member params[cite: 13, 15].
                    tuner = HyperTuner(self, n_trials=payload.get("n_trials", 20), seed=rs)
                    member_params = tuner.tune(X_train_scaled, y_train)

                    self.model.set_params(**member_params)
                    all_best_params[name] = member_params
                    tuned_estimators.append((name, self.model))
                except Exception as e:
                    print(f"Tuning failed for {name}: {e}")
                    tuned_estimators.append((name, model_instance))

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            # Aggregates continuous predictions using a VotingRegressor.
            print(f"Assembling ensemble for {payload.get('model_name', 'Group Regressor')}")
            self.model = VotingRegressor(estimators=tuned_estimators)
            self.model_name = f"Ensemble: {payload.get('model_name', 'Group Regressor')}"

            try:
                self.model.fit(X_train_scaled, y_train)
                self.is_fitted = True
            except Exception as e:
                print(f"Failed to fit ensemble: {e}")
                self.is_fitted = False
                return {"status": "Error", "message": str(e)}

        # --- EVALUATION & ARTIFACT PERSISTENCE ---
        # Includes inference on test data and database registration[cite: 14, 15].
        eval_res = self.evaluate(X_test_scaled, y_test)
        eval_res["best_params"] = all_best_params

        self.save_model(eval_res)
        return eval_res
