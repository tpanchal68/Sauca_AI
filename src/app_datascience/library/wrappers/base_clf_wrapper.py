# src/app_datascience/library/wrappers/base_classifier_wrapper.py

import os
import time
from abc import abstractmethod
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder

from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class BaseClassifierWrapper(BaseDSWrapper):
    """
    Base class for Ensemble Classification models within Śauca.AI.

    Standardizes the classification pipeline including automatic target discretization,
    per-member hyperparameter optimization, and ensemble voting.
    """

    def __init__(self):
        """
        Initializes the Classifier wrapper with scikit-learn as the default engine.
        """
        super().__init__()
        self.task = "classification"
        self.engine = "scikit-learn"

    @abstractmethod
    def _get_registry(self, rs: int):
        """
        Abstract method to return a dictionary of model instances to be used in the ensemble.

        Args:
            rs (int): Random seed for reproducibility.
        """
        pass

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Executes the full classification ensemble pipeline.

        Includes data cleaning, target encoding, multi-model tuning via HyperTuner,
        and final ensemble fitting with hard/soft voting.

        Args:
            payload (dict): Configuration containing targets, features, and tuning trials.
            df (pd.DataFrame, optional): Input dataset for training.

        Returns:
            dict: Comprehensive evaluation results including ensemble member parameters.
        """
        print("Run classification for given wrapper...")

        # 1. Setup & Parameters
        # Initialize centralized paths from BaseDSWrapper
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        target_col = payload.get("target_col", "target")
        features = payload.get("features", [])
        scaler_type = payload.get("scaler_type", "standard")
        split_settings = payload.get("split_settings", {"train": 70, "val": 15, "test": 15})
        rs = payload.get("random_seed", 42)

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            # Data Cleaning
            df.dropna(subset=[target_col], inplace=True)
            df[features] = df[features].fillna("Unknown")
            X, y = self.prepare_model_data(df, target_col, features)

            # Force Target to Discrete Integers
            if y.dtype.kind in "fc":
                print(f"Target '{target_col}' is continuous. Discretizing into 6 bins for classification.")
                discretizer = KBinsDiscretizer(n_bins=6, encode="ordinal", strategy="quantile")
                y = pd.Series(discretizer.fit_transform(y.values.reshape(-1, 1)).ravel()).astype(int)
            elif y.dtype == "object" or y.dtype.name == "category":
                y = pd.Series(LabelEncoder().fit_transform(y))

            # 2. Partition Data
            X_train, X_val, X_test, y_train, y_val, y_test = self.partition_data(X, y, split_settings, rs)

            # 3. Scaling
            self.scaler = self.get_scaler(scaler_type)
            X_train_scaled, X_val_scaled, X_test_scaled = self.apply_scaling(X_train, X_val, X_test)

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        # We wrap the entire loop so the UI shows the total time taken to optimize the whole committee
        with self.timer.record("hyperparameter_tuning"):
            registry = self._get_registry(rs)
            self.ensemble_members = list(registry.keys())
            tuned_estimators = []
            all_best_params = {}

            for name, model_instance in registry.items():
                if hasattr(model_instance, "class_weight"):
                    model_instance.set_params(class_weight="balanced")

                try:
                    print(f"Optimizing {name} hyperparameters...")
                    self.model = model_instance

                    # Engine detection for HyperTuner search spaces
                    if isinstance(model_instance, LogisticRegression):
                        self.engine = "logistic"
                    elif isinstance(model_instance, (Perceptron, SGDClassifier)):
                        self.engine = "linear"
                    elif isinstance(model_instance, MLPClassifier):
                        self.engine = "mlp"

                    tuner = HyperTuner(self, n_trials=payload.get("n_trials", 10), seed=payload.get("random_seed", 7))
                    member_params = tuner.tune(X_train_scaled, y_train)

                    # Parameter Translation Layer
                    if "alpha" in member_params and not hasattr(model_instance, "alpha"):
                        if hasattr(model_instance, "C"):
                            member_params["C"] = 1.0 / (member_params.pop("alpha") + 1e-9)

                    if "alpha_c" in member_params:
                        val = member_params.pop("alpha_c")
                        if hasattr(model_instance, "alpha"):
                            member_params["alpha"] = val
                        elif hasattr(model_instance, "C"):
                            member_params["C"] = 1.0 / (val + 1e-9)

                    self.model.set_params(**member_params)
                    all_best_params[name] = member_params
                    tuned_estimators.append((name, self.model))
                except Exception as e:
                    print(f"Tuning failed for {name}: {e}")
                    tuned_estimators.append((name, model_instance))

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            can_soft_vote = all(hasattr(est, "predict_proba") for _, est in tuned_estimators)
            voting_strategy = "soft" if can_soft_vote else "hard"
            print(f"Using {voting_strategy} voting strategy for {payload.get('model_name', 'Group Classifier')}")
            self.model = VotingClassifier(estimators=tuned_estimators, voting=voting_strategy)
            self.model_name = f"Ensemble: {payload.get('model_name', 'Group Classifier')}"

            try:
                self.model.fit(X_train_scaled, y_train)
                self.is_fitted = True
            except Exception as e:
                print(f"Failed to fit model: {e}")
                return {"status": "Error", "message": f"Ensemble fit failed: {str(e)}"}

        # --- EVALUATION (Outside the timer blocks) ---
        # This automatically picks up the timer report inside self.evaluate()
        eval_res = self.evaluate(X_test_scaled, y_test)
        eval_res["selected_model"] = self.model_name
        eval_res["ensemble_members"] = self.ensemble_members
        eval_res["best_params"] = all_best_params

        # This triggers the joblib.dump and the ModelRegistry DB insertion
        print(f">>> Finalizing run for {self.current_job_id}. Saving artifacts...")
        self.save_model(eval_res)

        return eval_res
