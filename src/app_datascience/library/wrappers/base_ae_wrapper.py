# src/app_datascience/library/wrappers/base_ae_wrapper.py

import os
import time
from abc import abstractmethod
from datetime import datetime

import pandas as pd
import numpy as np
from flask import current_app
import tensorflow as tf
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper
from src.app_datascience.library.utilities.hyper_tuner import HyperTuner


class BaseAutoencoderWrapper(BaseDSWrapper):
    """
    Abstract blueprint for Autoencoder architectures within Śauca.AI.

    This class standardizes the unsupervised learning pipeline, covering
    data preparation, hyperparameter optimization via Optuna, and
    TensorBoard-integrated training.
    """

    def __init__(self):
        """
        Initializes the Autoencoder wrapper with default architectural parameters.
        """
        super().__init__()
        self.task = "unsupervised"
        self.is_fitted = False
        # Initialize default placeholders for parameters
        self.latent_dim = 2
        self.reduction_modulo = 2
        self.dropout_percentage = 0.1
        self.learning_rate = 0.001
        self.batch_size = 100
        self.epochs = 100

    def set_params(self, **params):
        """
        Standardized injection for Optuna optimization results.

        Args:
            **params: Arbitrary keyword arguments representing hyperparameter keys and values.

        Returns:
            self: The updated instance of the wrapper.
        """
        print("Setting up Autoencoder parameters...")

        for key, value in params.items():
            setattr(self, key, value)
        return self

    @abstractmethod
    def _build_model(self, input_dim):
        """
        Abstract method to define the Keras model architecture.

        Must be implemented by specific AE subclasses (e.g., Standard, Variational).

        Args:
            input_dim (int): Number of input features for the encoder layer.
        """
        pass

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Executes the end-to-end Autoencoder pipeline.

        This manages directory setup, data scaling, architecture tuning, final
        training with early stopping, and performance evaluation.

        Args:
            payload (dict): Configuration containing feature lists, seed, and tuning trials.
            df (pd.DataFrame, optional): Input dataset. If None, loads from cache via table_name.

        Returns:
            dict: Evaluation results, best hyperparameters, and execution timing metrics.
        """
        print(">>> Running Autoencoder Pipeline")

        # 1. Setup & Parameters
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        features = payload.get("features", [])
        self.random_seed = payload.get("random_seed", 7)
        np.random.seed(self.random_seed)
        tf.random.set_seed(self.random_seed)

        split_settings = payload.get("split_settings", {})
        train_pct = split_settings.get("train", 70) / 100.0
        val_pct = split_settings.get("val", 15) / 100.0
        # Calculate ratio for Keras (ratio of Val relative to Train+Val)
        denom = train_pct + val_pct
        self.validation_split = val_pct / denom if denom > 0 else 0.15
        print(f"Calculated validation_split ratio: {self.validation_split:.4f}")

        if df is None:
            from src.db_crud.cache_crud import load_cached_dataframe

            df = load_cached_dataframe(payload.get("table_name"))

        with self.timer.record("data_preprocessing"):
            X, _ = self.prepare_model_data(df, None, features)
            self.feature_names = X.columns.tolist()

            # 2. Scaling (Essential for MSE-based Autoencoders)
            self.scaler = self.get_scaler(payload.get("scaler_type", "standard"))
            X_scaled = self.scaler.fit_transform(X)

        with self.timer.record("hyperparameter_tuning"):
            # 3. Tuning (Using specific HyperTuner logic)
            print("Optimizing Autoencoder Architecture by hyper-tuning...")
            tuner = HyperTuner(self, n_trials=payload.get("n_trials", 10), seed=self.random_seed)
            best_params = tuner.tune(X_scaled)

        with self.timer.record("final_training"):
            # 4. Build & Fit the Final Optimized Model
            print(f"Building optimized model with: {best_params}")
            self.set_params(**best_params)
            self._build_model(X_scaled.shape[1])

            # 5. Enhanced Logging & Callbacks
            timestamp = datetime.now().strftime("%Y%m%d%H%M")
            log_subdir = f"{timestamp}_batch{self.batch_size}_latent{self.latent_dim}"
            full_log_path = os.path.join(self.tb_dir, log_subdir)

            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=getattr(self, "early_stopping_patience", 25), restore_best_weights=True
                ),
                tf.keras.callbacks.TensorBoard(log_dir=full_log_path, histogram_freq=1, update_freq="epoch"),
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=os.path.join(full_log_path, "best_model.keras"), save_best_only=True, monitor="val_loss"
                ),
            ]

            # 6. Final Fit
            print(f"Final training logs stored in: {full_log_path}")
            history = self.model.fit(
                X_scaled,
                X_scaled,
                epochs=self.epochs,
                batch_size=self.batch_size,
                validation_split=self.validation_split,
                verbose=0,
                callbacks=callbacks,
            )
            self.is_fitted = True

            # Standardize names to LOSS/VAL_LOSS for the Auditor
            self.training_history = {
                "LOSS": [float(x) for x in history.history["loss"]],
                "VAL_LOSS": [float(x) for x in history.history["val_loss"]],
            }

        with self.timer.record("evaluation"):
            # 7. Evaluation (Standard silhouette/reconstruction scores)
            print("Evaluating Autoencoder model...")
            eval_res = self.evaluate(pd.DataFrame(X_scaled, columns=self.feature_names))

        # 8. Add all the results parameters for UI
        eval_res["best_params"] = best_params
        eval_res["training_history"] = {
            "final_loss": history.history["loss"][-1],
            "final_val_loss": history.history["val_loss"][-1],
        }
        eval_res["execution_metrics"] = self.timer.get_report()

        return eval_res
