# src/app_datascience/library/wrappers/base_dl_wrapper.py
import tensorflow as tf
import numpy as np
from .base_clf_wrapper import BaseClassifierWrapper


class BaseDeepLearningWrapper(BaseClassifierWrapper):
    """
    Advanced base class for Deep Learning Ensembles within Śauca.AI.

    Inherits from BaseClassifierWrapper to leverage classification utilities
    while introducing TensorFlow-specific training loops and multi-expert
    consensus logic.
    """

    def __init__(self):
        """
        Initializes the Deep Learning wrapper with default classification settings.
        """
        super().__init__()
        self.task = "classification"
        self.is_fitted = False

    def compile_and_fit(self, model, X_train, y_train, payload: dict):
        """
        Standardized Keras training loop with task-aware loss and metric selection.

        Automatically configures cross-entropy for classification or MSE for regression
        based on the instance's task state.

        Args:
            model (tf.keras.Model): The neural network architecture to train.
            X_train (np.array): Training features.
            y_train (np.array): Training targets.
            payload (dict): Configuration containing epochs, batch_size, and optimizer.

        Returns:
            tf.keras.Model: The fitted Keras model.
        """
        print(f"Compile and fit Deep Learning Model for {self.task}...")

        self.current_job_id = payload.get("job_id", "adhoc_run")
        params = payload.get("params", {})

        # 1. TASK-SPECIFIC CONFIGURATION
        # Ensures correct mathematical objectives for different manufacturing analytics[cite: 1, 15].
        if self.task == "regression":
            loss_func = params.get("loss", "mean_squared_error")
            eval_metrics = ["mae"]
        else:
            loss_func = params.get("loss", "categorical_crossentropy")
            eval_metrics = ["accuracy"]

        # 2. COMPILATION & TRAINING
        model.compile(optimizer=params.get("optimizer", "adam"), loss=loss_func, metrics=eval_metrics)
        model.fit(X_train, y_train, epochs=params.get("epochs", 50), batch_size=params.get("batch_size", 32), verbose=0)
        return model

    def run_registry_logic(self, payload: dict, registry_func):
        """
        Executes Deep Learning Ensembles with standardized instrumentation[cite: 14, 15].

        Handles the orchestration of multiple neural network architectures,
        recording durations for data prep and heavy-lift training phases[cite: 14, 15].

        Args:
            payload (dict): Full execution payload including data and architecture types.
            registry_func (callable): Function returning a dictionary of expert architectures.

        Returns:
            dict: Evaluation results and ensemble metadata.
        """
        print("Executing Deep Learning registry logic...")
        self._setup_run_directories(payload)

        params = payload.get("params", {})
        arch_type = params.get("architecture", "ensemble")

        # --- PHASE 1: PREPROCESSING & REGISTRY SETUP ---
        with self.timer.record("data_preprocessing"):
            registry = registry_func(payload)
            # Filter for a specific expert or train the full committee.
            experts_to_train = {arch_type: registry[arch_type]} if arch_type in registry else registry
            self.ensemble_members = list(experts_to_train.keys())
            self.fitted_models = {}
            all_best_params = {}

        # --- PHASE 2: FINAL TRAINING (DL Heavy Lift) ---
        with self.timer.record("final_training"):
            for name, model_arch in experts_to_train.items():
                print(f"Training Expert: {name}...")
                fitted_expert = self.compile_and_fit(
                    model_arch, payload.get("X_train"), payload.get("y_train"), payload
                )
                self.fitted_models[name] = fitted_expert
                all_best_params[name] = params

            self.model = self.fitted_models
            self.is_fitted = True

        # --- EVALUATION & PERSISTENCE ---
        eval_res = self.evaluate(payload.get("X_test"), payload.get("y_test"))
        eval_res["ensemble_members"] = self.ensemble_members
        eval_res["best_params"] = all_best_params

        # Triggers standard artifact saving and DB registration[cite: 14, 15].
        self.save_model(eval_res)
        return eval_res

    def predict(self, X):
        """
        Aggregates predictions across the trained deep learning committee.

        Uses a mean averaging approach to provide a more stable and robust
        prediction than any individual neural network expert.

        Args:
            X (np.array): Features for inference.

        Returns:
            np.array: Averaged prediction array.
        """
        if not self.is_fitted:
            return None

        preds = [m.predict(X) for m in self.fitted_models.values()]
        return np.mean(preds, axis=0)
