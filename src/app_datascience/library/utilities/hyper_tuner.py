# src/app_datascience/library/utilities/hyper_tuner.py

import time
import warnings
import logging
import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score, TimeSeriesSplit

# Silence verbose logs
warnings.filterwarnings("ignore", message="No further splits with positive gain")
logging.getLogger("lightgbm").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class HyperTuner:
    """
    Universal AutoML tuner using Optuna for all standardized Śauca.AI wrappers.

    This engine automatically discovers the optimal configuration for models
    ranging from Gradient Boosting and Neural Networks to Anomaly Detection
    and Dimensionality Reduction.
    """

    def __init__(self, wrapper_instance, n_trials=50, seed=7):
        """
        Initializes the tuner for a specific model wrapper.

        Args:
            wrapper_instance: The BaseWrapper instance to be tuned.
            n_trials (int): Number of optimization iterations.
            seed (int): Random seed for reproducible search patterns.
        """
        self.wrapper = wrapper_instance
        self.n_trials = n_trials
        self.seed = seed

    def score_logic(self, history_df):
        """
        Custom scoring logic to penalize overfit models.

        It favors models where validation loss tracks closely with training loss,
        ensuring the resulting model generalizes well to new hardware wafers[cite: 1, 13].
        """
        # Check if validation loss is greater than training loss
        overfit_mask = history_df["val_loss"] > history_df["loss"]
        if overfit_mask.sum() > 1:
            model_loss = history_df["loss"].max()
        else:
            model_loss = history_df["loss"].min()
        return float(model_loss)

    def objective(self, trial, X, y=None):
        """
        The Optuna objective function defining the search space for each model type.

        This method dynamically detects the model type (e.g., 'boost', 'ae', 'knn')
        and suggests appropriate hyperparameter ranges for that specific architecture.
        """
        print(f"\n>>> Starting Optuna Trial #{trial.number} (Total requested: {self.n_trials})")

        model_name = self.wrapper.engine.lower()
        val_split = getattr(self.wrapper, "validation_split", 0.15)
        task = getattr(self.wrapper, "task", "classification")
        model_inst = self.wrapper.model
        params = {}

        # --- 1. Trees, Forests & Ensembles (Bagging/RandomForest/DecisionTree) ---
        if "tree" in model_name or "forest" in model_name:
            if hasattr(model_inst, "n_estimators"):
                params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
            if hasattr(model_inst, "max_depth"):
                params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
            if hasattr(model_inst, "min_samples_split"):
                params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 10)

        # --- 2. Gradient Boosting (XGB/LGBM/CatBoost/AdaBoost/HistGBM) ---
        elif "boost" in model_name:
            # Detect if we are in a Time Series context
            is_ts = getattr(self.wrapper, "category", "").upper() == "TIME SERIES"

            if hasattr(model_inst, "learning_rate"):
                # TS needs faster learning to capture trends; others can stay at 1e-3
                low_lr = 0.01 if is_ts else 1e-3
                params["learning_rate"] = trial.suggest_float(
                    "learning_rate", low_lr, 0.2 if is_ts else 0.1, log=not is_ts
                )

            if hasattr(model_inst, "n_estimators"):
                # TS requires more trees to model complexity over time
                high_est = 1000 if is_ts else 500
                params["n_estimators"] = trial.suggest_int("n_estimators", 100, high_est)

            if hasattr(model_inst, "max_depth"):
                # Crucial: Deeper trees prevent "mean-prediction" flat lines in TS
                low_depth = 5 if is_ts else 3
                high_depth = 15 if is_ts else 10
                params["max_depth"] = trial.suggest_int("max_depth", low_depth, high_depth)

            if hasattr(model_inst, "subsample"):
                # Slightly higher floor for TS to ensure enough data per tree split
                low_sub = 0.6 if is_ts else 0.5
                params["subsample"] = trial.suggest_float("subsample", low_sub, 1.0)

        # --- 3. Support Vector Machines ---
        elif any(x in model_name for x in ["svm", "svc", "svr"]):
            if hasattr(model_inst, "C"):
                params["C"] = trial.suggest_float("C", 1e-3, 1e3, log=True)
            if hasattr(model_inst, "kernel"):
                params["kernel"] = trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"])

        # --- 4. Neighbors-based Models (KNN vs Radius) ---
        elif any(x in model_name for x in ["knn", "neighbors", "kneighbors"]):
            if hasattr(model_inst, "weights"):
                params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])

            if "knn" in model_name or "kneighbors" in model_name:
                params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 30)

            elif "radius" in model_name:
                # Use a larger range to avoid 'No neighbors found' error
                params["radius"] = trial.suggest_float("radius", 5.0, 100.0)
                # Ensure the model has a fallback label for isolated points
                if hasattr(model_inst, "outlier_label"):
                    params["outlier_label"] = "most_frequent"

        # --- 5. Linear / Logistic Regression / GLMs ---
        elif any(x in model_name for x in ["logistic", "linear", "ridge", "lasso", "glm", "linear_family", "ortho"]):
            # Standard Regularization
            if hasattr(model_inst, "alpha"):
                params["alpha"] = trial.suggest_float("alpha", 1e-6, 10.0, log=True)

            # Specific for Tweedie (Poisson/Gamma/Tweedie)
            if hasattr(model_inst, "power"):
                # 0: Normal, 1: Poisson, 2: Gamma, 3: Inverse Gaussian
                params["power"] = trial.suggest_float("power", 0, 3)

            # Specific for Orthogonal Matching Pursuit
            if "ortho" in model_name or hasattr(model_inst, "n_nonzero_coefs"):
                n_features = X.shape[1]
                params["n_nonzero_coefs"] = trial.suggest_int("n_nonzero_coefs", 1, n_features)

            # Specific for Quantile Regressor
            if hasattr(model_inst, "quantile"):
                params["quantile"] = trial.suggest_float("quantile", 0.1, 0.9)

        # --- 6. Naive Bayes (Gaussian, Multinomial, etc.) ---
        elif "naive_bayes" in model_name or "nb" in model_name:
            if hasattr(model_inst, "var_smoothing"):
                params["var_smoothing"] = trial.suggest_float("var_smoothing", 1e-10, 1e-7, log=True)
            if hasattr(model_inst, "alpha"):
                params["alpha"] = trial.suggest_float("alpha", 0.1, 2.0)

        # --- 7. Neural Networks (MLP / TensorFlow Sequences) ---
        elif "tensorflow_sequence" in model_name or "mlp" in model_name:
            is_sklearn = not hasattr(model_inst, "fit_generator") and "tensorflow" not in model_name

            if is_sklearn:
                actual_class_name = model_inst.__class__.__name__.lower()
                if hasattr(model_inst, "alpha"):
                    params["alpha"] = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
                if hasattr(model_inst, "max_iter"):
                    params["max_iter"] = trial.suggest_int("max_iter", 100, 1000)

                if "perceptron" not in actual_class_name and hasattr(model_inst, "hidden_layer_sizes"):
                    params["hidden_layer_sizes"] = trial.suggest_categorical(
                        "hidden_layer_sizes", [(50,), (100,), (100, 50), (50, 50, 50), (200,)]
                    )
                elif hasattr(model_inst, "penalty"):
                    params["penalty"] = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet", None])
            else:
                # FULL RESTORE: TensorFlow Deep Learning Sequence Tuning Logic
                params = {
                    "units_l1": trial.suggest_categorical("units_l1", [128, 256]),
                    "units_l2": trial.suggest_categorical("units_l2", [64, 128]),
                    "units_l3": trial.suggest_categorical("units_l3", [32, 64]),
                    "dropout": trial.suggest_float("dropout", 0.1, 0.4),
                    "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                    "architecture": trial.suggest_categorical("architecture", ["lstm", "gru"]),
                }

                # Metadata detection for model reconstruction
                num_classes = y.shape[1] if len(y.shape) > 1 else len(np.unique(y))
                input_shape = (X.shape[1], X.shape[2])

                payload = {"params": {**params, "input_shape": input_shape, "num_classes": num_classes}}
                registry = self.wrapper._get_registry(payload)
                model = registry[params["architecture"]]

                loss = "mse" if task == "regression" else "categorical_crossentropy"
                model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params["lr"]), loss=loss)

                hist = model.fit(X, y, validation_split=val_split, epochs=10, batch_size=32, verbose=0)
                return -min(hist.history["val_loss"])

        # --- 8. Anomaly Detection (Isolation Forest, LOF, Elliptic Envelope) ---
        elif any(x in model_name for x in ["anomaly", "isolation", "lof", "outlier"]):
            if hasattr(model_inst, "n_estimators"):
                params["n_estimators"] = trial.suggest_int("n_estimators", 50, 200)

            # Contamination is the most important parameter for anomalies
            if hasattr(model_inst, "contamination"):
                params["contamination"] = trial.suggest_float("contamination", 0.01, 0.2)

            if hasattr(model_inst, "max_samples"):
                params["max_samples"] = trial.suggest_float("max_samples", 0.1, 1.0)

            if "lof" in model_name and hasattr(model_inst, "n_neighbors"):
                params["n_neighbors"] = trial.suggest_int("n_neighbors", 5, 50)

            # Integrated variance-based scoring logic
            try:
                temp_model = model_inst.__class__(**params)
                if hasattr(temp_model, "decision_function"):
                    temp_model.fit(X)
                    scores = temp_model.decision_function(X)
                    # Maximize variance of decision scores to find clearer boundaries
                    return float(np.var(scores))
            except Exception:
                return -1.0

        # --- 9. Dimensionality Reduction ---
        elif "dimensionality" in model_name:
            if "pca" in model_name or "svd" in model_name:
                # Suggesting components if not fixed at 2
                # params['n_components'] = trial.suggest_int('n_components', 2, X.shape[1])
                pass

                # For t-SNE specifically
            if "tsne" in model_name:
                params["perplexity"] = trial.suggest_float("perplexity", 5.0, 50.0)
                params["learning_rate"] = trial.suggest_float("learning_rate", 10.0, 1000.0)

            # Scoring Dimensionality: Use Reconstruction Error or Trustworthiness
            try:
                temp_model = model_inst.__class__(**params)
                if hasattr(temp_model, "fit_transform"):
                    X_reduced = temp_model.fit_transform(X)
                    # Trustworthiness is a standard metric for manifold learning (t-SNE)
                    return float(trustworthiness(X, X_reduced))
            except Exception:
                return -1.0

        # --- 10. Autoencoders (AE) ---
        elif "ae" in model_name or "autoencoder" in model_name:
            print("Tuning hyper-parameters for autoencoder...")
            try:
                # 1. Dynamic bound calculation from your vetted code
                input_dim = X.shape[1]
                max_latent = max(3, min(25, int(input_dim / 4)))

                # 2. Suggested Parameters
                params = {
                    "latent_dim": trial.suggest_int("latent_dim", 2, max_latent),
                    "reduction_modulo": trial.suggest_int("reduction_modulo", 1, max(2, int(input_dim / 2))),
                    "dropout_percentage": trial.suggest_float("dropout_percentage", 0.01, 0.95),
                    "epochs": trial.suggest_categorical("epochs", [500, 1000, 1500]),
                    "batch_size": trial.suggest_categorical("batch_size", [50, 100, 500, 1000]),
                    "learning_rate": trial.suggest_categorical("learning_rate", [0.1, 0.01, 1e-3, 1e-4, 1e-5]),
                }

                # 3. Build and Train
                self.wrapper.set_params(**params)
                self.wrapper._build_model(input_dim)

                history = self.wrapper.model.fit(
                    X,
                    X,
                    epochs=params["epochs"],
                    batch_size=params["batch_size"],
                    validation_split=val_split,
                    verbose=0,
                )

                # 4. Use self.score_logic to process history
                history_df = pd.DataFrame(history.history)
                model_score = self.score_logic(history_df)

                # RETURN NEGATIVE: This allows a 'maximize' study to minimize the loss
                return -model_score

            except Exception as err:
                print(f"Trial failed with error: {err}")
                return -9e99

        else:
            return 0.0

        # --- Task-Specific Scoring with Robustness ---
        try:
            temp_model = model_inst.__class__(**params)

            if task in ["unsupervised", "clustering", "anomaly"]:
                if hasattr(temp_model, "fit_predict"):
                    labels = temp_model.fit_predict(X)
                else:
                    labels = temp_model.fit(X).predict(X)

                if len(np.unique(labels)) < 2:
                    return -1.0
                return silhouette_score(X, labels)
            else:
                if y is None:
                    return -1.0

                # Check if we are in a Time Series context
                is_ts = getattr(self.wrapper, "category", "").upper() == "TIME SERIES"
                cv_strategy = TimeSeriesSplit(n_splits=3) if is_ts else 3

                scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"
                # Use error_score=0.0 to prevent crashing trials on Radius errors
                scores = cross_val_score(temp_model, X, y, n_jobs=-1, cv=cv_strategy, scoring=scoring, error_score=0.0)
                final_score = np.mean(scores)
                return final_score if not np.isnan(final_score) else -1.0

        except Exception:
            return -1.0

    def tune(self, X, y=None):
        """
        Global entry point for initiating the optimization study.

        Returns:
            dict: The best hyperparameters discovered during the trials.
        """
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def callback(study, trial):
            print(f"--- Trial #{trial.number} Result (Neg Loss): {trial.value:.6f}")
            print(f"--- BEST Score so far: {study.best_value:.6f}")

        study.optimize(lambda trial: self.objective(trial, X, y), n_trials=self.n_trials, callbacks=[callback])
        try:
            return study.best_params
        except ValueError as e:
            print(f"Optimization did not converge: {e}")
            return {}
