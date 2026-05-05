"""
Causal Meta-Learners Framework

This module provides a unified wrapper for Conditional Average Treatment Effect (CATE) 
estimation using the EconML library. It implements S-Learner, T-Learner, and X-Learner 
frameworks, allowing for the estimation of heterogeneous treatment effects in complex 
datasets, such as manufacturing test analytics or semiconductor yield analysis.

Key Features:
- Integration with Scikit-learn base learners (RandomForest).
- Automated hyperparameter tuning via Optuna-based HyperTuner.
- Intervention simulation to predict outcome uplift based on feature changes.
"""

import pandas as pd
import numpy as np
from econml.metalearners import TLearner, XLearner, SLearner
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV

from src.app_datascience.library.causal_inference.structural_models.simulator import CausalSimulator
from src.app_datascience.library.utilities.hyper_tuner import HyperTuner
from src.app_datascience.library.wrappers.base_ci_wrapper import BaseCIWrapper

metadata = {
    "name": "Causal Meta-Learners",
    "family": "Heterogeneous Effects",
    "description": "Estimates Conditional Average Treatment Effects (CATE) using S, T, and X-Learner frameworks via EconML. Both T and Y numerical columns.",
}


class CausalMetaLearnerWrapper(BaseCIWrapper):
    """
    A wrapper class for EconML Meta-Learners that handles the lifecycle of 
    causal inference estimation.
    """

    def __init__(self):
        """Initializes the wrapper with specific engine and model placeholders."""
        super().__init__()
        self.engine = "econml_metalearners"
        self.model = None

    def _get_registry(self, model_id, params=None):
        """
        Registry for Meta-Learners with support for hyperparameter injection.

        Args:
            model_id (str): The identifier for the learner ('t_learner', 's_learner', 'x_learner').
            params (dict, optional): Hyperparameters for the base RandomForestRegressor.

        Returns:
            object: An initialized EconML learner instance.
        """
        # Default parameters or those passed from the gateway/payload
        rf_params = (
            params if params else {"n_estimators": 100, "max_depth": 5, "min_samples_leaf": 10, "random_state": 42}
        )

        # Initialize the base learner with tuned parameters
        rf = RandomForestRegressor(**rf_params)

        registry = {
            "t_learner": TLearner(models=rf),
            "s_learner": SLearner(overall_model=rf),
            "x_learner": XLearner(models=rf),
        }
        return registry.get(model_id, registry["t_learner"])

    def run(self, payload: dict, df=None) -> dict:
        """
        Executes the Causal Inference pipeline including preprocessing, tuning, 
        training, and simulation.

        Args:
            payload (dict): Configuration for the run, containing target_col, 
                           treatment_col, and tuning parameters.
            df (pd.DataFrame, optional): The input dataset.

        Returns:
            dict: An evaluation scorecard containing treatment effects, simulation 
                  insights, and model diagnostics.
        """
        target_col = payload.get("target_col")
        treatment_col = payload.get("treatment_col")
        rs = payload.get("random_seed", 42)
        learner_type = payload.get("params", {}).get("learner_type", "t_learner")

        # --- PHASE 1: PREPROCESSING ---
        with self.timer.record("data_preprocessing"):
            # Use BaseCIWrapper logic to split into X, T, Y
            if df is not None:
                payload["data"] = df
            X, T, Y = self.prepare_causal_data(payload)

            # Ensure proper types for EconML math
            X = X.astype(float)
            T = T.astype(int)
            Y = Y.astype(float)

        # --- PHASE 2: HYPERPARAMETER TUNING ---
        with self.timer.record("hyperparameter_tuning"):
            # Optimize the base regressor to improve causal estimation accuracy
            self.model = RandomForestRegressor(random_state=rs)
            self.engine = "tree"  # Directs HyperTuner to the correct search space

            tuner = HyperTuner(self, n_trials=payload.get("n_trials", 15), seed=rs)
            best_params = tuner.tune(X, Y)

        # --- PHASE 3: FINAL TRAINING ---
        with self.timer.record("final_training"):
            # Fit the selected causal learner using optimized base components
            self.model = self._get_registry(learner_type, params=best_params)
            self.model.fit(Y, T, X=X)
            self.is_fitted = True

        # --- EVALUATION & DIAGNOSTICS ---
        with self.timer.record("evaluation"):
            # Calculate the Conditional Average Treatment Effect (CATE)
            cate_estimates = self.model.effect(X)
            mean_effect = float(np.mean(cate_estimates))

            evaluation = {
                "Accuracy": round(mean_effect, 4),
                "Mean Treatment Effect": round(mean_effect, 4),
                "Effect Std Dev": round(float(np.std(cate_estimates)), 4),
                "best_params": best_params,
                "task": "causal_inference",
                "sample_results": pd.DataFrame(
                    {"Observed_Outcome": Y[:10], "Treatment": T[:10], "Estimated_Effect": cate_estimates[:10]}
                ).to_dict(orient="records"),
            }

        # --- PHASE 4: SIMULATION ---
        with self.timer.record("simulation"):
            try:
                # Perform a hypothetical intervention to predict performance uplift
                sim = CausalSimulator(causal_wrapper=self)

                if self.feature_names:
                    intervene_col = self.feature_names[0]
                    X_df = pd.DataFrame(X, columns=self.feature_names)

                    # Simulate a 10% increase from the feature mean
                    mean_val = X_df[intervene_col].mean()
                    sim_results = sim.simulate_intervention(
                        X_df, column_to_change=intervene_col, new_value=mean_val * 1.1
                    )

                    uplift_key = "average_uplift" if "average_uplift" in sim_results else "avg_uplift_in_effectiveness"

                    evaluation["simulation_insight"] = {
                        "column": intervene_col,
                        "uplift": round(float(sim_results[uplift_key]), 4),
                    }
            except Exception as e:
                print(f"--- Simulation Insight Failed: {e} ---")
                evaluation["simulation_insight"] = None

        # --- SAVING ---
        # Persist the fitted model and evaluation scorecard to disk
        self.save_model(evaluation)

        return evaluation