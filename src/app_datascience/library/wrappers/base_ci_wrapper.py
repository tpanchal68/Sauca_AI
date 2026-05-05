# src/app_datascience/library/wrappers/base_ci_wrapper.py

import pandas as pd
import numpy as np
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class BaseCIWrapper(BaseDSWrapper):
    """
    Base class for Causal Inference models within Śauca.AI.

    Extends BaseDSWrapper to standardize the handling of Treatment (T),
    Outcome (Y), and Confounders/Features (X).
    """

    def __init__(self):
        """
        Initializes the Causal Inference wrapper with task-specific attributes.
        """
        super().__init__()
        self.task = "causal_inference"
        self.treatment_col = None
        self.outcome_col = None

    def prepare_causal_data(self, payload: dict):
        """
        Prepares the data specifically for causal analysis, including directory setup,
        smart filtering, and strict type casting for mathematical stability.

        Args:
            payload (dict): Configuration containing 'data', 'treatment_col',
                            'target_col', and 'features'.

        Returns:
            tuple: (X, T, Y) representing Features, Treatment, and Outcome arrays.

        Raises:
            ValueError: If no dataframe is provided or if type conversion fails.
        """
        # 1. INITIALIZE PATHS
        # Centralizes logs and artifacts in the modular src structure.
        self._setup_run_directories(payload)
        print("--- DEBUG: job_id: {}, run_id: {} ---".format(self.current_job_id, self.model_run_id))

        df = payload.get("data")
        self.treatment_col = payload.get("treatment_col")
        self.outcome_col = payload.get("target_col")
        selected_features = payload.get("features", [])

        if df is None:
            raise ValueError("No dataframe provided in payload['data']")

        # 2. SMART FILTERING & SELECTION
        # Ensures treatment and outcome are excluded from the feature set to avoid leakage.
        active_features = [f for f in selected_features if f not in [self.treatment_col, self.outcome_col]]

        # Keep a subset of the dataframe for processing
        working_df = df[[self.outcome_col, self.treatment_col] + active_features].copy()

        # 3. TYPE ENFORCEMENT
        # Crucial for the stability of numerical solvers in EconML or Scikit-Learn.
        try:
            # Treatment must be binary integer (0 or 1)
            working_df[self.treatment_col] = working_df[self.treatment_col].astype(int)
            # Outcome and Features must be float for mathematical operations
            working_df[self.outcome_col] = working_df[self.outcome_col].astype(float)
            for feat in active_features:
                working_df[feat] = working_df[feat].astype(float)
        except ValueError as e:
            print(f"--- ERROR: Data Conversion Failed. Ensure only numeric columns are selected. {e} ---")
            raise

        # 4. FINAL EXTRACTION (The CI Triple)
        Y = working_df[self.outcome_col].values
        T = working_df[self.treatment_col].values
        X = working_df[active_features].values

        # Store feature names for later interpretation (SHAP/Auditor)
        self.feature_names = active_features

        print(f"--- PREP COMPLETE: X shape {X.shape}, T shape {T.shape}, Y shape {Y.shape} ---")
        return X, T, Y
