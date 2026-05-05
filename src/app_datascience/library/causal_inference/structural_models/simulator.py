"""
Intervention Simulator (Counterfactual Analysis)

This module provides the engine for simulating 'What-If' scenarios. 
By modifying specific input features and recalculating estimated treatment 
effects, it quantifies the potential uplift in outcomes. This is essential 
for proactive decision-making in manufacturing and hardware testing.
"""

import numpy as np
import pandas as pd

metadata = {
    "name": "Intervention Simulator",
    "family": "Counterfactual Analysis",
    "description": "Simulates 'What-If' scenarios by calculating the uplift in outcomes when specific features are modified.",
}


class CausalSimulator:
    """
    Simulates outcomes based on estimated treatment effects provided by a 
    causal model wrapper.
    """

    def __init__(self, causal_wrapper=None):
        """
        Initializes the simulator with a fitted causal model wrapper.

        Args:
            causal_wrapper (BaseCIWrapper, optional): A wrapper containing 
                the fitted Causal Meta-Learner model.
        """
        if causal_wrapper is None:
            self.wrapper = None
            print("Warning: Simulator initialized without a wrapper.")
        else:
            self.wrapper = causal_wrapper

    def simulate_intervention(self, X: pd.DataFrame, column_to_change: str, new_value: float):
        """
        Calculates the average change in effectiveness (uplift) when a specific 
        feature is modified across the dataset.

        Args:
            X (pd.DataFrame): The current baseline feature set.
            column_to_change (str): The specific feature/column to intervene upon.
            new_value (float): The hypothetical new value for that column.

        Returns:
            dict: A results payload containing the average uplift, the modified 
                  column, and the target value used for simulation.
        """
        # 1. Baseline Effect: Calculate the current 'Lift' given existing features
        baseline_lift = self.wrapper.model.effect(X)

        # 2. Modify features: Create a counterfactual world (X_cf)
        X_cf = X.copy()
        X_cf[column_to_change] = new_value

        # 3. New Effect: Calculate 'Lift' in the counterfactual state
        new_lift = self.wrapper.model.effect(X_cf)

        # 4. Uplift: Determine the mean difference between the two states
        return {
            "avg_uplift_in_effectiveness": np.mean(new_lift - baseline_lift),
            "column": column_to_change,
            "target_value": new_value,
        }
