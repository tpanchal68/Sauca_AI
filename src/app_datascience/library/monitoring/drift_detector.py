# src/app_datascience/library/monitoring/drift_detector.py
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


class DriftDetector:
    """
    Detects statistical divergence between training and production datasets.

    This tool is essential for monitoring the health of deployed models,
    identifying when incoming production data no longer matches the
    distribution the model was originally trained on.
    """

    def __init__(self, threshold=0.1):
        """
        Initializes the DriftDetector with a sensitivity threshold.

        Args:
            threshold (float): The baseline PSI threshold for alerting.
                Defaults to 0.1.
        """
        self.threshold = threshold

    def calculate_psi(self, expected, actual, buckets=10):
        """
        Calculates Population Stability Index (PSI).

        PSI quantifies how much a variable has shifted between two distributions.
        Interpretation:
        - PSI < 0.1: No significant change.
        - 0.1 <= PSI < 0.25: Slight change.
        - PSI >= 0.25: Significant drift detected.

        Args:
            expected (np.array or pd.Series): The baseline (training) data.
            actual (np.array or pd.Series): The current (production) data.
            buckets (int): Number of bins to use for the distribution. Defaults to 10.

        Returns:
            float: The calculated aggregate PSI score.
        """

        def scale_range(data, bins):
            """Normalizes data into histogram density."""
            return np.histogram(data, bins=bins)[0] / len(data)

        # Create bins based on expected data to ensure consistent comparison
        bins = np.linspace(expected.min(), expected.max(), buckets)
        expected_percents = scale_range(expected, bins)
        actual_percents = scale_range(actual, bins)

        # Avoid division by zero for logarithmic calculation
        expected_percents = np.clip(expected_percents, 0.0001, 1)
        actual_percents = np.clip(actual_percents, 0.0001, 1)

        # Standard PSI formula: (P(A) - P(B)) * ln(P(A) / P(B))
        psi_values = (expected_percents - actual_percents) * np.log(expected_percents / actual_percents)
        return np.sum(psi_values)

    def run_drift_report(self, train_df: pd.DataFrame, prod_df: pd.DataFrame):
        """
        Runs Kolmogorov-Smirnov (KS) tests and PSI analysis on all numeric columns.

        Automates the comparison of every numerical feature in the training set
        against its production counterpart, providing a granular report of
        where data shift is occurring.

        Args:
            train_df (pd.DataFrame): The original training dataset.
            prod_df (pd.DataFrame): The new production dataset for evaluation.

        Returns:
            dict: A mapping of feature names to their drift statistics, including
                p-values, PSI scores, and a categorized status.
        """
        report = {}
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            # KS Test: A non-parametric test of the equality of continuous distributions.
            # p-value < 0.05 suggests the samples come from different distributions.
            statistic, p_value = ks_2samp(train_df[col], prod_df[col])
            psi = self.calculate_psi(train_df[col], prod_df[col])

            report[col] = {
                "drift_detected": p_value < 0.05,
                "p_value": round(p_value, 4),
                "psi_score": round(psi, 4),
                "status": "Stable" if psi < 0.1 else "Warning" if psi < 0.25 else "Drift",
            }
        return report
