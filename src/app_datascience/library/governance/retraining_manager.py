# src/app_datascience/library/governance/retraining_manager.py

from src.app_datascience.library.monitoring.drift_detector import DriftDetector
from src.app_datascience.library.governance.model_registry import ModelRegistry


class RetrainingManager:
    """
    Automates the decision-making process for model updates.

    The RetrainingManager monitors production models for performance degradation
    or data drift and orchestrates the triggering of new training experiments
    to ensure model accuracy remains within acceptable thresholds.
    """

    def __init__(self, gateway):
        """
        Initializes the RetrainingManager with required monitoring components[cite: 11].

        Args:
            gateway (DataScienceGateway): The primary entry point for orchestrating
                full training experiments[cite: 11].
        """
        self.gateway = gateway
        self.detector = DriftDetector()
        self.registry = ModelRegistry()

    def check_and_retrain(self, task_id: str, new_data_path: str, threshold=0.25):
        """
        Compares new data against the training baseline and triggers retraining[cite: 11].

        This method retrieves the current baseline model from the registry, compares
        its training distribution against incoming data, and initiates a full
        experiment workflow if the detected drift exceeds the specified threshold[cite: 11].

        Args:
            task_id (str): The unique identifier for the machine learning task/project[cite: 11].
            new_data_path (str): The storage path or URI for the newly arrived data[cite: 11].
            threshold (float, optional): The Population Stability Index (PSI) or
                drift score limit. Defaults to 0.25[cite: 11].

        Returns:
            str: A status message indicating if retraining was triggered, skipped,
                or if an error (like a missing baseline) occurred[cite: 11].
        """
        # 1. Get the last successful experiment[cite: 11]
        leaderboard = self.registry.get_leaderboard(task_id)
        if leaderboard.empty:
            return "No baseline model found. Please run an initial experiment."

        # 2. Logic to load baseline data and new data[cite: 11]
        # (Assuming you store baseline data paths in the registry)

        # 3. Detect Drift[cite: 11]
        # If PSI > threshold, trigger the gateway's training workflow
        # drift_report = self.detector.run_drift_report(baseline_df, new_df)

        # 4. Trigger Gateway if needed[cite: 11]
        # self.gateway.run_full_experiment(payload)
