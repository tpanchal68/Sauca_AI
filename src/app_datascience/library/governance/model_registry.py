# src/app_datascience/library/governance/model_registry.py
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from src import db
from src.models import ModelRunRecord


class ModelRegistryEncoder(json.JSONEncoder):
    """
    Custom JSON Encoder for Data Science metadata.

    Standard JSON libraries cannot serialize NumPy types, sets, or frozensets
    (often used in Association Rules). This encoder ensures that metrics
    and configurations are correctly converted to serializable formats.
    """

    def default(self, obj):
        """
        Overrides the default encoder to handle specialized types.

        Args:
            obj: The object to serialize.

        Returns:
            The serializable representation of the object[cite: 10].
        """
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32, np.integer)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32, np.floating)):
            return float(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


class ModelRegistry:
    """
    Centralized governance for all workbench models[cite: 10].

    Tracks performance history, versioning, and configurations using
    SQLAlchemy to sync with the ModelRunRecord table[cite: 10]. This allows
    the platform to maintain a persistent audit trail of all experiments[cite: 10].
    """

    def __init__(self):
        """Initializes the ModelRegistry[cite: 10]."""
        pass

    def log_experiment(self, wrapper, metrics: dict):
        """
        Persists metadata and metrics to the ModelRunRecord table[cite: 10].

        This method extracts job details, task types, feature names, and performance
        summaries from a model wrapper and its associated metrics dictionary[cite: 10].
        It handles both new record creation and updates to existing run IDs[cite: 10].

        Args:
            wrapper (BaseWrapper): The Śauca.AI wrapper containing model metadata[cite: 10].
            metrics (dict): Comprehensive evaluation metrics, including accuracy/r2,
                split settings, and sample results[cite: 10].

        Raises:
            Exception: If the database session commit fails, it performs a rollback
                and re-raises the error[cite: 10].
        """
        print(f">>> Recording Model Run: {wrapper.model_run_id}")

        # 1. Check if this specific run ID already exists in the DB[cite: 10]
        existing_run = ModelRunRecord.query.filter_by(model_run_id=wrapper.model_run_id).first()

        if existing_run:
            print(f">>> Run {wrapper.model_run_id} already exists. Updating record instead of inserting.")
            record = existing_run
        else:
            print(f">>> Creating new record for {wrapper.model_run_id}")
            record = ModelRunRecord(model_run_id=wrapper.model_run_id)
            db.session.add(record)

        # 2. Extract specific blocks[cite: 10]
        splits = metrics.get("split_settings", {})

        # Filter out heavy HTML/Plots for the summary string to keep DB records lightweight[cite: 10]
        summary_stats = {
            k: v
            for k, v in metrics.items()
            if isinstance(v, (int, float, str)) and k not in ["sample_results", "audit_plots", "split_settings"]
        }

        # 3. Map all fields to the SQLAlchemy model[cite: 10]
        record.job_id = getattr(wrapper, "current_job_id", "unknown")
        record.group_id = getattr(wrapper, "group_id", record.job_id)
        record.version = getattr(wrapper, "current_version", 1)
        record.storage_path = wrapper.run_dir
        record.task_type = wrapper.task
        record.engine = wrapper.engine
        record.feature_names = json.dumps(getattr(wrapper, "feature_names", []), cls=ModelRegistryEncoder)

        # Save data splitting parameters for reproducibility[cite: 10]
        record.split_settings_json = json.dumps(splits, cls=ModelRegistryEncoder)

        record.summary_metrics = json.dumps(summary_stats, cls=ModelRegistryEncoder)
        record.primary_metric_name = "accuracy" if wrapper.task == "classification" else "r2"
        record.primary_metric_value = float(metrics.get("accuracy") or metrics.get("r2") or 0.0)
        record.status = "candidate"

        try:
            db.session.commit()
            print(">>> Database sync complete.")
        except Exception as e:
            db.session.rollback()
            print(f">>> Critical Error: {e}")
            raise e

    def get_raw_runs(self):
        """
        Retrieves all registry entries from the database[cite: 10].

        Returns:
            list: A list of ModelRunRecord objects sorted by creation date (descending)[cite: 10].
        """
        return ModelRunRecord.query.order_by(ModelRunRecord.created_at.desc()).all()
