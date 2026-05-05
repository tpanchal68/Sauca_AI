# src/app_datascience/library/management/model_manager.py
from datetime import datetime
from src import db
from src.models import ModelRegistry


class ModelManager:
    """
    Orchestrates the deployment and lifecycle status of machine learning models in Śauca.AI.

    This manager provides utilities to transition models through the production
    lifecycle (e.g., from 'experimental' to 'released'). It ensures system
    integrity by maintaining a single 'active' model per task type, preventing
    conflicting predictions in automated pipelines.
    """

    @staticmethod
    def promote_model_to_production(job_id):
        """
        Swaps the active production model for a specific task type (Atomic Update).

        This method acts as the 'Deployment' trigger. It manages the hand-off
        between training and inference by updating the ModelRegistry table
        state.

        Args:
            job_id (str): The unique identifier for the model run to be promoted.

        Returns:
            tuple: (bool, str) A success flag and a descriptive status message.

        Process:
        1. Validates the existence of the candidate model in the registry[cite: 9].
        2. Automatically deactivates the current live model for that specific
           task type (e.g., Anomaly Detection) to ensure a single source of truth.
        3. Stamps the new model with a 'released' status and 'active' flag.
        """
        # 1. Identify the candidate from the registry
        target = ModelRegistry.query.filter_by(job_id=job_id).first()
        if not target:
            return False, "Model entry not found in registry."

        try:
            # 2. Deactivate existing active model for this task type.
            # This 'Archive-on-Replace' logic prevents multiple models from
            # competing for the same inference requests.
            ModelRegistry.query.filter_by(task_type=target.task_type, is_active=True).update(
                {"is_active": False, "status": "archived"}
            )

            # 3. Promote new model to the 'Live' state
            target.status = "released"
            target.is_active = True
            target.released_at = datetime.utcnow()  # Track deployment time for audit logs

            db.session.commit()
            return True, f"Model {job_id} is now LIVE for {target.task_type}."
        except Exception as e:
            # Rollback ensures that if the promotion fails, the previous
            # model remains active, preventing a 'no-active-model' state[cite: 9].
            db.session.rollback()
            return False, str(e)
