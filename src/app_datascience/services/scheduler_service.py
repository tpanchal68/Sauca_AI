# src/app_datascience/services/scheduler.py
"""
Automated Inference Orchestration Service for Śauca.AI.

This module provides the SchedulerService, which automates the execution of
trained models against incoming data streams. It handles job scheduling,
delta detection for new rows, and automated alerting based on prediction
thresholds.
"""

import logging
import pandas as pd
from datetime import datetime
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_MISSED
from apscheduler.triggers.cron import CronTrigger

from src import db, scheduler
from src.models import PredictionSchedule, ScheduleLog, ModelRunRecord, ModelInferenceRow
from src.app_datascience.pipe_engine import PipeEngine
from src.app_datascience.services.gateway import DSGateway
from src.db_crud.analysis_crud import save_single_inference

logger = logging.getLogger(__name__)


class SchedulerService:
    """
    Manages the lifecycle of automated data science inference jobs.

    Coordinates the reconstruction of data via the PipeEngine and row-by-row
    inference via the DSGateway to keep predictions synchronized with
    new manufacturing or system logs.
    """

    def __init__(self):
        """Initializes the service with data pipeline and gateway components."""
        self.engine = PipeEngine()
        self.gateway = DSGateway()

    def execute_job(self, schedule_id):
        """
        The core execution logic for an automated background task.

        Replicates the manual inference process by:
        1. Resolving the active schedule and target champion model.
        2. Reconstructing the dataset from the original source.
        3. Identifying 'delta' rows that haven't been processed yet.
        4. Executing inference and persisting results.
        5. Triggering alerts if thresholds are exceeded.
        """
        schedule = PredictionSchedule.query.get(schedule_id)
        if not schedule or not schedule.is_active:
            logger.info(f"Schedule {schedule_id} is either missing or inactive. Skipping.")
            return

        # Initialize the log entry for auditability and UI feedback
        log_entry = ScheduleLog(schedule_id=schedule.id, status="RUNNING")
        db.session.add(log_entry)
        db.session.commit()

        try:
            # 1. Resolve the champion model record stored in the registry
            model_record = ModelRunRecord.query.filter_by(model_run_id=schedule.model_run_id).first()
            if not model_record:
                raise ValueError(f"Model record {schedule.model_run_id} not found.")

            # 2. Reconstruct the fresh dataframe directly from the source
            df = self.engine.reconstruct_dataframe(schedule.job_id, use_cache=False)
            if df is None or df.empty:
                raise ValueError(f"Failed to reconstruct data for job {schedule.job_id}")

            # 3. Delta Detection: Only process rows added since the last successful run
            last_idx = (
                db.session.query(db.func.max(ModelInferenceRow.row_index)).filter_by(job_id=schedule.job_id).scalar()
            )

            start_idx = (last_idx + 1) if last_idx is not None else 0
            end_idx = len(df)

            if start_idx >= end_idx:
                log_entry.status = "SUCCESS"
                log_entry.summary = "Data is up to date. 0 rows processed."
                schedule.last_run_at = datetime.now()
                return

            # 4. Sequential Execution: Perform inference on the new data segment
            latest_val = 0
            rows_processed = 0
            for i in range(start_idx, end_idx):
                prediction_data = self.gateway.predict_row_vector(
                    model_run_id=model_record.model_run_id,
                    storage_path=model_record.storage_path,
                    df=df,
                    target_index=i,
                )

                # 5. Persist each inference result for historical tracking
                save_single_inference(
                    job_id=schedule.job_id,
                    row_index=i,
                    predicted_val=prediction_data["predicted_value"],
                    latent_data=prediction_data.get("latent_or_probs"),
                )
                latest_val = prediction_data["predicted_value"]
                rows_processed += 1

            # 6. Status and Alerting Logic
            status = "SUCCESS"
            if schedule.alert_threshold and latest_val > schedule.alert_threshold:
                status = "ALERT_TRIGGERED"

            schedule.last_run_at = datetime.now()
            log_entry.status = status
            log_entry.prediction_value = latest_val
            log_entry.summary = f"Processed {rows_processed} new rows. Latest Pred: {latest_val:.4f}"

        except Exception as e:
            logger.error(f"Scheduler Error for ID {schedule_id}: {str(e)}")
            log_entry.status = "FAILED"
            log_entry.error_message = str(e)
            db.session.rollback()
        finally:
            db.session.commit()


def background_prediction_task(schedule_id):
    """
    Worker wrapper to ensure the background task runs within the Flask
    application context for database and configuration access.
    """
    with scheduler.app.app_context():
        service = SchedulerService()
        service.execute_job(schedule_id)


def register_scheduler(schedule_id, cron_job_type, frequency, units, start_date=None, end_date=None):
    """
    Registers a new automated job with the global APScheduler instance.
    Supports both 'interval' based runs and specific 'cron' patterns.
    """
    job_id = f"sch_{schedule_id}"
    frequency = int(frequency)
    run_now = datetime.now()

    if cron_job_type == "interval":
        interval_args = {units.lower(): frequency}
        scheduler.add_job(
            func=background_prediction_task,
            trigger="interval",
            id=job_id,
            args=[schedule_id],
            start_date=start_date or run_now,
            end_date=end_date,
            next_run_time=run_now,
            misfire_grace_time=7200,
            replace_existing=True,
            **interval_args,
        )
    else:
        # Default fallback to daily execution at noon
        scheduler.add_job(
            func=background_prediction_task,
            trigger="cron",
            hour="12",
            minute="0",
            id=job_id,
            args=[schedule_id],
            next_run_time=run_now,
            replace_existing=True,
        )
    return "Success"


def delete_runtime_scheduler(schedule_id):
    """Removes an active job from the scheduler's runtime registry."""
    try:
        scheduler.remove_job(id=f"sch_{schedule_id}")
        return "Success"
    except Exception:
        return "Failed"


def job_listener(event):
    """
    Global listener to log the success or failure of scheduled tasks,
    ensuring observability for background operations.
    """
    with scheduler.app.app_context():
        if event.code == EVENT_JOB_ERROR:
            logger.error(f"Job {event.job_id} failed: {event.exception}")
        else:
            logger.info(f"Job {event.job_id} executed successfully.")


# Event Registration
scheduler.add_listener(job_listener, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR | EVENT_JOB_MISSED)
