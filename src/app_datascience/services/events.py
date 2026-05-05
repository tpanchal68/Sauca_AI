# src/app_datascience/services/events.py
"""
Event Monitoring Service for Śauca.AI.

This module configures listeners for the APScheduler to monitor the
lifecycle of background data science tasks, ensuring that job
completions and failures are logged and tracked.
"""

from apscheduler.events import EVENT_JOB_EXECUTED, EVENT_JOB_ERROR
from src import scheduler


def job_listener(event):
    """
    Interprets scheduler events to provide real-time status updates.

    This function is triggered automatically upon the completion or
    error of a scheduled job. It serves as the primary hook for
    updating job states within the Śauca.AI orchestration layer.

    Args:
        event (JobEvent): The event object containing job execution details,
            including the job_id and any associated exceptions.
    """
    if event.exception:
        # Future-proofing: This block can be extended to update the
        # ModelRunRecord status to 'failed' in the database.
        print(f"Job {event.job_id} failed.")
    else:
        # Confirms successful completion of the automated ML pipeline.
        print(f"Job {event.job_id} executed successfully.")


# Registering the listener for both successful executions and runtime errors.
scheduler.add_listener(job_listener, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
