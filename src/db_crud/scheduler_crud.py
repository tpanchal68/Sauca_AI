# src/db_crud/scheduler_crud.py
from src import db
from src.models import PredictionSchedule, ScheduleLog
from datetime import datetime


def create_prediction_schedule(name, job_id, model_run_id, cron, threshold, email=None):
    """Creates a new record in the prediction_schedules table."""
    new_sch = PredictionSchedule(
        name=name,
        job_id=job_id,
        model_run_id=model_run_id,
        cron_expression=cron,
        alert_threshold=threshold,
        alert_email=email,
        is_active=True,
    )
    db.session.add(new_sch)
    db.session.commit()
    return new_sch


def get_all_schedules():
    """Returns all schedules ordered by creation date."""
    return PredictionSchedule.query.order_by(PredictionSchedule.created_at.desc()).all()


def get_schedule_by_id(schedule_id):
    """Fetches a single schedule or returns None."""
    return PredictionSchedule.query.get(schedule_id)


def update_schedule_status(schedule_id, is_active):
    """Toggles a schedule on or off."""
    sch = PredictionSchedule.query.get(schedule_id)
    if sch:
        sch.is_active = is_active
        db.session.commit()
    return sch


def delete_prediction_schedule(schedule_id):
    """Removes the schedule and (thanks to cascade) its logs."""
    sch = PredictionSchedule.query.get(schedule_id)
    if sch:
        db.session.delete(sch)
        db.session.commit()
        return True
    return False


def add_schedule_log(schedule_id, status, summary, prediction=None, error=None):
    """Adds an execution log entry."""
    log = ScheduleLog(
        schedule_id=schedule_id, status=status, summary=summary, prediction_value=prediction, error_message=error
    )
    db.session.add(log)
    db.session.commit()
    return log
