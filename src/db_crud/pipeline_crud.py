# src/db_crud/pipeline_crud.py

import json
import os
import uuid
from datetime import datetime

from flask import current_app
from werkzeug.utils import secure_filename

from src import db
from src.models import PipelineJob, TransformationHistory, PipelineSource


def create_pipeline_job_crud(table_name):
    """
    Explicitly creates a new job record or returns existing one.
    Ensures a job_id exists before source ingestion.
    """
    job = PipelineJob.query.filter_by(table_name=table_name, final_status="TRANSFORMING").first()
    if not job:
        job_id = os.urandom(16).hex()
        job = PipelineJob(job_id=job_id, table_name=table_name)
        db.session.add(job)
        db.session.commit()
    return job


def find_pipeline_job(table_name):
    """
    Finds the latest active job.
    """
    return (
        PipelineJob.query.filter_by(table_name=table_name, final_status="TRANSFORMING")
        .order_by(PipelineJob.created_at.desc())
        .first()
    )


def ingest_pipeline_source_crud(table_name, source_type, uploaded_file=None, db_config=None):
    """
    Handles physical ingestion and records metadata in PipelineSource.
    """
    job = find_pipeline_job(table_name)
    if not job:
        print(f"Error: No active job found for table '{table_name}'")
        return False

    display_name = ""
    config_data = {}

    print("source_type:", source_type)
    if source_type == "file" and uploaded_file:
        uploads_dir = current_app.config.get("UPLOADS_DIR")
        if not os.path.exists(uploads_dir):
            os.makedirs(uploads_dir, exist_ok=True)

        original_name = secure_filename(uploaded_file.filename)
        unique_name = f"{uuid.uuid4().hex[:8]}_{original_name}"
        storage_path = os.path.join(uploads_dir, unique_name)
        print(f"Storage path: {storage_path}")

        uploaded_file.save(storage_path)

        display_name = original_name
        config_data = {"storage_path": storage_path, "unique_name": unique_name, "original_filename": original_name}

    elif source_type == "database" and db_config:
        display_name = f"DB: {db_config.get('table')}"
        config_data = db_config

    source = PipelineSource.query.filter_by(job_id=job.job_id).first()
    if not source:
        source = PipelineSource(job_id=job.job_id)

    source.source_type = source_type
    source.display_name = display_name
    source.source_config = json.dumps(config_data)

    db.session.add(source)
    db.session.commit()
    return True


def save_transformation_rules_crud(table_name, rules_config, round_number):
    """
    Saves the applied rules to the database with the round number
    and updates the master rules_applied field.
    """
    job = find_pipeline_job(table_name)

    # Check if this round was already recorded
    existing_history = TransformationHistory.query.filter_by(job_id=job.job_id, round_number=round_number).first()

    if existing_history:
        history_record = existing_history
    else:
        history_record = TransformationHistory(job_id=job.job_id, round_number=round_number)

    history_record.rules_json = json.dumps(rules_config)
    db.session.add(history_record)
    db.session.flush()  # Ensure it's in the session for the rebuild

    # Rebuild the job's overall rules_applied field from all history records
    all_history = (
        TransformationHistory.query.filter_by(job_id=job.job_id).order_by(TransformationHistory.round_number).all()
    )

    all_rules = []
    for h in all_history:
        all_rules.extend(json.loads(h.rules_json))

    # This ensures sequence is correct in the master rules_applied field
    job.rules_applied = json.dumps(all_rules)
    job.updated_at = datetime.utcnow()

    db.session.add(job)
    db.session.commit()
    print(f"DB SAVE: Rules for '{table_name}' Round {round_number} saved.")
    return True


def finalize_pipeline_release_crud(table_name, visibility):
    """
    Finalizes the pipeline, setting status and visibility in the persistent DB.
    """
    # Now find_pipeline_job is available locally in the same file
    job = find_pipeline_job(table_name)

    job.final_status = "RELEASED"
    job.status = "COMPLETED"
    job.visibility = visibility
    job.updated_at = datetime.utcnow()

    db.session.add(job)
    db.session.commit()
    print(f"DB UPDATE: Pipeline '{table_name}' set to RELEASED and {visibility.upper()}.")
    return True


def get_all_pipelines_crud():
    """
    Fetches all pipeline jobs from the persistent database.
    Used for displaying the workbench list.
    """
    return PipelineJob.query.order_by(PipelineJob.created_at.desc()).all()


def delete_pipeline_crud(table_name):
    """
    1. Finds the job.
    2. Identifies source via PipelineSource.
    3. Deletes physical file if source_type is 'file'.
    4. Cleans up all DB records (Source, History, Job).
    """
    job = PipelineJob.query.filter_by(table_name=table_name).first()
    if job:
        # 1. Physical File Cleanup via PipelineSource
        source = PipelineSource.query.filter_by(job_id=job.job_id).first()
        if source and source.source_type == "file":
            try:
                config = json.loads(source.source_config)
                file_path = config.get("storage_path")

                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"FILE DELETED: {file_path}")
            except Exception as e:
                print(f"Physical file deletion failed: {e}")

        # 2. Database Cleanup
        # Delete Source first due to Foreign Key
        if source:
            db.session.delete(source)

        # Delete Transformation History
        TransformationHistory.query.filter_by(job_id=job.job_id).delete()

        # Delete the Main Job
        db.session.delete(job)
        db.session.commit()
        return True
    return False
