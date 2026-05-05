"""
Pipeline API Stubs & Execution Core

This module handles the synchronous execution of data pipelines within the
Śauca.AI framework. It manages database sessions for both the data cache
and job tracking, ensuring every transformation is logged and auditable.

Key Components:
1. DataFrame Retrieval: Safe ingestion from the SQL cache into Pandas.
2. Rule Orchestration: Mapping natural language rules to tool-based execution.
3. Job Lifecycle Management: Tracking 'PENDING', 'RUNNING', and 'COMPLETE' states.
"""

import uuid
import pandas as pd
from datetime import datetime
from sqlalchemy import text

# Internal Database & Tooling
from src.cache_db import get_db_session, load_df_into_db
from src.pipeline_db import get_db_pipe_session
from src.models import PipelineJob
from src.app_datapipe.data_manipulation.data_manipulation_tools import (
    DataCleansingTool,
    DataTransformationTool,
    DataInspectionTool,
)


def get_current_df(session, table_name):
    """
    Fetches the current DataFrame from the cache database.

    Args:
        session: Active SQLAlchemy session for the cache DB.
        table_name (str): Name of the SQL table to load.

    Returns:
        pd.DataFrame: Loaded data or an empty DataFrame if the table is missing.
    """
    query = text(f"SELECT * FROM {table_name}")
    try:
        df = pd.read_sql(query, session.connection())
        # Drop technical index columns to maintain data purity for ML
        if "index" in df.columns:
            df = df.drop(columns=["index"])
        return df
    except Exception as e:
        return pd.DataFrame()


def _execute_pipeline_steps(table_name, rules):
    """
    Applies cleansing and transformation rules sequentially.

    This internal helper maps rule names to static methods in the
    DataCleansing and DataTransformation tools.
    """
    with get_db_session() as session:
        df = get_current_df(session, table_name)

    if df.empty:
        raise RuntimeError(f"Source table '{table_name}' is empty or missing.")

    applied_rules = []
    for rule in rules:
        rule_name = rule.get("rule_name")
        params = rule.get("params", {})

        # Dynamic method resolution for governed tools
        if hasattr(DataCleansingTool, rule_name):
            method = getattr(DataCleansingTool, rule_name)
        elif hasattr(DataTransformationTool, rule_name):
            method = getattr(DataTransformationTool, rule_name)
        else:
            continue

        df = method(df, **params)
        applied_rules.append(rule_name)

    # Persist the transformed data back to the cache
    if applied_rules:
        with get_db_session() as session:
            load_df_into_db(df, table_name, session, if_exists="replace")

    return applied_rules


def create_pipeline(table_name, rules, analysis_type):
    """
    Initiates and executes a new pipeline job.

    Args:
        table_name (str): The target table for transformation.
        rules (list): List of rule dictionaries to apply.
        analysis_type (str): Metadata describing the goal (e.g., 'EDA', 'ML-Prep').

    Returns:
        str: A unique pipeline_id for status tracking.
    """
    pipeline_id = "pipe_" + uuid.uuid4().hex[:8]

    with get_db_pipe_session() as session:
        # Register the job for auditability
        job = PipelineJob(
            job_id=pipeline_id,
            table_name=table_name,
            analysis_type=analysis_type,
            status="PENDING",
            created_at=datetime.utcnow(),
        )
        session.add(job)
        session.commit()

        job.status = "RUNNING"
        session.commit()

        try:
            applied = _execute_pipeline_steps(table_name, rules)
            job.status = "COMPLETE"
            job.rules_applied = ", ".join(applied)
            session.commit()
        except Exception as e:
            job.status = "ERROR"
            job.error_message = str(e)
            session.commit()
            raise RuntimeError(f"Pipeline failed: {e}")

    return pipeline_id


def get_pipeline_status(pipeline_id):
    """
    Retrieves the status of a pipeline job from the data_pipe_db.
    """
    print(f">>>get_pipeline_status for ID: {pipeline_id}")

    with get_db_pipe_session() as session:
        job = session.query(PipelineJob).filter(PipelineJob.job_id == pipeline_id).one_or_none()

        if job:
            # Retrieve all stored data from the job record
            return {
                "status": job.status,
                "table_name": job.table_name,
                "analysis_type": job.analysis_type,
                "rules_applied": job.rules_applied,
                "error": job.error_message,
                "created_at": job.created_at.isoformat() if job.created_at else None,
                "updated_at": job.updated_at.isoformat() if job.updated_at else None,
            }
        else:
            return {"status": "NOT_FOUND", "error": f"Job ID {pipeline_id} not found."}
