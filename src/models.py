"""
Śauca.AI Data Models

This module defines the SQLAlchemy ORM models for the Śauca.AI ecosystem.
It supports a multi-database architecture, separating persistent pipeline metadata
(sauca_data.db) from ephemeral system caching (cache.db).

The models are organized into three functional domains:
1. Pipeline Governance: Tracking data ingestion and iterative cleansing.
2. Machine Learning Registry: Managing model versions, metrics, and releases.
3. Automation & Scheduling: Orchestrating recurring inference tasks.
"""

from datetime import datetime
from src import db


class PipelineJob(db.Model):
    """
    Orchestrates the lifecycle of an asynchronous data pipeline.

    This model serves as the central authority for tracking data status,
    from initial ingestion ('TRANSFORMING') to final validation ('RELEASED').

    Attributes:
        job_id (str): Unique identifier for the pipeline process.
        status (str): Current execution state (e.g., PENDING, SUCCESS, FAILED).
        table_name (str): The name of the resulting table in the database.
        rules_applied (str): A JSON-serialized list of all cleansing rules applied.
        final_status (str): Governance state, marking the data as a 'RELEASED' asset.
        visibility (str): Access control flag (private or public).
    """

    __tablename__ = "pipeline_jobs"

    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(50), unique=True, nullable=False)
    status = db.Column(db.String(20), nullable=False, default="PENDING")
    table_name = db.Column(db.String(100), nullable=False)
    analysis_type = db.Column(db.String(100), nullable=True)
    rules_applied = db.Column(db.Text, nullable=True)
    error_message = db.Column(db.Text, nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationship to history records for auditability
    history = db.relationship("TransformationHistory", backref="pipeline_job", lazy="dynamic")

    final_status = db.Column(db.String(20), nullable=False, default="TRANSFORMING")
    visibility = db.Column(db.String(20), nullable=False, default="private")

    def __repr__(self):
        return f"<PipelineJob(job_id='{self.job_id}', status='{self.status}', table='{self.table_name}')>"


class PipelineSource(db.Model):
    """
    Records the technical origin of a pipeline's data source.

    Attributes:
        source_type (str): The origin format (e.g., 'file' or 'database').
        display_name (str): The user-friendly identifier of the source.
        source_config (str): JSON blob containing storage paths or DB connection details.
    """

    __tablename__ = "pipeline_sources"

    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(36), db.ForeignKey("pipeline_jobs.job_id"), nullable=False)
    source_type = db.Column(db.String(50), nullable=False)
    display_name = db.Column(db.String(255), nullable=False)
    source_config = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class TransformationHistory(db.Model):
    """
    Maintains an immutable audit trail of iterative data cleansing rounds.

    Each round of purification performed in the DataPipe is recorded here
    to ensure reproducibility of the 'Pure Data' asset.
    """

    __tablename__ = "transformation_history"

    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(50), db.ForeignKey("pipeline_jobs.job_id"), nullable=False)
    round_number = db.Column(db.Integer, nullable=False)
    rules_json = db.Column(db.Text, nullable=False)
    applied_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<TransformationHistory(job_id='{self.job_id}', round={self.round_number})>"

    __table_args__ = (db.UniqueConstraint("job_id", "round_number", name="_job_round_uc"),)


class CacheEntry(db.Model):
    """
    Ephemeral storage for system performance optimization.

    Note: This model utilizes the 'cache' bind_key to store data in the
    isolated cache.db, ensuring the main registry remains unpolluted.
    """

    __bind_key__ = "cache"
    __tablename__ = "cache_entries"
    key = db.Column(db.String(255), primary_key=True)
    value = db.Column(db.Text, nullable=False)
    expires_at = db.Column(db.DateTime, nullable=True)
    stored_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<CacheEntry {self.key}>"


class GlobalAnalysisSummary(db.Model):
    """
    High-level metrics storage for Machine Learning evaluations.

    Contains serialized JSON results including R2, Accuracy scores, and
    paths to visual SHAP plots.
    """

    __tablename__ = "global_analysis_summary"
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(50), db.ForeignKey("pipeline_jobs.job_id"), nullable=False)
    results_json = db.Column(db.Text)
    task_type = db.Column(db.String(20))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ModelInferenceRow(db.Model):
    """
    Unified granular storage for row-level model predictions.

    Acts as a 'Universal Store' that accommodates residuals for Regression,
    probabilities for Classification, and reconstruction errors for Anomaly Detection.
    """

    __tablename__ = "model_inference_rows"
    id = db.Column(db.Integer, primary_key=True)
    job_id = db.Column(db.String(50), db.ForeignKey("pipeline_jobs.job_id"), nullable=False)
    row_index = db.Column(db.Integer, nullable=False)
    actual_value = db.Column(db.Float)
    predicted_value = db.Column(db.Float)
    latent_or_probs = db.Column(db.Text)
    residuals_json = db.Column(db.Text)

    __table_args__ = (db.Index("idx_inference_lookup", "job_id", "row_index"),)


class ModelRunRecord(db.Model):
    """
    The Machine Learning Release Center Registry.

    This is the core governance model for model promotion. It tracks the
    versioning and active status of trained artifacts.

    Attributes:
        version (int): Incremental version number for models within the same group.
        status (str): Life-cycle status (candidate, release, archived).
        is_active (int): Flag (0 or 1) indicating if this is the 'Champion' model.
    """

    __tablename__ = "model_run_records"
    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    job_id = db.Column(db.String(100), nullable=False)
    group_id = db.Column(db.String(100), nullable=True)
    version = db.Column(db.Integer, default=1)
    model_run_id = db.Column(db.String(100), unique=True, nullable=False)
    storage_path = db.Column(db.String(255))
    task_type = db.Column(db.String(50))
    engine = db.Column(db.String(50))
    feature_names = db.Column(db.Text)
    random_seed = db.Column(db.Integer)
    split_settings_json = db.Column(db.Text)
    summary_metrics = db.Column(db.Text)
    config_params = db.Column(db.Text)
    primary_metric_name = db.Column(db.String(50))
    primary_metric_value = db.Column(db.Float)
    status = db.Column(db.String(20), default="candidate")
    is_active = db.Column(db.Integer, default=0)
    released_at = db.Column(db.DateTime, nullable=True)

    def __repr__(self):
        return f"<ModelRegistry {self.model_run_id} v{self.version}>"


class PredictionSchedule(db.Model):
    """
    User-defined automation orchestrator.

    Links a verified 'Pure Data' pipeline to a 'Champion' model for
    automated background inference.
    """

    __tablename__ = "prediction_schedules"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    job_id = db.Column(db.String(50), db.ForeignKey("pipeline_jobs.job_id"), nullable=False)
    model_run_id = db.Column(db.String(100), db.ForeignKey("model_run_records.model_run_id"), nullable=False)
    cron_expression = db.Column(db.String(50), nullable=False, default="0 0 * * *")
    alert_threshold = db.Column(db.Float, nullable=True)
    alert_email = db.Column(db.String(255), nullable=True)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_run_at = db.Column(db.DateTime, nullable=True)
    next_run_at = db.Column(db.DateTime, nullable=True)

    logs = db.relationship("ScheduleLog", backref="schedule", lazy=True, cascade="all, delete-orphan")

    def __repr__(self):
        return f"<PredictionSchedule '{self.name}' - Active: {self.is_active}>"


class ScheduleLog(db.Model):
    """
    Audit log for background task execution health.
    """

    __tablename__ = "schedule_logs"

    id = db.Column(db.Integer, primary_key=True)
    schedule_id = db.Column(db.Integer, db.ForeignKey("prediction_schedules.id"), nullable=False)
    run_at = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.String(20))
    summary = db.Column(db.Text)
    error_message = db.Column(db.Text, nullable=True)
    prediction_value = db.Column(db.Float, nullable=True)

    def __repr__(self):
        return f"<ScheduleLog {self.status} at {self.run_at}>"


class ModelRegistry(db.Model):
    """
    Database schema for the Śauca.AI Model Registry.

    This table serves as the permanent record for every training experiment
    conducted within the platform. It stores metadata, performance metrics,
    and pointers to the physical model artifacts stored on disk.
    """

    __tablename__ = "model_registry"

    id = db.Column(db.Integer, primary_key=True)
    model_run_id = db.Column(db.String(100), unique=True, nullable=False)
    engine = db.Column(db.String(100), nullable=False)  # e.g., 'XGBoost', 'AutoEncoder'
    task_type = db.Column(db.String(50))  # e.g., 'classification', 'unsupervised'

    # Storage and Versioning
    storage_path = db.Column(db.String(500))  # Physical location in src/exports/models[cite: 9]
    version = db.Column(db.String(20), default="1.0.0")

    # Experiment Metadata (Stored as JSON strings for flexibility)
    feature_names = db.Column(db.Text)  # List of features used during training
    summary_metrics = db.Column(db.Text)  # JSON blob of Accuracy, F1, Silhouette, etc.
    split_settings_json = db.Column(db.Text)  # Training/Test split parameters

    # Configuration
    random_seed = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        """Returns a readable representation of the model record."""
        return f"<ModelRegistry {self.model_run_id} - {self.engine}>"
