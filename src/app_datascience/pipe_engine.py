# src/app_datascience/pipe_engine.py

import pandas as pd
import json
import os
from src import db
from src.app_datapipe.library.transformations import TransformationLibrary
from src.db_crud.cache_crud import cache_dataframe, load_cached_dataframe
from src.db_crud.pipeline_crud import get_all_pipelines_crud
from src.models import PipelineJob, PipelineSource


class PipeEngine:
    """
    Universal Engine supporting File (CSV, Excel) and DB sources.
    Replays transformation rules to ensure data consistency.
    """

    def get_released_projects(self):
        """Reuses pipeline_crud to fetch only RELEASED projects."""
        all_jobs = get_all_pipelines_crud()
        return [job for job in all_jobs if job.final_status == "RELEASED"]

    def _load_raw_data(self, source_record) -> pd.DataFrame:
        """
        Loads data based on source_type from physical storage or database.
        """
        config = json.loads(source_record.source_config)
        s_type = source_record.source_type

        if s_type == "file":
            path = config.get("storage_path")
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Source file not found at {path}")

            ext = os.path.splitext(path)[1].lower()
            if ext == ".csv":
                return pd.read_csv(path)
            elif ext in [".xlsx", ".xls"]:
                return pd.read_excel(path)
            return pd.read_csv(path)

        elif s_type == "database":
            table_name = config.get("table")
            query = f"SELECT * FROM {table_name}"
            return pd.read_sql(query, db.engine)

        raise ValueError(f"Unsupported source type: {s_type}")

    def reconstruct_dataframe(self, job_id, use_cache=True):
        """
        Replays the transformation history for the selected project.
        If use_cache=True, checks cache.db first.
        If use_cache=False, performs a full reconstruction from original source.
        """
        table_name = f"cache_{job_id}"

        # 1. Optional Cache Check (for Training/Fast UI previews)
        if use_cache:
            cached_df = load_cached_dataframe(table_name=table_name)
            if cached_df is not None:
                print(f"--- Cache Hit for {job_id}. Returning cached data. ---")
                return cached_df

        print(f"--- Cold Reconstruction started for Job: {job_id} ---")

        # 2. Fetch the Job and Source Metadata
        job = PipelineJob.query.filter_by(job_id=job_id).first()
        source_record = PipelineSource.query.filter_by(job_id=job_id).first()

        if not job or not source_record:
            print(f"Error: Job {job_id} or source record missing.")
            return None

        # 3. Ingest from original source
        df = self._load_raw_data(source_record)

        # 4. Iterate through Transformation Rounds
        history_entries = job.history.order_by("round_number").all()

        for entry in history_entries:
            try:
                rules_list = json.loads(entry.rules_json) if entry.rules_json else []
                for rule_config in rules_list:
                    try:
                        # Use TransformationLibrary to apply cleaning rules
                        df = TransformationLibrary.apply_rule(df, rule_config)
                    except Exception as rule_err:
                        print(f"Error executing rule {rule_config.get('function')}: {rule_err}")
                        continue
            except Exception as round_err:
                print(f"Failed to parse Round {entry.round_number}: {round_err}")
                continue

        # 5. Refresh cache for performance on next call
        try:
            cache_dataframe(
                df=df, table_name=table_name, if_exists="replace", expires_in_seconds=3600  # Stays alive for 1 hour
            )
            print(f"Reconstructed data for {job_id} successfully persisted to cache.")
        except Exception as e:
            print(f"Failed to update cache: {e}")

        return df
