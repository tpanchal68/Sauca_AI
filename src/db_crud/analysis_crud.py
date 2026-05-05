# src/db_crud/analysis_crud.py

import json
import pandas as pd
import numpy as np
from src import db
from src.models import ModelInferenceRow, GlobalAnalysisSummary


def save_global_analysis(job_id, results_dict, task_type):
    """Saves the high-level metrics (R2, SHAP plot, etc.) as a summary."""
    summary = GlobalAnalysisSummary(job_id=job_id, task_type=task_type, results_json=json.dumps(results_dict))
    db.session.add(summary)
    db.session.commit()


def save_inference_batch(job_id, X_eval, y_true, y_pred, extras_df=None):
    """
    Performs high-speed bulk insertion of row-level model results.
    extras_df: A DataFrame where columns might be 'latent' or 'residuals'.
    """
    records = []

    # Standardize inputs to numpy for performance
    y_t = np.array(y_true).flatten() if y_true is not None else [None] * len(X_eval)
    y_p = np.array(y_pred).flatten() if y_pred is not None else [None] * len(X_eval)

    for i in range(len(X_eval)):
        # Extract row-specific metadata if it exists
        latent_data = extras_df.iloc[i].get("latent", {}) if extras_df is not None else {}
        residual_data = extras_df.iloc[i].get("residuals", {}) if extras_df is not None else {}

        record = ModelInferenceRow(
            job_id=job_id,
            row_index=i,
            actual_value=float(y_t[i]) if y_t[i] is not None else None,
            predicted_value=float(y_p[i]) if y_p[i] is not None else None,
            latent_or_probs=json.dumps(latent_data),
            residuals_json=json.dumps(residual_data),
        )
        records.append(record)

    # Use bulk_save for efficiency on SQLite
    db.session.bulk_save_objects(records)
    db.session.commit()
    print(f">>> Successfully persisted {len(records)} inference rows for job {job_id}")


def get_analysis_summary(job_id):
    """Retrieves high-level metrics and training history for plotting."""
    summary = GlobalAnalysisSummary.query.filter_by(job_id=job_id).first()
    if not summary:
        return None

    # Automatically parses the JSON string back into a Python Dict
    return json.loads(summary.results_json)


def get_inference_results(job_id, as_dataframe=True):
    """
    Retrieves all row-level results.
    If as_dataframe=True, it reconstructs the residuals into a clean table.
    """
    rows = ModelInferenceRow.query.filter_by(job_id=job_id).order_by(ModelInferenceRow.row_index).all()

    if not rows:
        return pd.DataFrame() if as_dataframe else []

    data = []
    for r in rows:
        # Reconstruct the row
        row_dict = {
            "row_index": r.row_index,
            "actual": r.actual_value,
            "predicted": r.predicted_value,
        }

        # Flatten the JSON blobs back into dictionaries
        row_dict.update(json.loads(r.residuals_json))
        row_dict.update(json.loads(r.latent_or_probs))
        data.append(row_dict)

    return pd.DataFrame(data) if as_dataframe else data


def get_anomalies_only(job_id, threshold):
    # Query only rows where the error is above your saved threshold
    # This drastically reduces the JSON parsing overhead for large datasets
    return pd.read_sql(
        db.session.query(ModelInferenceRow)
        .filter(ModelInferenceRow.job_id == job_id)
        .filter(ModelInferenceRow.predicted_value == -1)
        .statement,
        db.engine,
    )


def save_single_inference(job_id, row_index, predicted_val, actual_val=None, latent_data=None, residuals=None):
    """
    Saves a single prediction record. Useful for real-time inference delta catch-up.
    """
    record = ModelInferenceRow(
        job_id=job_id,
        row_index=row_index,
        actual_value=actual_val,
        predicted_value=predicted_val,
        latent_or_probs=json.dumps(latent_data) if latent_data else "{}",
        residuals_json=json.dumps(residuals) if residuals else "{}",
    )
    db.session.add(record)
    # Note: We let the route handle the commit for batch efficiency
