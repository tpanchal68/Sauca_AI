# app/blueprints/data_science_routes.py
import base64
import json
import os
import traceback
import uuid
from datetime import datetime, timezone

import numpy as np
from flask import (
    Blueprint,
    request,
    session,
    render_template,
    redirect,
    url_for,
    Response,
    stream_with_context,
    flash,
    send_from_directory,
    jsonify,
)

from src import db, scheduler

# New Architecture Imports
from src.app_datascience.services.gateway import DSGateway
from src.app_datascience.forms import AutoModelForm, ExpertModelForm
from src.app_datascience.pipe_engine import PipeEngine
from src.app_datascience.services.scheduler_service import (
    register_scheduler,
    delete_runtime_scheduler,
    background_prediction_task,
)
from src.db_crud import scheduler_crud
from src.db_crud.analysis_crud import save_single_inference
from src.db_crud.cache_crud import load_cached_dataframe
from src.models import ModelRunRecord, PipelineJob, ModelInferenceRow, ScheduleLog, PredictionSchedule

data_science_bp = Blueprint("data_science_bp", __name__)

# Global bridge for progress results
PROGRESS_STORE = {}


def format_projects_for_ui(raw_projects):
    """
    Helper to transform SQLAlchemy PipelineJob objects into a
    UI-ready list of dictionaries with extracted rule details.
    """
    projects = []
    for job in raw_projects:
        rule_details = []
        total_rules = 0
        history_entries = job.history.order_by("round_number").all()

        for h_entry in history_entries:
            try:
                round_rules = json.loads(h_entry.rules_json) if h_entry.rules_json else []
            except (ValueError, TypeError):
                round_rules = []
            total_rules += len(round_rules)

            for r in round_rules:
                func_raw = r.get("function", "transformation")
                func_display = func_raw.replace("_", " ").title()
                params = r.get("params", {})
                cols = params.get("subset_columns")

                if isinstance(cols, list) and len(cols) == 0:
                    target = "All Columns"
                elif not cols and "mappings" in params:
                    cols = [m.get("column") for m in params["mappings"] if m.get("column")]
                    target = ", ".join(cols) if cols else "Dataset"
                else:
                    target = ", ".join(cols) if isinstance(cols, list) else "Dataset"

                rule_details.append(f"Round {h_entry.round_number}: {func_display} on [{target}]")

        projects.append(
            {
                "job_id": job.job_id,
                "table_name": job.table_name,
                "updated_at": job.updated_at,
                "rule_count": total_rules,
                "rule_details": rule_details,
            }
        )
    return projects


@data_science_bp.route("/sc_creation", methods=["GET", "POST"])
def data_sc_creation():
    return render_template("data_science/ds-model-create-workbench.html")


@data_science_bp.route("/sc_data_ingest", methods=["GET", "POST"])
def data_sc_data_ingest():
    """
    Ingests data by utilizing the PipeEngine to reconstruct the dataframe.
    Redirects to Pipe Creation if no pipes are found.
    """
    print("Data Science Data Ingest...")
    engine = PipeEngine()
    preview_html = None
    selected_id = None

    # 1. Fetch released projects first to check for existence
    raw_projects = engine.get_released_projects()

    # 2. Redirect Logic: If no pipes exist, the user cannot ingest data
    if not raw_projects:
        flash("No Data Pipes detected. Please create and release a Data Pipe before starting an experiment.", "warning")
        return redirect(url_for("data_pipe_bp.data_pipe_creation"))

    if request.method == "POST":
        print("Received POST request...")
        selected_id = request.form.get("job_id")

        if selected_id:
            # Reconstruct: Replays transformation rules and caches the result
            engine.reconstruct_dataframe(selected_id)

            # Load: Retrieve the cleaned dataframe from the cache.
            cleaned_df = load_cached_dataframe(table_name=f"cache_{selected_id}")
            print("cleaned_df.head(): \n{}".format(cleaned_df.head()))
            print("cleaned_df.shape: {}".format(cleaned_df.shape))

            if cleaned_df is not None:
                session["active_job_id"] = selected_id
                # Generate a preview for the UI
                preview_html = cleaned_df.head(10).to_html(classes="table table-hover table-sm text-success small")
            else:
                preview_html = "<div class='alert alert-danger'>Data loading from cache failed.</div>"

    # 3. Format projects for the dropdown if they exist
    projects = format_projects_for_ui(raw_projects)

    return render_template(
        "data_science/data-ingest.html", projects=projects, preview_df=preview_html, selected_id=selected_id
    )


@data_science_bp.route("/launch_analysis/", methods=["GET", "POST"])
def launch_analysis():
    job_id = session.get("active_job_id")
    table_name = f"cache_{job_id}"
    cleaned_df = load_cached_dataframe(table_name=table_name)

    if cleaned_df is None:
        return redirect(url_for("data_science_bp.data_sc_data_ingest"))

    gateway = DSGateway()
    target_col = session.get("ml_target") or cleaned_df.columns[-1]

    # Calculate P-Values for the UI badges
    feature_stats_map = gateway.get_feature_stats_map(cleaned_df, target_col)
    # print("feature_stats_map: {}".format(feature_stats_map))

    column_groups = gateway.analyze_and_group_columns(cleaned_df)
    print("column_groups: {}".format(column_groups))
    expert_models = gateway.get_enriched_expert_models()
    column_names = cleaned_df.columns.tolist()

    auto_form = AutoModelForm()
    expert_form = ExpertModelForm()
    expert_form.model_class.choices = [(m["class_name"], m["friendly_name"]) for m in expert_models]
    expert_form.target_col.choices = [("None", "None")] + [(c, c) for c in column_names]
    expert_form.features.choices = [(c, c) for c in column_names]
    expert_form.date_col.choices = [("None", "None")] + [(c, c) for c in column_names]
    expert_form.treatment_col.choices = [("None", "None")] + [(c, c) for c in column_names]

    if request.method == "POST":
        # Store configuration in session to be picked up by stream_logs

        # 1. Retrieve and cast to int, defaulting to your standard 70/15 split
        train_pct = int(request.form.get("split_train", 70))
        val_pct = int(request.form.get("split_val", 15))

        # 2. Calculate the remainder for test
        # This ensures even if the user changes Train/Val, the logic remains sound.
        test_pct = 100 - (train_pct + val_pct)

        model_class = request.form.get("model_class")
        friendly_name = model_class.replace("_", " ").title()
        # Capture the actual task type from the UI
        # This will be 'unsupervised' for anomaly detection
        raw_task_type = request.form.get("task_type", "regression")
        # Capture the drawer for the Gateway safety net
        drawer_type = request.form.get("drawer_type", "supervised")

        session.update(
            {
                "ml_model_class": model_class,
                "ml_task": raw_task_type,  # Now stores 'unsupervised' or 'regression'
                "ml_drawer": drawer_type,  # Stores 'UNSUPERVISED LEARNING' etc.
                "ml_target": request.form.get("target_col"),
                "ml_features": request.form.getlist("features"),
                "ml_scaler_type": request.form.get("scaler_type"),
                "ml_date_col": request.form.get("date_col"),
                "ml_treatment": request.form.get("treatment_col"),
                "ml_split_train": train_pct,
                "ml_split_test": test_pct,
                "ml_split_val": val_pct,
            }
        )
        # Redirect to a page that will host the progress bar and call /stream_logs
        return redirect(url_for("data_science_bp.run_model_training"))

    return render_template(
        "data_science/ds-model-build.html",
        expert_form=expert_form,
        auto_form=auto_form,
        column_names=column_names,
        expert_models=expert_models,
        feature_stats_map=feature_stats_map,
        column_groups=column_groups,
        suggestions=[],
    )


@data_science_bp.route("/run_model_training")
def run_model_training():
    print("Running model training...")
    if not session.get("active_job_id"):
        return redirect(url_for("data_science_bp.data_sc_data_ingest"))
    return render_template("data_science/ds-model-progress.html")


@data_science_bp.route("/stream_logs")
def stream_logs():
    @stream_with_context
    def generate():
        job_id = session.get("active_job_id")
        gateway = DSGateway()
        table_name = f"cache_{job_id}"

        # 1. Pipeline Start
        yield f"data: {json.dumps({'percent': 10, 'stage': 'prep', 'msg': 'Initializing Orchestrator...'})}\n\n"

        # --- REPAIR: Reconstruct the payload correctly from the updated session ---
        payload = {
            # Use the specific class name (e.g., AnomalyDetectionWrapper)
            "job_id": job_id,
            "model_class": session.get("ml_model_class"),
            # Use the explicit task type (e.g., 'unsupervised')
            "task_type": session.get("ml_task"),
            # Pass the drawer (e.g., 'UNSUPERVISED LEARNING') for Gateway safety
            "drawer_type": session.get("ml_drawer"),
            "table_name": table_name,
            "target_col": session.get("ml_target"),
            "features": session.get("ml_features"),
            "scaler_type": session.get("ml_scaler_type"),
            "date_col": session.get("ml_date_col"),
            "treatment_col": session.get("ml_treatment"),
            "random_seed": 42,
            "split_settings": {
                "train": session.get("ml_split_train"),
                "test": session.get("ml_split_test"),
                "val": session.get("ml_split_val"),
            },
        }

        # 2. Data Preparation
        yield f"data: {json.dumps({'percent': 30, 'stage': 'prep', 'msg': 'Cleaning and Partitioning Dataset...'})}\n\n"

        try:
            # 3. Model Tuning
            yield f"data: {json.dumps({'percent': 50, 'stage': 'train', 'msg': 'Running Hyperparameter Optimization...'})}\n\n"

            # gateway.run_full_experiment now receives 'task_type': 'unsupervised'
            # This prevents the IsolationForest from being forced into regression mode.
            results = gateway.run_full_experiment(payload)

            # 4. Final Evaluation
            yield f"data: {json.dumps({'percent': 85, 'stage': 'eval', 'msg': 'Generating Performance Metrics...'})}\n\n"

            # 5. Registry & Completion
            PROGRESS_STORE[job_id] = results
            yield f"data: {json.dumps({'percent': 100, 'stage': 'save', 'msg': 'Model Logged to Registry Successfully!'})}\n\n"

        except Exception as e:
            import traceback

            print(traceback.format_exc())  # Print full error to console for debugging
            yield f"data: {json.dumps({'percent': 0, 'msg': f'Critical Error: {str(e)}'})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


@data_science_bp.route("/view_results")
def view_results():
    job_id = session.get("active_job_id")
    # Retrieve results from the global store populated by stream_logs
    results = PROGRESS_STORE.pop(job_id, None)
    # print("View results:", results)

    if not results:
        # Fallback to the latest entry in the Model Registry
        gateway = DSGateway()
        leaderboard_df = gateway.registry.get_leaderboard(session.get("ml_task"))
        if not leaderboard_df.empty:
            results = leaderboard_df.iloc[0].to_dict()
        else:
            return redirect(url_for("data_science_bp.launch_analysis"))

    return render_template("data_science/ds-model-results.html", results=results)


@data_science_bp.route("/leaderboard/")
def view_leaderboard():
    # 1. Fetch all models from the DB ordered by the most recent run
    # This replaces reading from registry.json
    all_models = ModelRunRecord.query.order_by(ModelRunRecord.created_at.desc()).all()

    # 2. Reconstruct the dictionary structure the template expects
    processed_data = []
    for m in all_models:
        try:
            # Parse JSON strings back into Python dictionaries/lists
            metrics = json.loads(m.summary_metrics) if m.summary_metrics else {}
            config = json.loads(m.config_params) if m.config_params else {}
            features = json.loads(m.feature_names) if m.feature_names else []
            splits = json.loads(m.split_settings_json) if m.split_settings_json else {}

            # Map DB fields to the keys used in ds-leaderboard.html
            processed_data.append(
                {
                    "timestamp": m.created_at.strftime("%Y-%m-%d %H:%M"),
                    "engine": m.engine,
                    "task": m.task_type,
                    "metrics": metrics,
                    "config": {
                        "random_seed": m.random_seed,
                        "split_settings": splits,
                        **config,  # Merge other config params
                    },
                    "feature_names": features,
                    "model_run_id": m.model_run_id,
                    "version": m.version,
                    "status": m.status,
                }
            )
        except Exception as e:
            print(f"Error processing model {m.model_run_id}: {e}")
            continue

    # 3. Categorize models into the groups used by the template
    context = {
        "classification": [x for x in processed_data if x["task"] == "classification"],
        "regression": [x for x in processed_data if x["task"] == "regression"],
        "clustering": [x for x in processed_data if x["task"] in ["clustering", "unsupervised"]],
    }

    return render_template("data_science/ds-leaderboard.html", **context)


@data_science_bp.route("/get-artifact/<model_run_id>/<filename>")
def serve_artifact(model_run_id, filename):
    """
    Acts as a secure bridge between the browser and your local HDD.
    Maps the model_run_id to its physical storage_path.
    """
    # Look up the physical folder path in the DB
    run = ModelRunRecord.query.filter_by(model_run_id=model_run_id).first_or_404()

    # Send the requested file (e.g., 'explanation.png' or 'detailed_results.json')
    return send_from_directory(run.storage_path, filename)


@data_science_bp.route("/model-release-center")
def model_release_center():
    """
    Displays all models grouped with their corresponding Data Pipe (Job).
    This is the view that uses radio buttons for selection.
    """
    print("--- DEBUG: Model-Release Center ---")

    # We use outerjoin so we don't lose models if a PipelineJob was deleted
    registry_entries = (
        db.session.query(ModelRunRecord, PipelineJob)
        .outerjoin(PipelineJob, ModelRunRecord.job_id == PipelineJob.job_id)
        .order_by(ModelRunRecord.created_at.desc())
        .all()
    )

    return render_template("data_science/ds-model-release.html", entries=registry_entries)


@data_science_bp.route("/process-model-release", methods=["POST"])
def process_model_release():
    """
    THE CENTRAL ENGINE: This handles the radio button submission.
    It identifies which model was selected, retires the old champion for
    that category, and promotes the new one.
    """
    # 1. Get the record ID from the radio button (name="selected_record_id")
    record_id = request.form.get("selected_record_id")

    if not record_id:
        flash("No model was selected. Please choose a model to promote.", "warning")
        return redirect(url_for("data_science_bp.model_release_center"))

    # 2. Find the specific model run record
    target_run = ModelRunRecord.query.get_or_404(record_id)

    try:
        # 3. GLOBAL CATEGORY MANAGEMENT:
        # We find any currently ACTIVE model that shares the same TASK TYPE
        # (e.g., Classification) and retire it to make room for the new one.
        ModelRunRecord.query.filter(
            ModelRunRecord.task_type == target_run.task_type,
            ModelRunRecord.is_active == 1,
            ModelRunRecord.id != record_id,
        ).update({"is_active": 0, "status": "retired"})

        # 4. PROMOTE THE NEW CHAMPION
        target_run.is_active = 1
        target_run.status = "champion"
        target_run.released_at = datetime.now(timezone.utc)

        db.session.commit()
        flash(f"Successfully promoted {target_run.model_run_id} to Production!", "success")

    except Exception as e:
        db.session.rollback()
        print(f"Promotion Error: {e}")
        flash(f"An error occurred during promotion: {str(e)}", "danger")

    return redirect(url_for("data_science_bp.model_release_center"))


@data_science_bp.route("/manage-models")
def manage_models():
    """
    Management hub to view all builds, access results, or perform CRUD.
    """
    # Fetch all records, most recent first
    all_models = ModelRunRecord.query.order_by(ModelRunRecord.created_at.desc()).all()

    return render_template("data_science/ds-model-inventory.html", models=all_models)


@data_science_bp.route("/view_model_detail/<model_run_id>")
def view_model_detail(model_run_id):
    """
    Historical view: Reconstructs the 'results' dict from the DB
    to reuse the ds-model-results.html template.
    """
    # 1. Fetch from Model Registry
    m = ModelRunRecord.query.filter_by(model_run_id=model_run_id).first_or_404()

    try:
        # 2. Parse stored JSON blobs
        metrics = json.loads(m.summary_metrics) if m.summary_metrics else {}
        config = json.loads(m.config_params) if m.config_params else {}

        # 3. Build the 'results' dictionary expected by your UI
        results = {
            "task": m.task_type,
            "engine": m.engine,
            "model_run_id": m.model_run_id,
            "model_name": f"{m.engine.replace('_', ' ').title()} (v{m.version})",
            "primary_metric_name": m.primary_metric_name,
            "primary_metric_value": m.primary_metric_value,
            "best_params": config,
            "feature_names": json.loads(m.feature_names) if m.feature_names else [],
            **metrics,  # This unpacks R2, MAE, feature_importance, etc.
        }

        # 4. Handle Plot (SHAP/Explanation)
        # We look for 'explanation.png' in the physical storage path
        plot_path = os.path.join(m.storage_path, "explanation.png")
        if os.path.exists(plot_path):
            with open(plot_path, "rb") as f:
                results["explanation_plot"] = base64.b64encode(f.read()).decode("utf-8")

        return render_template("data_science/ds-model-results.html", results=results)

    except Exception as e:
        flash(f"Error loading historical results: {str(e)}", "danger")
        return redirect(url_for("data_science_bp.manage_models"))


@data_science_bp.route("/delete-model/<int:model_id>", methods=["POST"])
def delete_model(model_id):
    model = ModelRunRecord.query.get_or_404(model_id)
    # logic to delete physical artifacts folder if needed
    db.session.delete(model)
    db.session.commit()
    flash(f"Model {model.model_run_id} removed.", "success")
    return redirect(url_for("data_science_bp.manage_models"))


@data_science_bp.route("/model-inference", methods=["GET"])
def model_inference():
    """
    Renders the inference page using only 'champion' models that are active.
    """
    # Filter for status='champion' and is_active=1
    champion_models = (
        db.session.query(ModelRunRecord, PipelineJob.table_name)
        .join(PipelineJob, ModelRunRecord.job_id == PipelineJob.job_id)
        .filter(ModelRunRecord.status == "champion", ModelRunRecord.is_active == 1)
        .all()
    )

    model_list = []
    for model, table_name in champion_models:
        model_list.append(
            {
                "id": model.model_run_id,
                "display_name": f"{table_name} - Champion ({model.engine.upper()} v{model.version})",
                "engine": model.engine,
            }
        )

    print("--- DEBUG: Model-List: {} ---".format(model_list))

    return render_template("data_science/ds-model-inference.html", models=model_list)


@data_science_bp.route("/api/inference/execute", methods=["POST"])
def execute_inference():
    gateway = DSGateway()
    engine = PipeEngine()  # We need the engine to reconstruct from source

    try:
        data = request.get_json()
        ui_model_id = data.get("model_id")

        # 1. Lookup the Champion Model Record
        model_record = ModelRunRecord.query.filter_by(model_run_id=ui_model_id).first()
        if not model_record:
            return jsonify({"status": "error", "message": "Model record not found"}), 404

        # 2. SOURCE RECONSTRUCTION (Bypassing Cache)
        # Reconstructs dataframe by re-fetching from source and re-applying history rules
        # We use model_record.job_id to find the correct PipelineJob
        df = engine.reconstruct_dataframe(model_record.job_id, use_cache=False)

        if df is None or df.empty:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Failed to reconstruct data from source for job {model_record.job_id}",
                    }
                ),
                404,
            )

        # 3. Delta Detection (Determine which rows haven't been predicted yet)
        # Note: ModelInferenceRow uses job_id as the primary link
        last_idx = (
            db.session.query(db.func.max(ModelInferenceRow.row_index)).filter_by(job_id=model_record.job_id).scalar()
        )

        start_idx = (last_idx + 1) if last_idx is not None else 0
        end_idx = len(df)

        if start_idx >= end_idx:
            return jsonify({"status": "success", "message": "Data is up to date.", "rows_processed": 0, "batch": []})

        # 4. Loop through new rows and run inference
        batch_output = []
        for i in range(start_idx, end_idx):
            prediction_data = gateway.predict_row_vector(
                model_run_id=model_record.model_run_id, storage_path=model_record.storage_path, df=df, target_index=i
            )

            # 5. Persist to ModelInferenceRow via centralized CRUD
            save_single_inference(
                job_id=model_record.job_id,
                row_index=i,
                predicted_val=prediction_data["predicted_value"],
                latent_data=prediction_data.get("latent_or_probs"),
            )

            prediction_data["row_index"] = i
            batch_output.append(prediction_data)

        # Commit the transaction for the new batch
        db.session.commit()

        return jsonify({"status": "success", "rows_processed": len(batch_output), "batch": batch_output})

    except Exception as e:
        db.session.rollback()
        import traceback

        print(traceback.format_exc())
        return jsonify({"status": "error", "message": str(e)}), 500


@data_science_bp.route("/inventory")
def model_inventory():  # This function name becomes the endpoint name
    from src.models import ModelRunRecord

    models = ModelRunRecord.query.order_by(ModelRunRecord.created_at.desc()).all()
    return render_template("data_science/ds-model-inventory.html", models=models)


@data_science_bp.route("/scheduler/dashboard")
def scheduler_dashboard():
    """Route to view all active and historical schedules."""
    schedules = PredictionSchedule.query.all()
    return render_template("data_science/scheduler_dashboard.html", schedules=schedules)


@data_science_bp.route("/scheduler/add", methods=["GET", "POST"])
def add_scheduled_job():

    if request.method == "POST":
        # Form values are captured the same way regardless of entry point
        name = request.form.get("NAME")
        job_id = request.form.get("JOB_ID")
        model_run_id = request.form.get("MODEL_RUN_ID")
        frequency = request.form.get("FREQUENCY")
        units = request.form.get("UNITS")

        new_sch = scheduler_crud.create_prediction_schedule(
            name=name,
            job_id=job_id,
            model_run_id=model_run_id,
            cron=f"{frequency} {units}",
            threshold=float(request.form.get("THRESHOLD", 0)),
        )

        register_scheduler(schedule_id=new_sch.id, cron_job_type="interval", frequency=frequency, units=units)
        return redirect(url_for("data_science_bp.scheduler_dashboard"))

    # Always fetch models to populate the unified dropdown
    available_models = (
        ModelRunRecord.query.filter_by(status="champion").order_by(ModelRunRecord.created_at.desc()).all()
    )

    return render_template("data_science/add_scheduled_job.html", available_models=available_models)


@data_science_bp.route("/scheduler/toggle/<int:id>", methods=["POST"])
def toggle_schedule(id):

    schedule = PredictionSchedule.query.get_or_404(id)

    # Toggle the active state
    schedule.is_active = not schedule.is_active
    db.session.commit()

    job_id = f"sch_{id}"
    try:
        if schedule.is_active:
            scheduler.resume_job(job_id)
            flash(f"Schedule {schedule.name} resumed.", "success")
        else:
            scheduler.pause_job(job_id)
            flash(f"Schedule {schedule.name} paused.", "warning")
    except Exception as e:
        # If the job isn't in memory for some reason, re-register it
        if schedule.is_active:
            # Fallback logic to re-add the job if it disappeared from memory
            register_scheduler(schedule.id, "interval", 1, "Hours")

    return redirect(url_for("data_science_bp.scheduler_dashboard"))


@data_science_bp.route("/scheduler/force-run/<int:id>", methods=["POST"])
def force_run_schedule(id):
    """
    Manually triggers the SchedulerService logic for testing.
    """

    try:
        # We call the background task directly.
        # It handles its own app_context and Service instantiation.
        background_prediction_task(id)
        flash(f"Manual execution triggered for Schedule ID {id}. Check logs for results.", "success")
    except Exception as e:
        flash(f"Manual execution failed: {str(e)}", "danger")

    return redirect(url_for("data_science_bp.scheduler_dashboard"))


@data_science_bp.route("/scheduler/delete/<int:id>", methods=["POST"])
def delete_schedule(id):
    # 1. Kill the task in memory immediately
    delete_runtime_scheduler(id)

    # 2. Use the CRUD helper to clean up DB
    scheduler_crud.delete_prediction_schedule(id)

    return redirect(url_for("data_science_bp.scheduler_dashboard"))
