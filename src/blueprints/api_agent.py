# app/blueprints/api_agent.py
import ast
import json
import os
import uuid
import pandas as pd
from flask import Blueprint, request, jsonify, current_app, session
from src.app_agentic.agent_core.llm_orchestrator import orchestrate_pipeline_call
from src.app_agentic.agent_core.pipeline_api_stubs import create_pipeline, get_pipeline_status

agent_bp = Blueprint("api_agent", __name__)


@agent_bp.route("/upload", methods=["POST"])
def upload_file():
    print(">>>upload_file")
    if "file" not in request.files:
        return jsonify({"message": "No file part"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"message": "No selected file"}), 400

    # Assume file reading logic handles CSV/Excel/etc. and returns a DataFrame
    try:
        # For simplicity, we assume CSV; use pandas.read_excel for others
        df = pd.read_csv(file)

        # Sanitize filename for use as a table name hint
        original_filename = os.path.splitext(file.filename)[0]
        # Generate a unique table name prefix to prevent clashes
        # unique_suffix = uuid.uuid4().hex[:6]
        # table_name_hint = f"{original_filename}_{unique_suffix}"
        table_name_hint = original_filename

    except Exception as e:
        return jsonify({"message": f"Error reading file: {str(e)}"}), 500

    api_context = {"user_id": session.get("user_id", str(uuid.uuid4())), "table_name": None}  # Ensure a user ID exists

    # Call the orchestrator to handle the data loading into the DB
    result = orchestrate_pipeline_call("", api_context, dataframe=df, table_name_hint=table_name_hint)
    # print("result type: {}".format(type(result)))
    # print("Convert back to dict using json.dumps...")
    result = json.loads(json.dumps(result))
    # print("result: {}".format(result))
    print(f"Type after json.loads: {type(result)}")  # <class 'dict'>

    if result.get("action") == "file_uploaded":
        # 🔑 FIX 1/2: Store the generated table name in the Flask session 🔑
        # This allows subsequent requests to know which table to query.
        session["table_name"] = result["table_name"]
        session["user_id"] = api_context["user_id"]  # Store user_id if new

        return jsonify({"response_type": "text", "message": result["message"], "table_name": result["table_name"]}), 200
    else:
        # Handle orchestrator error during upload phase
        return jsonify({"message": f"Upload processing failed: {result}"}), 500


@agent_bp.route("/prompt", methods=["POST"])
def handle_query():
    print(">>>handle_query")
    data = request.get_json()
    user_prompt = data.get("prompt", "")
    print("user_prompt: {}".format(user_prompt))
    current_table_name = session.get("table_name")
    print("current_table_name: {}".format(current_table_name))

    if not current_table_name and not ("upload" in user_prompt.lower() or "file" in user_prompt.lower()):
        return (
            jsonify({"response_type": "text", "message": "Please upload a file first to initialize the data context."}),
            400,
        )

    # Pass the context, including the retrieved table_name, to the orchestrator
    api_context = {
        "user_id": session.get("user_id"),
        "table_name": current_table_name,  # Pass the contextually relevant table name
    }

    print("Call the orchestrator (file_path is None for prompt requests)")
    try:
        result = orchestrate_pipeline_call(user_prompt, api_context)
    except Exception as e:
        current_app.logger.error(f"Orchestration Error: {e}")
        return (
            jsonify(
                {
                    "response_type": "text",
                    "message": f"❌ An unexpected internal error occurred during processing: {str(e)}",
                }
            ),
            500,
        )

    # --- Final Result Handling ---
    if isinstance(result, str):
        # Result is a direct text message (e.g., summary data)
        return jsonify({"response_type": "text", "message": result}), 200
    elif isinstance(result, dict):
        if result.get("action") == "review_rules":
            # The orchestrator detected rules and requests user confirmation
            return (
                jsonify(
                    {
                        "response_type": "pipeline_review",
                        "rules": result["rules"],
                        "analysis": result["analysis"],
                        "table_name": result["table_name"],
                    }
                ),
                200,
            )

        # Handle file_uploaded success (shouldn't happen here, but for completeness)
        elif result.get("action") == "file_uploaded":
            return jsonify({"response_type": "text", "message": result["message"]}), 200

        else:
            return jsonify({"response_type": "text", "message": "Unknown action result from orchestrator."}), 500

    return jsonify({"response_type": "text", "message": "I could not process that request."}), 500


@agent_bp.route("/initiate", methods=["POST"])
def initiate_pipeline():
    """NEW ROUTE: Receives approved rules from the client and starts the actual pipeline."""
    print("Initiating pipeline")
    data = request.get_json()
    rules = data.get("rules")
    analysis_type = data.get("analysis_type")
    table_name = data.get("table_name")  # Retrieve from payload, confirmed by user

    if not all([rules, table_name]):
        return jsonify({"message": "Missing rules or table context for pipeline initiation."}), 400

    try:
        pipeline_id = create_pipeline(table_name, rules, analysis_type)
        return (
            jsonify(
                {
                    "response_type": "pipeline_initiated",
                    "message": f"✅ **Pipeline Initiated!** Job ID: **{pipeline_id}**. The data transformation is complete and the cached table **{table_name}** has been updated.",
                    "pipeline_id": pipeline_id,
                }
            ),
            200,
        )

    except Exception as e:
        current_app.logger.error(f"Pipeline initiation failed: {e}")
        return (
            jsonify(
                {
                    "message": f"❌ An unexpected error occurred during pipeline execution. Check logs for details. Error: {str(e)}"
                }
            ),
            500,
        )


@agent_bp.route("/status/<pipeline_id>", methods=["GET"])
def get_status(pipeline_id):
    """Retrieves the status of a specific pipeline job."""
    print("Retrieving pipeline status")

    status_data = get_pipeline_status(pipeline_id)

    if status_data["status"] == "NOT_FOUND":
        return jsonify({"message": f"Pipeline ID {pipeline_id} not found."}), 404

    return jsonify(status_data), 200
