# src/utils/manifest_generator.py
import os
import ast
import json
from datetime import datetime


def extract_model_info(file_path):
    """Uses AST to extract 'metadata' and the actual class name."""
    metadata = {}
    actual_class_name = None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            node = ast.parse(f.read())
        for statement in node.body:
            if isinstance(statement, ast.Assign):
                for target in statement.targets:
                    if isinstance(target, ast.Name) and target.id == "metadata":
                        try:
                            # Use literal_eval for safety; fall back to simple parsing if needed
                            metadata = ast.literal_eval(statement.value)
                        except:
                            pass
            if isinstance(statement, ast.ClassDef) and not statement.name.startswith("Base"):
                # ONLY pick up classes that follow the 'Wrapper' naming convention
                if statement.name.endswith("Wrapper"):
                    actual_class_name = statement.name
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
    return metadata, actual_class_name


def generate_model_manifest(library_root: str, output_path: str):
    manifest = {"last_updated": datetime.now().strftime("%Y-%m-%d"), "drawers": []}

    # UI configuration for Sidebar rendering
    ui_config = {
        "supervised": {"name": "Supervised Learning", "icon": "bi-cpu"},
        "unsupervised": {"name": "Unsupervised Learning", "icon": "bi-diagram-3-fill"},
        "nlp": {"name": "Natural Language (NLP)", "icon": "bi-chat-quote"},
        "timeseries": {"name": "Time Series", "icon": "bi-graph-up-arrow"},
        "deep_learning": {"name": "Deep Learning", "icon": "bi-layers-half"},
        "causal_inference": {"name": "Causal Inference", "icon": "bi-node-plus"},
        "reinforcement_learning": {"name": "Reinforcement Learning", "icon": "bi-controller"},
    }

    EXCLUDED_KEYWORDS = ["base", "utils", "engine", "__init__", "artifact", "cache", "simulator"]

    # 1. Scan for Drawers (Top level folders)
    for drawer_id in sorted(os.listdir(library_root)):
        drawer_path = os.path.join(library_root, drawer_id)
        if not os.path.isdir(drawer_path) or drawer_id not in ui_config:
            continue

        current_drawer = {
            "id": drawer_id,
            "name": ui_config[drawer_id]["name"],
            "icon": ui_config[drawer_id]["icon"],
            "sub_drawers": [],
        }

        # 2. Scan for Sub-Drawers (e.g., forecasting, extraction, agents)
        for sub_id in sorted(os.listdir(drawer_path)):
            sub_path = os.path.join(drawer_path, sub_id)

            if not os.path.isdir(sub_path):
                continue
            if sub_id in EXCLUDED_KEYWORDS or sub_id.startswith("__"):
                continue

            current_sub = {"id": sub_id, "name": sub_id.replace("_", " ").title(), "functional_groups": []}

            family_groups = {}

            # 3. Scan for Model Wrappers
            for model_file in sorted(os.listdir(sub_path)):
                if model_file.endswith(".py") and not any(k in model_file for k in EXCLUDED_KEYWORDS):
                    model_path = os.path.join(sub_path, model_file)
                    meta, class_name = extract_model_info(model_path)

                    if not class_name:
                        continue

                    model_id = model_file.replace(".py", "")
                    family_name = meta.get("family", "General")

                    if family_name not in family_groups:
                        family_groups[family_name] = {"group_name": family_name, "models": []}

                    family_groups[family_name]["models"].append(
                        {
                            "id": model_id,
                            "name": meta.get("name", model_id.replace("_", " ").title()),
                            "class_name": class_name,
                            "description": meta.get("description", ""),
                            "wrapper_module": f"src.app_datascience.library.{drawer_id}.{sub_id}.{model_id}",
                        }
                    )

            current_sub["functional_groups"] = list(family_groups.values())
            if current_sub["functional_groups"]:
                current_drawer["sub_drawers"].append(current_sub)

        if current_drawer["sub_drawers"]:
            manifest["drawers"].append(current_drawer)

    # Save to artifacts
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    print(f"Manifest successfully generated at: {output_path}")


if __name__ == "__main__":
    # Point to your 'src' directory structure
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_science_dir = os.path.join(base_dir, "app_datascience", "library")
    output_file = os.path.join(base_dir, "app_datascience", "artifacts", "manifest.json")

    generate_model_manifest(data_science_dir, output_file)
