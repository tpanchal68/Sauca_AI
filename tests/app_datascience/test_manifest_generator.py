import os
import json
import pytest
import ast
from src.utils.manifest_generator import extract_model_info, generate_model_manifest


@pytest.fixture
def temp_library_structure(tmp_path):
    """
    Creates a mock app_datascience/library structure using pytest's tmp_path.
    This simulates the supervised/classification hierarchy.
    """
    # Create the drawer and sub-drawer
    library_root = tmp_path / "library"
    sub_drawer_path = library_root / "supervised" / "classification"
    sub_drawer_path.mkdir(parents=True)

    # Create a valid wrapper file
    model_content = """
metadata = {
    "name": "Test Boosting Model",
    "family": "Gradient Boosting",
    "description": "A test wrapper for pytest."
}

class TestModelWrapper:
    pass

class BaseClass:
    pass
"""
    model_file = sub_drawer_path / "boosting_models.py"
    model_file.write_text(model_content)

    # Create an invalid/excluded file
    excluded_file = sub_drawer_path / "utils_helper.py"
    excluded_file.write_text("class Helper: pass")

    return library_root


def test_extract_model_info_valid(tmp_path):
    """Verify metadata and class name extraction using AST."""
    file_path = tmp_path / "test_model.py"
    content = """
metadata = {"name": "Causal Meta-Learners", "family": "Heterogeneous Effects"}
class CausalMetaLearnerWrapper:
    pass
"""
    file_path.write_text(content)

    meta, class_name = extract_model_info(str(file_path))

    assert meta["name"] == "Causal Meta-Learners"
    assert meta["family"] == "Heterogeneous Effects"
    assert class_name == "CausalMetaLearnerWrapper"


def test_extract_model_info_ignores_base_classes(tmp_path):
    """Ensure classes starting with 'Base' or not ending in 'Wrapper' are ignored."""
    file_path = tmp_path / "base_model.py"
    content = "class BaseWrapper: pass"
    file_path.write_text(content)

    _, class_name = extract_model_info(str(file_path))
    assert class_name is None


def test_generate_model_manifest_structure(temp_library_structure, tmp_path):
    """Validate the full manifest generation process and JSON schema."""
    output_json = tmp_path / "manifest.json"

    generate_model_manifest(str(temp_library_structure), str(output_json))

    assert output_json.exists()

    with open(output_json, 'r') as f:
        data = json.load(f)

    # Assert top-level structure
    assert "last_updated" in data
    assert len(data["drawers"]) == 1

    drawer = data["drawers"][0]
    assert drawer["id"] == "supervised"
    assert drawer["name"] == "Supervised Learning"

    # Assert sub-drawer logic
    sub_drawer = drawer["sub_drawers"][0]
    assert sub_drawer["id"] == "classification"
    assert sub_drawer["name"] == "Classification"

    # Assert functional group and model mapping
    group = sub_drawer["functional_groups"][0]
    assert group["group_name"] == "Gradient Boosting"
    assert group["models"][0]["id"] == "boosting_models"
    assert group["models"][0]["class_name"] == "TestModelWrapper"


def test_manifest_exclusion_logic(temp_library_structure, tmp_path):
    """Ensure excluded keywords and non-directory files are skipped."""
    output_json = tmp_path / "manifest_excluded.json"

    # Add an unauthorized top-level folder
    (temp_library_structure / "unauthorized_folder").mkdir()

    generate_model_manifest(str(temp_library_structure), str(output_json))

    with open(output_json, 'r') as f:
        data = json.load(f)

    # Unauthorized folder should not be in drawers
    drawer_ids = [d["id"] for d in data["drawers"]]
    assert "unauthorized_folder" not in drawer_ids

    # Check that utils_helper.py was ignored in functional groups
    models = data["drawers"][0]["sub_drawers"][0]["functional_groups"][0]["models"]
    model_ids = [m["id"] for m in models]
    assert "utils_helper" not in model_ids
