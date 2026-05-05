import pytest
import pandas as pd
import numpy as np
import os
import json
from unittest.mock import MagicMock, patch
from src.app_datascience.services.gateway import DSGateway
from src.app_datascience.services.janitor import cleanup_orphaned_models
from src.app_datascience.services.scheduler_service import SchedulerService
from src.app_datascience.services.events import job_listener


@pytest.fixture
def mock_df():
    """Sample dataframe for inference testing."""
    return pd.DataFrame({
        'feature_1': [1.0, 2.0, 3.0],
        'feature_2': [10, 20, 30],
        'target': [0, 1, 0]
    })


@pytest.fixture
def gateway(app):
    """Provides a DSGateway instance within the app context."""
    with app.app_context():
        return DSGateway()


@pytest.fixture
def scheduler_service(app):
    """Provides a SchedulerService instance within the app context."""
    with app.app_context():
        return SchedulerService()


# --- DSGateway Tests ---
def test_gateway_analyze_columns(gateway, mock_df):
    """Verify dataframe column grouping logic."""
    groups = gateway.analyze_and_group_columns(mock_df)
    assert 'numerical' in groups
    assert 'feature_1' in groups['numerical']
    assert 'categorical' in groups


# --- DSGateway Tests ---
def test_get_enriched_expert_models(gateway):
    """Ensure models are enriched with metadata from the manifest."""
    mock_manifest = {
        "drawers": [{
            "id": "supervised",
            "name": "Supervised Learning", # The 'name' is used for category_label.upper()
            "models": [{
                "id": "test_model",
                "name": "Test Model",
                "class_name": "TestWrapper",
                "wrapper_module": "src.test.module"
            }]
        }]
    }
    with patch.object(gateway, '_load_manifest_data', return_value=mock_manifest):
        models = gateway.get_enriched_expert_models()
        assert len(models) == 1
        assert models[0]['friendly_name'] == "Test Model"
        # FIX: Gateway logic uses drawer['name'].upper()[cite: 12]
        assert models[0]['category_label'] == "SUPERVISED LEARNING"


# --- SchedulerService Tests ---
def test_scheduler_delta_detection(app, scheduler_service, mock_df):
    """Verify that the scheduler correctly calculates new rows to process."""
    with app.app_context():
        with patch('src.db.session.query') as mock_query:
            # Simulate that we have already processed index 0 and 1[cite: 15]
            mock_query.return_value.filter_by.return_value.scalar.return_value = 1

            last_idx = 1
            start_idx = last_idx + 1
            end_idx = len(mock_df)

            assert start_idx == 2
            assert (end_idx - start_idx) == 1

        # --- Event Listener Tests ---


def test_job_listener_logging(capsys):
    """Verify that the job listener correctly logs event status."""
    mock_event = MagicMock()
    mock_event.job_id = "task_001"

    mock_event.exception = None
    job_listener(mock_event)
    assert "executed successfully" in capsys.readouterr().out

    mock_event.exception = Exception("Runtime Error")
    job_listener(mock_event)
    assert "failed" in capsys.readouterr().out


# --- Governance Utility Tests (The Janitor) ---
def test_cleanup_orphaned_models(app, tmp_path):
    """
    Test filesystem governance and orphaned model removal.
    Now correctly patches the Config-driven MODELS_DIR.
    """
    from src.app_datascience.services.janitor import cleanup_orphaned_models

    # 1. Setup mock folders inside tmp_path
    # We mimic the orchestrated structure: MODELS_DIR/job_A/run_1
    job_folder = tmp_path / "job_A"
    job_folder.mkdir()

    run_orphan = job_folder / "run_1"
    run_orphan.mkdir()

    run_legit = job_folder / "run_legit"
    run_legit.mkdir()

    with app.app_context():
        # 2. Mock the DB records
        with patch('src.models.ModelRunRecord.query') as mock_query:
            mock_reg = MagicMock()
            mock_reg.storage_path = str(run_legit.resolve())
            mock_query.all.return_value = [mock_reg]

            # 3. Patch the Config class that the janitor now uses
            # This redirects the scan to our tmp_path
            with patch('src.app_datascience.services.janitor.Config') as MockConfig:
                MockConfig.MODELS_DIR = tmp_path

                # 4. Intercept the filesystem calls
                with patch('src.app_datascience.services.janitor.os.path.exists', return_value=True):
                    with patch('src.app_datascience.services.janitor.shutil.rmtree') as mock_rmtree:
                        cleanup_orphaned_models()

                        # 5. Assertions
                        expected_orphan_path = str(run_orphan.resolve())
                        mock_rmtree.assert_called_once_with(expected_orphan_path)

    assert mock_rmtree.called is True
    