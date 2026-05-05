# src/app_datascience/library/governance/cleanup.py
"""
Governance and Maintenance Utility for Śauca.AI.

This module provides automated cleanup services to keep the local filesystem
synchronized with the database registry, preventing 'storage bloat' from
failed or unregistered model runs.
"""

import os
import shutil
from src import db
from src.config import Config
from src.models import ModelRunRecord


def cleanup_orphaned_models():
    """
    Synchronizes the 'src/exports/models' directory with the ModelRunRecord database.

    Iterates through the local storage and identifies directories that do not
    have a corresponding entry in the database. These 'orphaned' folders—often
    left behind by crashed jobs or manual deletions from the UI—are
    recursively removed to free up disk space.

    Logic:
    1. Fetches all valid 'storage_path' entries from the database.
    2. Scans the 'src/exports/models' root directory.
    3. Deletes any run-level subdirectories not found in the database list.
    """
    # 1. Get all valid storage paths from the Database to establish a source of truth
    registered_paths = [os.path.abspath(m.storage_path) for m in ModelRunRecord.query.all()]

    # 2. Define the root models directory relative to 'src'
    base_models_dir = str(Config.MODELS_DIR)

    if not os.path.exists(base_models_dir):
        print(">>> Base models directory does not exist. Skipping.")
        return

    print(f">>> Scanning {base_models_dir} for orphaned folders...")

    deleted_count = 0

    # 3. Walk through individual job folders
    for job_id in os.listdir(base_models_dir):
        job_path = os.path.join(base_models_dir, job_id)
        if not os.path.isdir(job_path):
            continue

        # 4. Walk through specific run folders inside each job (e.g., versioned runs)
        for run_id in os.listdir(job_path):
            run_path = os.path.abspath(os.path.join(job_path, run_id))

            # Security Check: If the folder is NOT in our database list, it is considered an orphan
            if run_path not in registered_paths:
                print(f"--- Deleting orphaned run: {run_id}")
                try:
                    # Recursive removal of the model bundle and associated diagnostics
                    shutil.rmtree(run_path)
                    deleted_count += 1
                except Exception as e:
                    print(f"Error deleting {run_id}: {e}")

    print(f">>> Cleanup complete. Removed {deleted_count} orphaned directories.")
