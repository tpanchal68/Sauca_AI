"""
Configuration Management Module

This module defines the environment-specific settings for Śauca.AI. It utilizes
the factory pattern to separate base, development, and production configurations.
Central to this module is the enforcement of the modular 'src' directory 
architecture and the automatic provisioning of required file system structures.
"""

import os
from pathlib import Path
from datetime import timedelta
from tzlocal import get_localzone


class Config:
    """
    Base configuration settings for Śauca.AI.

    This class handles path resolution relative to the project root, initializes
    required data directories, and sets default parameters for database URI,
    LLM integration, and task scheduling.
    """

    # Security: Default key for development; must be overridden in production
    SECRET_KEY = os.environ.get("SECRET_KEY", "default_secret_key_for_dev")

    # 1. Path Orchestration
    # BASEDIR resolves to the project root (the folder containing the 'src' directory)
    BASEDIR = Path(__file__).resolve().parent.parent

    # 2. Directory Structure (Enforcing modular src layout)
    SRC_DIR = BASEDIR / "src"
    MODELS_DIR = SRC_DIR / "exports" / "models"
    DATA_DIR = SRC_DIR / "data"
    UPLOADS_DIR = DATA_DIR / "uploads"

    # 3. Automated Provisioning
    # Ensures the platform's governed ecosystem is ready for data ingestion on boot
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    # Modular Logic Directories
    AGENTIC_DIR = SRC_DIR / "app_agentic"
    DATAPIPE_DIR = SRC_DIR / "app_datapipe"
    DATASCIENCE_DIR = SRC_DIR / "app_datascience"
    DASHBOARD_DIR = SRC_DIR / "app_viz"

    # Database Configuration (Multi-Database Bind Pattern)
    CACHE_DB_PATH = "cache_data.db"
    PIPELINE_DB_PATH = "sauca_data.db"
    SQLALCHEMY_DATABASE_URI = "sqlite:///" + PIPELINE_DB_PATH
    CACHE_DATABASE_URI = "sqlite:///" + CACHE_DB_PATH

    # SQLALCHEMY_BINDS separates core governed data from ephemeral cache data
    SQLALCHEMY_BINDS = {"cache": CACHE_DATABASE_URI}
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # AI & Observability Settings
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    SIMULATE_API = os.environ.get("SIMULATE_API", "True").lower() in ("true", "1", "t")
    VECTOR_DB_URL = os.environ.get("VECTOR_DB_URL", "in_memory_mock")

    # --- APScheduler Configuration ---
    # Used for background purification and model training tasks
    SCHEDULER_API_ENABLED = True
    SCHEDULER_TIMEZONE = str(get_localzone())


class DevelopmentConfig(Config):
    """
    Development environment configuration.

    Enables debugging features and relaxes cookie security for local 
    iteration cycles.
    """

    DEBUG = True
    SESSION_COOKIE_SECURE = False
    PERMANENT_SESSION_LIFETIME = timedelta(hours=1)


class ProductionConfig(Config):
    """
    Production environment configuration.

    Hardens the application for enterprise deployment by requiring HTTPS 
    and disabling debug modes. Secrets must be sourced from environment variables.
    """

    DEBUG = False
    SESSION_COOKIE_SECURE = True
