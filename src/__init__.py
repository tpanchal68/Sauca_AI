"""
Śauca.AI Application Factory

This module implements the Flask Application Factory pattern, serving as the 
central orchestrator for the Śauca.AI platform. It initializes core extensions 
(Database, Security, Scheduling) and dynamically registers modular blueprints 
for the DataPipe, Data Science, and Visualization engines.

The initialization logic ensures environment-specific configurations are applied 
to maintain "environment purity" across development and production stages.
"""

import os
from flask import Flask
from flask_wtf import CSRFProtect
from flask_sqlalchemy import SQLAlchemy
from flask_apscheduler import APScheduler
from src.config import DevelopmentConfig, ProductionConfig
from src.extensions import rag_client

# Initialize core shared extensions
db = SQLAlchemy()
csrf = CSRFProtect()
scheduler = APScheduler()

# Determine environment-specific configuration
if os.environ.get("FLASK_ENV") == "production":
    active_config = ProductionConfig
else:
    active_config = DevelopmentConfig


def create_app(config_class=active_config):
    """
    Constructs and configures the Flask application instance.

    This function performs the following setup sequence:
    1. Loads configuration settings (Development vs. Production).
    2. Initializes database and security extensions.
    3. Starts the background task scheduler for purification and ML jobs.
    4. Registers modular blueprints for individual platform components.
    5. Ensures all data models are discovered for schema synchronization.

    Args:
        config_class (Config): The configuration class to apply (defaults to 
            DevelopmentConfig unless FLASK_ENV is set to 'production').

    Returns:
        Flask: A fully initialized and configured Flask application instance.
    """
    # 1. Initialize core application with environment settings
    app = Flask(__name__)
    app.config.from_object(config_class)

    # 2. Initialize and bind extensions to the app instance
    db.init_app(app)
    csrf.init_app(app)

    # Initialize and Start Scheduler for asynchronous data processing
    scheduler.init_app(app)
    scheduler.start()

    with app.app_context():
        # Deferred imports to avoid circular dependencies
        from src.blueprints.web_ui import web_bp
        from src.blueprints.api_agent import agent_bp
        from src.blueprints.data_pipe.data_pipe_routes import data_pipe_bp
        from src.blueprints.data_science.data_science_routes import data_science_bp
        from src.blueprints.data_viz.data_viz_routes import data_viz_bp

        # Register Blueprints with specific URL prefixes
        app.register_blueprint(web_bp)
        app.register_blueprint(agent_bp, url_prefix="/agent")
        app.register_blueprint(data_pipe_bp, url_prefix="/data_pipe")
        app.register_blueprint(data_science_bp, url_prefix="/data_science")
        app.register_blueprint(data_viz_bp, url_prefix="/data_viz")

        # Ensure database models are known to SQLAlchemy for migrations/creation
        from src import models

        return app