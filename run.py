"""
Śauca.AI Entry Point

This script initializes the Flask application instance, ensures the database
schema is synchronized, and starts the development server.

By default, the server runs on localhost:4700 with debugging enabled to
facilitate MVP development and testing.

Architecture Note:
    Following the modular 'src' layout, this script remains outside the
    core package to serve as the execution orchestrator.
"""

import warnings
from src import create_app, db

# Suppress all warnings to maintain a clean console for MVP evaluation
warnings.filterwarnings("ignore")

# 1. Create the application instance using the factory pattern
app = create_app()

# 2. Database Initialization
# This block ensures that all SQL tables defined in the models are created
# within the application context before the server starts.
with app.app_context():
    db.create_all()

if __name__ == "__main__":
    # Start the Flask development server.
    # Note: threaded=False and use_reloader=False are used here to ensure
    # stability during complex data processing tasks in the MVP.
    app.run(host="localhost", port=4700, debug=True, threaded=False, use_reloader=False)
    # app.run(host='0.0.0.0', port=4700)
