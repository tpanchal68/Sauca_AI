import pytest
from src import create_app

@pytest.fixture(scope="session")
def app():
    # Use your existing factory
    app = create_app()
    app.config.update({
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "MODELS_DIR": "src/exports/models"
    })

    # Push the context once for the session or per test
    with app.app_context():
        yield app

    # Clean up scheduler to avoid "AlreadyRunning" during test teardown
    from src import scheduler
    if scheduler.running:
        scheduler.shutdown()

@pytest.fixture
def client(app):
    return app.test_client()
