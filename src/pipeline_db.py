# app/pipeline_db.py
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session, declarative_base
from contextlib import contextmanager

# Global variables for the new database components
engine = None
SessionLocal = None
ScopedSession = None

# Base class for declarative models
Base = declarative_base()


def init_pipeline_db(app):
    """
    Initializes the SQLAlchemy components for the data pipeline database.
    Called from create_app in __init__.py.
    """
    global engine, SessionLocal, ScopedSession

    # 1. Database Setup
    db_path = app.config["PIPELINE_DB_PATH"]

    # Check_same_thread=False is essential for SQLite in a Flask multi-threaded environment.
    engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}, echo=True  # Set to False in production
    )

    # 2. Thread-Safe Session Factory
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    # 3. Thread-Local Scoped Session
    ScopedSession = scoped_session(SessionLocal)
    print(f"Data Pipeline DB initialized at: {db_path}")


@contextmanager
def get_db_pipe_session():
    """
    Provides a transactional scope using the thread-safe scoped session for the pipeline DB.
    It handles closing the session and committing/rolling back the transaction.
    """
    if ScopedSession is None:
        raise RuntimeError("Data Pipeline DB has not been initialized. Call init_app first.")

    session = ScopedSession()
    try:
        yield session
        session.commit()
    except Exception as e:
        session.rollback()
        raise RuntimeError(f"Data Pipeline DB session error: {e}")
    finally:
        # Crucial: removes the session from the registry, preventing memory leaks
        ScopedSession.remove()
