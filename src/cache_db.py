# app/db.py (CRITICAL FIX: Using SQLAlchemy Scoped Session)

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, scoped_session
from contextlib import contextmanager
import os

# --- 1. Database Setup ---
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cache.db")

# 🔑 CRITICAL FIX: Set connection arguments for thread safety and commit visibility. 🔑
# check_same_thread=False is essential for SQLite in a Flask multi-threaded environment.
engine = create_engine(
    f"sqlite:///{DB_PATH}",
    connect_args={"check_same_thread": False},
    # execution_options={"isolation_level": "AUTOCOMMIT"} # This is often unnecessary with ORM-style session
)

# --- 2. Thread-Safe Session Factory ---
# Creates a factory for Session objects
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Creates a thread-local scoped session. This ensures each request thread
# gets its own session instance, eliminating cross-request data visibility problems.
# We will still use a context manager to enforce clean closing and commit/rollback.
ScopedSession = scoped_session(SessionLocal)


# --- 3. Refined DB Session Context Manager ---
@contextmanager
def get_db_session():
    """
    Provides a transactional scope using the thread-safe scoped session.
    It handles closing the session and committing/rolling back the transaction.
    """
    session = ScopedSession()
    try:
        yield session
        session.commit()  # Explicitly commit the transaction
    except Exception as e:
        print(f"Transaction rolled back due to error: {e}")
        session.rollback()
        raise
    finally:
        ScopedSession.remove()  # Crucial: Close and remove the session for the current thread


# --- 4. Load Function (No Change Needed, but verified) ---
def load_df_into_db(session, df, table_name, if_exists="replace"):
    """Loads a Pandas DataFrame into a specified table using the active session."""
    if df.empty:
        print(f"Warning: Attempted to load empty DataFrame to {table_name}.")
        return

    try:
        # We use the session's connection or engine for df.to_sql
        # Passing the session object usually works as it provides the connection
        df.to_sql(
            name=table_name,
            con=session.bind,  # 🔑 Pass the raw engine/connection from the session
            if_exists=if_exists,
            index=False,
        )
        print(f"Successfully loaded DataFrame to table: {table_name} with if_exists='{if_exists}'")
    except Exception as e:
        raise RuntimeError(f"Database write failed for table {table_name}: {e}")


# --- 5. Read Function (Updated for Consistency) ---
def get_current_df(session, table_name):
    """Fetches the current DataFrame from the cache database table."""

    try:
        # Use session.connection() for Pandas read_sql to ensure it uses the current transaction scope
        df = pd.read_sql(f"SELECT * FROM {table_name}", session.connection())
        return df
    except Exception as e:
        print(f"Warning: Could not read table {table_name}: {e}")
        return pd.DataFrame()


# The rest of your application (llm_orchestrator.py, api_agent.py) can continue to use
# 'with get_db_session() as session:' exactly as before.
