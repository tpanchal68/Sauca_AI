from datetime import datetime
import pandas as pd
from typing import Optional
from flask import current_app
from sqlalchemy import text  # New import for raw SQL execution
from src import db
from src.models import CacheEntry


def cache_dataframe(
    df: pd.DataFrame, table_name: str, if_exists: str = "replace", expires_in_seconds: Optional[int] = None
) -> None:
    """
    [C]reate/Update: Persists a Pandas DataFrame as a separate table in the cache database (SQL behavior).
    The CacheEntry model is used to store metadata about the created table.

    Args:
        df (pd.DataFrame): The DataFrame to cache.
        table_name (str): The name of the SQL table to create/update.
        if_exists (str): How to behave if the table already exists.
                         Must be 'fail', 'replace', or 'append'. Defaults to 'replace'.
        expires_in_seconds (Optional[int]): Time until expiration in seconds.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' must be a Pandas DataFrame.")

    # 1. Get the SQLAlchemy Engine for the 'cache' database bind
    try:
        engine = db.get_engine(current_app, bind="cache")
    except Exception as e:
        print(f"[CACHE ERROR] Could not get SQLAlchemy engine for 'cache' bind: {e}")
        return

    # 2. Store DataFrame as a SQL table using df.to_sql()
    try:
        df.to_sql(
            name=table_name, con=engine, if_exists=if_exists, index=False  # Do not store the pandas index as a column
        )
        print(f"[CACHE INFO] DataFrame successfully written to SQL table: {table_name} ({len(df)} rows)")
    except Exception as e:
        print(f"[CACHE ERROR] Failed to write DataFrame to SQL table '{table_name}': {e}")
        return

    # 3. Update CacheEntry as Metadata Tracker
    expires_at = None
    if expires_in_seconds is not None and expires_in_seconds > 0:
        expires_at = datetime.utcnow() + pd.Timedelta(seconds=expires_in_seconds)

    # The 'value' column now stores metadata about the dynamic table
    metadata_value = f"Dynamic SQL Table: {table_name} | Rows: {len(df)}"

    # Use table_name as the primary key for the metadata entry
    existing_entry = CacheEntry.query.filter_by(key=table_name).first()

    if existing_entry:
        # Update existing metadata record
        existing_entry.value = metadata_value
        existing_entry.expires_at = expires_at
        existing_entry.stored_at = datetime.utcnow()
        db.session.add(existing_entry)
        print(f"[CACHE INFO] Metadata UPDATED for table: {table_name}")
    else:
        # Create a new metadata record
        new_entry = CacheEntry(key=table_name, value=metadata_value, expires_at=expires_at)
        db.session.add(new_entry)
        print(f"[CACHE INFO] Metadata INSERTED for table: {table_name}")

    # 4. Commit the changes to the CacheEntry (metadata) table
    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        print(f"[CACHE ERROR] Failed to commit metadata changes for key '{table_name}': {e}")


def load_cached_dataframe(table_name: str) -> Optional[pd.DataFrame]:
    """
    [R]ead: Loads a SQL table from the cache database into a Pandas DataFrame.
    Checks the CacheEntry metadata table first to confirm the table exists.

    Args:
        table_name (str): The name of the SQL table to read.

    Returns:
        Optional[pd.DataFrame]: The loaded DataFrame, or None if the table is not found.
    """
    # 1. Check metadata registry first
    metadata_entry = CacheEntry.query.filter_by(key=table_name).first()
    if not metadata_entry:
        print(f"[CACHE INFO] No metadata entry found for table: {table_name}")
        return None

    # Optional: Add expiration check here
    if metadata_entry.expires_at and metadata_entry.expires_at < datetime.utcnow():
        print(f"[CACHE INFO] Metadata entry for {table_name} expired. Deleting...")
        # Automatically clean up expired data
        delete_cached_data(table_name)
        return None

    # 2. Get the SQLAlchemy Engine for the 'cache' database bind
    try:
        engine = db.get_engine(current_app, bind="cache")
    except Exception as e:
        print(f"[CACHE ERROR] Could not get SQLAlchemy engine for 'cache' bind: {e}")
        return None

    # 3. Read SQL table into DataFrame
    try:
        df = pd.read_sql_table(table_name=table_name, con=engine)
        print(f"[CACHE INFO] DataFrame successfully loaded from table: {table_name} ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"[CACHE ERROR] Failed to read SQL table '{table_name}': {e}")
        # Clean up the metadata entry if the underlying table is missing
        db.session.delete(metadata_entry)
        db.session.commit()
        return None


def delete_cached_data(table_name: str) -> bool:
    """
    [D]elete: Drops the corresponding SQL table and removes its metadata entry.

    Args:
        table_name (str): The name of the SQL table to delete.

    Returns:
        bool: True if deletion was successful, False otherwise.
    """
    success = False

    # 1. Get the SQLAlchemy Engine for the 'cache' database bind
    try:
        engine = db.get_engine(current_app, bind="cache")
    except Exception as e:
        print(f"[CACHE ERROR] Could not get SQLAlchemy engine for 'cache' bind: {e}")
        return False

    # 2. Attempt to drop the physical SQL table
    try:
        # Use connection to execute raw SQL DROP TABLE statement
        with engine.connect() as conn:
            # Note: Using text() is crucial for executing DDL (Data Definition Language)
            conn.execute(text(f"DROP TABLE IF EXISTS {table_name}"))
            conn.commit()
        print(f"[CACHE INFO] SQL table DROPPED: {table_name}")
        success = True
    except Exception as e:
        print(f"[CACHE ERROR] Failed to drop SQL table '{table_name}': {e}")
        # Continue to delete metadata even if table drop fails (e.g., table didn't exist)

    # 3. Delete the metadata entry from CacheEntry table
    metadata_entry = CacheEntry.query.filter_by(key=table_name).first()
    if metadata_entry:
        try:
            db.session.delete(metadata_entry)
            db.session.commit()
            print(f"[CACHE INFO] Metadata entry DELETED for key: {table_name}")
            success = True
        except Exception as e:
            db.session.rollback()
            print(f"[CACHE ERROR] Failed to delete metadata for key '{table_name}': {e}")
            success = False

    return success
