import io
import pandas as pd
import psycopg2
from werkzeug.utils import secure_filename


def load_df_from_upload(file) -> pd.DataFrame:
    """Reads uploaded file (CSV/Excel) into a Pandas DataFrame."""
    filename = secure_filename(file.filename)
    if filename.endswith((".csv")):
        data = file.read().decode("utf-8")
        return pd.read_csv(io.StringIO(data))
    elif filename.endswith((".xlsx", ".xls")):
        # For Excel files, read into bytes stream
        return pd.read_excel(io.BytesIO(file.read()))
    raise ValueError("Unsupported file type.")


def load_df_from_db(form) -> pd.DataFrame:
    """Connects to a database and loads data from a specified table."""
    conn = None
    try:
        if form.db_type.data == "postgres":
            conn = psycopg2.connect(
                host=form.host.data,
                port=form.port.data,
                database=form.database.data,
                user=form.user.data,
                password=form.password.data,
            )
            query = f"SELECT * FROM {form.table_name.data};"
            return pd.read_sql(query, conn)
        # Add support for other databases here
        else:
            raise ValueError("Unsupported database type.")
    finally:
        if conn:
            conn.close()
