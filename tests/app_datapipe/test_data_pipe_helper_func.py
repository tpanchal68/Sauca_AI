import pytest
import pandas as pd
from io import BytesIO
from unittest.mock import MagicMock, patch
from werkzeug.datastructures import FileStorage
from src.app_datapipe.data_pipe_helper_func import load_df_from_upload, load_df_from_db


def test_load_df_from_upload_csv():
    """Verify CSV string conversion to DataFrame."""
    csv_data = b"col1,col2\nval1,10\nval2,20"
    file = FileStorage(stream=BytesIO(csv_data), filename="test.csv")

    df = load_df_from_upload(file)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "col1" in df.columns


@patch("psycopg2.connect")
def test_load_df_from_db_postgres(mock_connect):
    """Verify SQL query execution via mocked Postgres connection."""
    # Setup mock connection and cursor
    mock_conn = MagicMock()
    mock_connect.return_value = mock_conn

    # Mock the form object inputs
    form = MagicMock()
    form.db_type.data = "postgres"
    form.host.data = "localhost"
    form.table_name.data = "my_table"

    # Mock pandas read_sql to return a dummy dataframe
    dummy_df = pd.DataFrame({"id": [1, 2, 3]})
    with patch("pandas.read_sql", return_value=dummy_df):
        result_df = load_df_from_db(form)
        assert len(result_df) == 3
        mock_conn.close.assert_called_once()
        