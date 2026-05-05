# src/app_datascience/library/utilities/datetime_convert_util.py

import pandas as pd
from typing import List, Dict


class DateTimeTransformer:
    """
    Handles the transformation of datetime columns for model processing
    and UI display formatting within the Śauca.AI framework.

    This utility ensures that raw hardware logs are correctly parsed into
    temporal objects for mathematical operations and formatted consistently
    for interactive Bokeh dashboards.
    """

    def __init__(self, datetime_mappings: List[Dict] = None):
        """
        Initializes the transformer with optional formatting mappings.

        Args:
            datetime_mappings (List[Dict], optional): A list of dictionaries
                defining column names and their target string formats.
        """
        self.datetime_mappings = datetime_mappings

    def to_datetime(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Converts specified columns to pandas datetime64 objects.

        This is a prerequisite for time-based feature engineering and
        calculating deltas between manufacturing test stages.

        Args:
            df (pd.DataFrame): The input hardware dataset.
            columns (List[str]): List of column names to convert.

        Returns:
            pd.DataFrame: DataFrame with casted datetime columns.
        """
        for col in columns:
            df[col] = pd.to_datetime(df[col])
        return df

    def convert_datetime_format(self, df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """
        Formats datetime objects as strings based on user-defined preferences
        for UI display.

        Args:
            df (pd.DataFrame): The dataset containing datetime objects.
            mappings (List[Dict]): Mapping definitions (e.g., {'column': 'date',
                'format': '%Y-%m-%d'}).

        Returns:
            pd.DataFrame: DataFrame with columns reformatted as strings.
        """
        for mapping in mappings:
            col = mapping["column"]
            fmt = mapping["format"]
            df[col] = pd.to_datetime(df[col]).dt.strftime(fmt)
        return df

    def _identify_date_column(self, df: pd.DataFrame) -> str:
        """
        Robustly identifies the primary temporal column in a dataset to
        support automated time-series indexing.

        Priority Logic:
        1. Explicit naming conventions ('date', 'timestamp', 'period').
        2. Pre-existing datetime64 data types.
        3. Statistical density (column with the fewest null values).

        Args:
            df (pd.DataFrame): The dataset to analyze.

        Returns:
            str: The name of the identified temporal column, or None if
                using a DatetimeIndex.

        Raises:
            ValueError: If no valid temporal information is detected.
        """
        # Step 1: Filter potential candidates based on type and naming
        candidates = []
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                candidates.append(col)
            elif any(key in col.lower() for key in ["date", "timestamp", "time_index", "period"]):
                candidates.append(col)

        if not candidates:
            # Fallback check for DatetimeIndex
            if isinstance(df.index, pd.DatetimeIndex):
                return None
            raise ValueError("No temporal column detected. Ensure data contains a 'date' or 'timestamp' column.")

        # Step 2: Handle multiple candidates by prioritizing 'date' or data density
        if len(candidates) > 1:
            print(f"Multiple date columns detected: {candidates}. Prioritizing...")
            exact_match = [c for c in candidates if c.lower() == "date"]
            if exact_match:
                return exact_match[0]

            # Return the candidate with the highest non-null count
            return df[candidates].count().idxmax()

        return candidates[0]
