# src/app_datascience/library/utilities/preprocessing_guard.py

import pandas as pd
import numpy as np


class PreprocessingGuard:
    """
    Safeguards specific data columns from automated transformation pipelines.

    This utility acts as a filter for the Śauca.AI engine, identifying columns
    that should remain in their raw state (e.g., Dates, Target Labels, and
    Categorical IDs) during scaling or normalization operations.
    """

    @staticmethod
    def get_guarded_columns(df: pd.DataFrame, payload: dict) -> list:
        """
        Identifies and returns a list of columns to be excluded from scaling.

        The guarding logic follows a four-tier hierarchy:
        1. Explicitly defined Date or Target columns from the UI payload.
        2. Native datetime64 or timezone-aware objects.
        3. Heuristic detection of year/timestamp columns stored as integers.
        4. Non-numeric categorical or object-type columns.

        Args:
            df (pd.DataFrame): The input hardware dataset.
            payload (dict): The configuration payload containing 'date_col'
                and 'target_col' definitions.

        Returns:
            list: A unique list of column names that must not be scaled.
        """
        guarded = []

        # 1. PRIORITY: Explicit User Definition
        # Prevents the primary analysis targets from being normalized
        date_col = payload.get("date_col")
        target_col = payload.get("target_col")

        if date_col and date_col in df.columns:
            guarded.append(date_col)
        if target_col and target_col in df.columns:
            guarded.append(target_col)

        # 2. TYPE-BASED: Protect existing Datetime objects
        dt_cols = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
        guarded.extend(dt_cols)

        # 3. HEURISTIC: Detect 'Year' columns stored as Integers
        # Standardizes detection for manufacturing test date-codes[cite: 1, 13]
        date_keywords = ["year", "date", "timestamp", "period", "month", "dt"]
        for col in df.columns:
            col_lower = col.lower()
            if any(key in col_lower for key in date_keywords):
                if pd.api.types.is_numeric_dtype(df[col]):
                    c_min, c_max = df[col].min(), df[col].max()
                    # Historical range check: 1700 to 2100
                    if 1700 <= c_min <= 2100 and 1700 <= c_max <= 2100:
                        guarded.append(col)

        # 4. CATEGORICAL: Protect Objects/Strings
        # Prevents math errors on non-numeric features
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        guarded.extend(cat_cols)

        return list(set(guarded))
