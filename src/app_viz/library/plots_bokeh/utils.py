import pandas as pd
import numpy as np
from bokeh.palettes import Category10, Spectral11


def get_color_mapper(unique_groups):
    """
    Returns a color mapping dictionary for grouped data.
    Useful if we need consistent coloring across multiple plots.
    """
    # Cycle through a palette if we have many groups
    palette = Category10[10] * (len(unique_groups) // 10 + 1)
    return {g: palette[i] for i, g in enumerate(unique_groups)}


def prepare_datasource(df):
    """
    Prepares the DataFrame for Bokeh consumption.
    1. Converts Datetime objects to strings if they might be used on a categorical Axis.
    2. Ensures numerical columns are clean.
    """
    df_clean = df.copy()

    for col in df_clean.columns:
        # Check for datetime types
        if pd.api.types.is_datetime64_any_dtype(df_clean[col]):
            # Convert to string format YYYY-MM-DD for categorical compatibility
            df_clean[col] = df_clean[col].dt.strftime("%Y-%m-%d")

    return df_clean
