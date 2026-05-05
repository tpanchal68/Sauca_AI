# src/app_datascience/library/preprocessing/pipeline.py

import pandas as pd
import numpy as np
from typing import List, Dict
from sklearn.preprocessing import StandardScaler

from src.app_datascience.library.utilities.preprocessing_guard import PreprocessingGuard
from src.app_datascience.library.wrappers.base_wrapper import BaseDSWrapper


class DataPipeline(BaseDSWrapper):
    """
    Standardized preprocessing pipeline for the Expert Workbench.

    This class centralizes the data preparation workflow, including date
    reformatting, deduplication, median imputation, and selective feature
    scaling. It inherits from BaseDSWrapper to maintain compatibility with
    the platform's data loading and reporting standards.
    """

    def __init__(self, datetime_mappings: List[Dict] = None):
        """
        Initializes the DataPipeline with optional date handling rules.

        Args:
            datetime_mappings (List[Dict], optional): A list of dictionaries
                specifying 'column' names and their desired 'format' strings.
                Defaults to None.
        """
        super().__init__()
        self.datetime_mappings = datetime_mappings
        self.scaler = StandardScaler()

    def convert_datetime_format(self, df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """
        Applies user-defined date formatting to specified columns.

        Args:
            df (pd.DataFrame): The input dataframe containing raw date data.
            mappings (List[Dict]): Configuration mapping of columns to
                strftime-style format strings.

        Returns:
            pd.DataFrame: The dataframe with updated string-based date columns.
        """
        for mapping in mappings:
            col = mapping["column"]
            fmt = mapping["format"]
            if col in df.columns:
                df[col] = pd.to_datetime(df[col]).dt.strftime(fmt)
        return df

    def fit_transform(self, df: pd.DataFrame, payload: dict = None) -> pd.DataFrame:
        """
        Executes the end-to-end cleaning and feature engineering suite.

        The transformation sequence includes:
        1. Date reformatting based on initialized mappings.
        2. Removal of duplicate observations.
        3. Median imputation for missing numerical values.
        4. Guarded feature scaling (StandardScaler) to prevent normalizing
           target variables, identifiers, or time-series markers.

        Args:
            df (pd.DataFrame): The raw input dataframe.
            payload (dict, optional): Contextual metadata used by the
                PreprocessingGuard to identify protected columns. Defaults to None.

        Returns:
            pd.DataFrame: The preprocessed and scaled dataframe.
        """
        # 1. Handle Dates
        if self.datetime_mappings:
            df = self.convert_datetime_format(df, self.datetime_mappings)

        # 2. Basic Cleaning
        df = df.drop_duplicates()

        # 3. Numeric Imputation
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if not numeric_cols.empty:
            # Impute with median to maintain robustness against outliers in log data
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

            # --- 4. PROTECTIVE SCALING ---
            # Use PreprocessingGuard to exclude non-feature columns (e.g., Year, Target)
            guarded_cols = PreprocessingGuard.get_guarded_columns(df, payload)

            # Identify features that are both numeric and eligible for scaling
            cols_to_scale = [c for c in numeric_cols if c not in guarded_cols]

            if cols_to_scale:
                print(f"Pipeline: Scaling {cols_to_scale}")
                print(f"Pipeline: Guarding {guarded_cols}")
                df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
            # -----------------------------

        return df

    def run(self, payload: dict, df: pd.DataFrame = None) -> dict:
        """
        Orchestrates the pipeline execution for model consumption.

        This method bridges the gap between raw data ingestion and model
        training by returning a payload containing the fully processed
        dataframe.

        Args:
            payload (dict): Configuration containing 'data_path' and model parameters.
            df (pd.DataFrame, optional): An already loaded dataframe. If None,
                the pipeline will load data using 'data_path'.

        Returns:
            dict: A success status and the preprocessed 'data' variable.
        """
        if df is None:
            # Leverage BaseDSWrapper's load_data for URI/Path abstraction
            df = self.load_data(payload.get("data_path"))

        # Transform raw logs into model-ready features
        cleaned_df = self.fit_transform(df, payload=payload)

        return {
            "status": "success",
            "message": "Pipeline execution complete",
            "data": cleaned_df,
        }
