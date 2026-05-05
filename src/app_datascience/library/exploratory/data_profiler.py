# src/app_datascience/library/diagnostics/exploratory/data_profiler.py
import pandas as pd
import numpy as np


class DataProfiler:
    """
    Standardized tool for pre-modeling Exploratory Data Analysis (EDA).

    This class provides high-level diagnostics to understand the health, 
    structure, and feature relationships of a dataset before model training.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initializes the DataProfiler with a target dataset.

        Args:
            df (pd.DataFrame): The dataset to be profiled.
        """
        self.df = df

    def get_summary(self) -> dict:
        """
        Returns a comprehensive summary of the dataset's structure.

        Calculates basic statistics including row/column counts, missing values, 
        data types, and duplicate row counts.

        Returns:
            dict: A dictionary containing structural metrics of the dataframe.
        """
        summary = {
            "row_count": len(self.df),
            "column_count": len(self.df.columns),
            "missing_values": self.df.isnull().sum().to_dict(),
            "data_types": self.df.dtypes.astype(str).to_dict(),
            "duplicates": int(self.df.duplicated().sum()),
        }
        return summary

    def get_correlations(self, method="pearson") -> dict:
        """
        Calculates numerical correlations for feature selection.

        Automatically filters for numeric data types and computes the 
        correlation matrix using the specified statistical method.

        Args:
            method (str, optional): The correlation coefficient to use 
                ('pearson', 'kendall', or 'spearman'). Defaults to "pearson".

        Returns:
            dict: A dictionary representing the correlation matrix.
        """
        numeric_df = self.df.select_dtypes(include=[np.number])
        return numeric_df.corr(method=method).to_dict()
