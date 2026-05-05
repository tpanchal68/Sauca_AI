"""
Data Analysis & Rule Suggestion Engine

This module automates the data profiling process. It analyzes DataFrames
to identify data quality issues and structural patterns, then suggests
the most appropriate cleansing and transformation rules.

Key Categories:
1. Cleansing: Detects missing values, outliers, and noise (HTML/Special chars).
2. Transformation: Identifies date-like strings, JSON structures, and casing issues.
3. Structural: Recognizes wide-format data (needing melting) or low-cardinality
   columns suitable for aggregation.
"""

import pandas as pd
import numpy as np


class DataAnalysisSuggester:
    """
        Analyzes a DataFrame to generate automated data processing findings.
        """

    def __init__(self, df):
        """
        Initializes the suggester with a target DataFrame.

        Args:
            df (pd.DataFrame): The dataset to analyze.
        """
        self.df = df
        self.findings = {}  # Format: { 'rule_key': {'columns': [], 'reasons': []} }

    def analyze(self):
        """
        Executes a multi-pass analysis of the dataset.

        Returns:
            dict: A dictionary of identified rules and their justifications.
        """
        self.findings = {}
        df = self.df

        # Determine column types
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        str_cols = df.select_dtypes(include=["object"]).columns.tolist()
        dt_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        for col in df.columns:
            # --- 1. CLEANSING RULES ---

            # Drop/Fill Missing Values & Aggregate Fills
            null_count = df[col].isnull().sum()
            if null_count > 0:
                pct = (null_count / len(df)) * 100
                if pct > 40:
                    self.add_finding("drop_missing_values", col, f"{pct:.1f}% missing")
                else:
                    self.add_finding("fill_missing_values", col, f"{null_count} nulls")
                    if col in num_cols:
                        self.add_finding("fill_missing_with_agg", col, "Numeric gaps found")

            # Clip Outliers (Statistical)
            if col in num_cols:
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                if not df[(df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr))].empty:
                    self.add_finding("clip_outliers", col, "Statistical outliers detected")

            # Strip Whitespace & Noise Removal
            if col in str_cols:
                sample = df[col].dropna().astype(str)
                if sample.str.startswith(" ").any() or sample.str.endswith(" ").any():
                    self.add_finding("strip_whitespace", col, "Leading/trailing spaces")

                # HTML or Special Char noise detection
                if sample.str.contains(r"<[^>]*>").any():
                    self.add_finding("remove_noise", col, "HTML tags detected")
                if sample.str.contains(r"[^a-zA-Z0-9\s,.]").any():
                    self.add_finding("remove_noise", col, "Special characters detected")

            # Set Precision
            if col in num_cols:
                # If values have many decimals (e.g., float results from division)
                if df[col].apply(lambda x: len(str(x).split(".")[-1]) if "." in str(x) else 0).max() > 4:
                    self.add_finding("set_precision_point", col, "High decimal precision")

            # --- 2. TRANSFORMATION RULES ---

            # Datetime Handling (Convert & Split)
            if col in str_cols:
                if any(k in col.lower() for k in ["date", "time", "timestamp", "created", "updated"]):
                    self.add_finding("convert_datetime_format", col, "Date-like name detected")

            if col in dt_cols or any(k in col.lower() for k in ["date", "timestamp"]):
                self.add_finding("split_date_column", col, "Time-series decomposition")

            # String Case
            if col in str_cols:
                non_null = df[col].dropna().astype(str)
                if non_null.str.contains("[A-Z]").any() and non_null.str.contains("[a-z]").any():
                    self.add_finding("apply_string_case", col, "Inconsistent casing")

            # JSON Normalization
            if col in str_cols:
                first_val = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else ""
                if (first_val.startswith("{") and first_val.endswith("}")) or (
                    first_val.startswith("[") and first_val.endswith("]")
                ):
                    self.add_finding("normalize_json_column", col, "JSON structures detected")

            # Melt Detection (Wide to Long)
            # Detects if multiple columns share a prefix (e.g., 'Year_2020', 'Year_2021')
            if col == df.columns[0]:
                wide_prefixes = ["20", "19", "q1", "q2", "month", "wk"]
                if sum(1 for c in df.columns if any(p in c.lower() for p in wide_prefixes)) > 3:
                    self.add_finding("melt_data", "Global", "Wide-format (pivoted) data detected")

            # --- 3. AGGREGATION RULES ---

            # Group and Aggregate (Low cardinality)
            cardinality = df[col].nunique()
            if 1 < cardinality < (len(df) * 0.05):
                self.add_finding("group_and_aggregate", col, f"Groupable category ({cardinality} unique)")
                self.add_finding("pivot_data", col, "Potential pivot index/column")

        # --- GLOBAL/UTILITY RULES ---
        if df.duplicated().any():
            self.add_finding("delete_duplicates", "Global", "Duplicate rows found")

        if len(df) > 1000:
            self.add_finding("filter_data", "Global", "Large dataset optimization")

        # Always available for manual selection
        self.add_finding("rename_column_headers", "Any", "Clean headers")
        self.add_finding("replace_cell_values", "Any", "Data correction")
        self.add_finding("create_new_column", "Global", "Feature engineering")
        self.add_finding("convert_column_dtype", "Any", "Schema enforcement")

        return self.findings

    def add_finding(self, rule_key, column, reason):
        """
        Helper to aggregate findings by rule type[cite: 11].
        """
        if rule_key not in self.findings:
            self.findings[rule_key] = {"columns": [], "reasons": []}

        if column not in self.findings[rule_key]["columns"]:
            self.findings[rule_key]["columns"].append(column)

        if reason not in self.findings[rule_key]["reasons"]:
            self.findings[rule_key]["reasons"].append(reason)
