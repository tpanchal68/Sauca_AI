"""
Data Manipulation Tools Suite

This module provides the core functional logic for the Śauca.AI data pipeline.
It is organized into specialized toolsets for inspecting, cleansing,
transforming, and aggregating DataFrames.

Design Principles:
- Type Safety: Automatic detection and enforcement of numeric/datetime types.
- Resilience: Defensive coding with try-except blocks to handle mixed-type data.
- Transparency: Internal logging of applied transformations for auditability.
"""
import pandas as pd
import numpy as np
import json
from collections import abc
from io import StringIO
import re
from typing import List, Optional, Any, Dict, Union


def _ensure_list(cols: Union[str, List[str]]) -> List[str]:
    """Helper to convert comma-separated strings or single strings into a list."""
    if isinstance(cols, str):
        return [c.strip() for c in cols.split(",") if c.strip()]
    return cols if cols else []


def _recursive_flatten(d: Any, parent_key: str = "", sep: str = "_") -> Dict:
    """
    Recursively flattens nested dictionaries.
    Handles lists of objects by stringifying them to maintain 1:1 row mapping.
    """
    if not isinstance(d, abc.MutableMapping):
        return {}

    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k

        if isinstance(v, abc.MutableMapping):
            # Recurse into nested dictionaries
            items.extend(_recursive_flatten(v, new_key, sep=sep).items())
        elif isinstance(v, list) and v and isinstance(v[0], abc.MutableMapping):
            # Store lists of objects as JSON strings to avoid Cartesian product issues
            items.append((new_key, json.dumps(v)))
        else:
            # Base case: store the value
            items.append((new_key, v))

    return dict(items)


# --- Structured actions for inspecting and summarizing a Pandas DataFrame (INSPECTION) ---


class DataInspectionTool:
    @staticmethod
    def get_summary_info(df: pd.DataFrame) -> Dict:
        """Command: Provides a concise summary including data types and non-null counts."""
        print("---INSPECT: Getting DataFrame Info---")
        buffer = StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()

        return {"shape": df.shape, "info": info_str, "descriptive_stats": df.describe(include="all").to_json()}

    @staticmethod
    def get_value_counts(df: pd.DataFrame, column: str, top_n: int = 10) -> Dict:
        """Command: Returns the top N value counts for a specified column."""
        if column not in df.columns:
            return {"error": f"Column '{column}' not found."}

        counts = df[column].value_counts(dropna=False).head(top_n)
        return {"column": column, "top_n": top_n, "value_counts": counts.to_json()}

    @staticmethod
    def head_or_tail(df: pd.DataFrame, rows: int = 5, is_head: bool = True) -> Dict:
        """Command: Returns the top or bottom N rows of the DataFrame."""
        result_df = df.head(rows) if is_head else df.tail(rows)
        return {"preview_type": "head" if is_head else "tail", "rows": rows, "data": result_df.to_json(orient="split")}


# --- Structured actions for data quality and error handling (CLEANSING) ---


class DataCleansingTool:
    @staticmethod
    def drop_missing_values(
        df: pd.DataFrame, subset_columns: List[str] = None, how_condition: str = "any"
    ) -> pd.DataFrame:
        """Rule: Drops rows with missing data based on subset and logic."""
        print(f"---CLEAN: Dropping missing values (how='{how_condition}')---")
        subset = subset_columns if subset_columns else None
        return df.dropna(subset=subset, how=how_condition)

    @staticmethod
    def fill_missing_values(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """Rule: Fills missing values based on strategies (Mean, Interpolate, etc.) with Type Safety."""
        for entry in mappings:
            col = entry.get("column")
            action = entry.get("action")

            if col not in df.columns:
                continue

            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            print(f"---CLEAN: Filling missing in '{col}' using action '{action}'---")

            if action == "Mean" and is_numeric:
                df[col] = df[col].fillna(df[col].mean())
            elif action == "Interpolate" and is_numeric:
                df[col] = df[col].interpolate(method="linear")
            elif action == "Previous":
                df[col] = df[col].ffill()
            elif action == "Next":
                df[col] = df[col].bfill()
            else:
                # Default Logic: 0 for numeric, 'None' for categorical/string
                fill_val = 0 if is_numeric else "None"
                df[col] = df[col].fillna(fill_val)
        return df

    @staticmethod
    def fill_missing_with_agg(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """Rule: Fills missing values using column-level aggregates (mean, median, mode)."""
        for entry in mappings:
            col = entry.get("column")
            agg_func = entry.get("agg_function")  # 'mean', 'median', or 'mode'

            if col not in df.columns:
                continue

            try:
                if agg_func == "mean":
                    val = df[col].mean()
                elif agg_func == "median":
                    val = df[col].median()
                elif agg_func == "mode":
                    # mode() returns a Series, so we take the first element
                    mode_series = df[col].mode()
                    val = mode_series[0] if not mode_series.empty else None
                else:
                    print(f"Unknown aggregate function: {agg_func}")
                    continue

                if val is not None:
                    print(f"---CLEAN: Filling missing in '{col}' with {agg_func}: {val}---")
                    df[col] = df[col].fillna(val)

            except Exception as e:
                print(f"Error filling missing values with aggregate for {col}: {e}")

        return df

    @staticmethod
    def remove_noise(df: pd.DataFrame, rule_params: Dict) -> pd.DataFrame:
        print("---CLEAN: Removing noise---")

        cols = rule_params.get("subset_columns", [])
        noise_types = rule_params.get("noise_type", [])

        if not cols:
            cols = df.columns

        for col in cols:
            if col not in df.columns:
                continue
            series = df[col].astype(str)

            for n_type in noise_types:
                if n_type == "html":
                    # Removes <tags> but keeps the text inside
                    series = series.str.replace(r"<[^>]*>", "", regex=True)
                elif n_type == "special_chars":
                    series = series.str.replace(r"[^a-zA-Z0-9\s]", "", regex=True)
                elif n_type == "numeric":
                    series = series.str.replace(r"\d+", "", regex=True)
                elif n_type == "excessive_spaces":
                    series = series.str.replace(r"\s+", " ", regex=True).str.strip()

            df[col] = series
        return df

    @staticmethod
    def set_precision_point(df: pd.DataFrame, subset_columns: List[str], decimals: int = 2) -> pd.DataFrame:
        """Rule: Sets the decimal precision for numeric columns."""
        cols = _ensure_list(subset_columns)
        for col in df.columns.intersection(cols):
            if pd.api.types.is_numeric_dtype(df[col]):
                print(f"---CLEAN: Setting precision of '{col}' to {decimals} decimals---")
                df[col] = df[col].round(decimals)
        return df

    @staticmethod
    def delete_duplicates(df, subset_columns=None, **kwargs):
        """Rule: Deletes duplicate rows based on subset or entire row."""
        # If the list is empty or None, drop duplicates based on ALL columns
        if not subset_columns:
            return df.drop_duplicates()

        # Otherwise, apply to specific subset
        return df.drop_duplicates(subset=subset_columns)

    @staticmethod
    def clip_outliers(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """Rule: Clips values in numeric columns based on specified percentiles in mappings."""
        for entry in mappings:
            if not entry.get("selected", True):
                continue

            col = entry.get("column")
            lower_percentile = entry.get("lower_percentile")
            upper_percentile = entry.get("upper_percentile")

            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                # Calculate the actual value at the given percentiles
                l_bound = df[col].quantile(lower_percentile / 100) if lower_percentile is not None else None
                u_bound = df[col].quantile(upper_percentile / 100) if upper_percentile is not None else None

                print(
                    f"---CLEAN: Clipping '{col}' at P{lower_percentile}({l_bound}) and P{upper_percentile}({u_bound})---"
                )
                df[col] = df[col].clip(lower=l_bound, upper=u_bound)
        return df

    @staticmethod
    def strip_whitespace(df: pd.DataFrame, subset_columns: List[str]) -> pd.DataFrame:
        """Rule: Removes leading/trailing whitespace."""
        cols = _ensure_list(subset_columns)
        for col in df.columns.intersection(cols):
            if pd.api.types.is_object_dtype(df[col].dtype):
                df[col] = df[col].str.strip()
        return df


# --- Structured actions for reshaping and feature engineering (TRANSFORMATION) ---


class DataTransformationTool:
    @staticmethod
    def rename_column_headers(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """
        Rule: Renames columns based on a list of mappings.
        Expects: [{'column': 'old', 'new_name': 'new'}]
        """
        # Using .get() prevents KeyError if the dictionary is missing an expected key
        rename_map = {m.get("column"): m.get("new_name") for m in mappings if m.get("column") and m.get("new_name")}
        print(f"---TRANSFORM: Renaming columns: {rename_map}---")
        return df.rename(columns=rename_map)

    @staticmethod
    def convert_column_dtype(df: pd.DataFrame, rule_params: Dict) -> pd.DataFrame:
        """
        Unified conversion method.
        Delegates Datetime logic to convert_datetime_format to prevent the
        '1974 -> nanosecond' bug.
        """
        # This matches the FieldList 'mappings' from your new dynamic form
        mappings = rule_params.get("mappings", [])

        for entry in mappings:
            if not entry.get("selected", True):
                continue

            col = entry.get("column")
            target = entry.get("target_dtype")

            if col not in df.columns:
                continue

            try:
                if target == "datetime64[ns]":
                    # 1. Use the Smart Parser (which forces string first)
                    entry["format"] = entry.get("datetime_format")
                    df = DataTransformationTool.convert_datetime_format(df, [entry])

                    # 2. Dynamic Formatting for the UI
                    # Check if the user provided a format string (like %Y-%m-%d %H:%M)
                    user_fmt = entry.get("datetime_format")

                    def final_format(val):
                        if pd.isnull(val) or not hasattr(val, "strftime"):
                            return str(val)

                        # If user provided a specific format, use it
                        if user_fmt and "%" in str(user_fmt):
                            return val.strftime(user_fmt)

                        # If time is 00:00:00, just show the date.
                        # Otherwise, show the full timestamp.
                        if val.hour == 0 and val.minute == 0 and val.second == 0:
                            return val.strftime("%Y-%m-%d")
                        else:
                            return val.strftime("%Y-%m-%d %H:%M:%S")

                    df[col] = df[col].apply(final_format)

                elif target == "int64":
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")

                elif target == "float64":
                    df[col] = pd.to_numeric(df[col], errors="coerce")

                else:
                    # Standard conversion for str, bool, etc.
                    df[col] = df[col].astype(target)

            except Exception as e:
                print(f"Error in dynamic dtype conversion for {col}: {e}")

        return df

    @staticmethod
    def split_date_column(df: pd.DataFrame, rule_params: Dict) -> pd.DataFrame:
        col = rule_params.get("column")
        if not col or col not in df.columns:
            return df

        print(f"---TRANSFORM: Splitting Date Column '{col}'---")

        # 1. Reuse your stabilized conversion logic
        # We pass the same column as the target mapping for the conversion rule
        mappings_list = [{"column": col, "target_format": rule_params.get("target_format", "%Y-%m-%d")}]

        try:
            # 2. Call the function using your specific signature
            # Note: We pass mappings_list directly as the second argument
            df = DataTransformationTool.convert_datetime_format(df, mappings_list)

            # 3. Proceed with the split on the now-standardized column
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                df[f"{col}_year"] = df[col].dt.year
                df[f"{col}_month"] = df[col].dt.month
                df[f"{col}_day"] = df[col].dt.day
            else:
                print(f"Split Date Warning: {col} is not a datetime type after conversion.")

        except Exception as e:
            print(f"Error calling convert_datetime_format from split_date_column: {e}")

        return df

    @staticmethod
    def convert_delimited_values(df: pd.DataFrame, column: str, delimiter: str = ",") -> pd.DataFrame:
        """Rule: Expands a delimited string column into multiple binary columns."""
        if column in df.columns:
            expanded = df[column].str.get_dummies(sep=delimiter)
            return pd.concat([df, expanded], axis=1)
        return df

    @staticmethod
    def drop_columns(df: pd.DataFrame, subset_columns: List[str]) -> pd.DataFrame:
        """Rule: Deletes specified columns (Delete Irrelevant Columns)."""
        cols = _ensure_list(subset_columns)
        return df.drop(columns=cols, errors="ignore")

    @staticmethod
    def create_new_column(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """
        Rule: Create one or more new columns with specified default values or expressions.
        """
        for entry in mappings:
            # Update names to match your form fields
            col_name = entry.get("new_column_name")
            expression = entry.get("expression")

            if col_name:
                # Clean the column name for SQL/Pandas safety
                clean_name = str(col_name).strip().replace(" ", "_")

                try:
                    # 1. Try to evaluate as a formula (e.g. 'UnitsSold + 5')
                    # We format it as 'Target = Expression' so pandas knows where to put the result
                    eval_str = f"{clean_name} = {expression}"
                    df.eval(eval_str, inplace=True)
                except Exception:
                    # 2. Fallback: Treat as a literal value (e.g. 'Pending' or 0)
                    df[clean_name] = expression
        print(f"DEBUG: Final columns: {df.columns.tolist()}")  # CHECK 3: Is the new col here?
        return df

    @staticmethod
    def extract_feature_columns(df: pd.DataFrame, subset_columns: List[str]) -> pd.DataFrame:
        """Rule: Keeps only the specified columns and drops the rest."""
        cols = _ensure_list(subset_columns)
        valid_cols = [c for c in cols if c in df.columns]
        return df[valid_cols]

    @staticmethod
    def convert_datetime_format(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        for entry in mappings:
            col = entry.get("column")
            if col not in df.columns:
                continue

            fmt = entry.get("custom_format") if entry.get("format") == "custom" else entry.get("format")
            print(f"---TRANSFORM: Final Attempting '{col}' with Mixed Logic---")

            # 1. Clean the column strings first
            df[col] = df[col].astype(str).str.strip()

            # 2. Define a helper function to try multiple conversion paths per cell
            def smart_parse(val):
                if pd.isna(val) or val.lower() in ["nan", "none", "null", ""]:
                    return pd.NaT

                # Path A: Try user-provided format if it exists
                if fmt and fmt.strip():
                    try:
                        return pd.to_datetime(val, format=fmt)
                    except:
                        pass  # Fall through to Path B

                # Path B: Standard ISO / US Attempt
                try:
                    return pd.to_datetime(val, dayfirst=False, yearfirst=True)
                except:
                    pass

                # Path C: The "Jan-24" or "24-Jan" fallback
                try:
                    return pd.to_datetime(val)
                except:
                    return pd.NaT

            # Apply the smart parser
            temp_dates = df[col].apply(smart_parse)

            # 3. Format back to string ONLY if a format was requested
            if fmt and fmt.strip():
                # We use a lambda to avoid errors on NaT values
                df[col] = temp_dates.apply(lambda x: x.strftime(fmt) if pd.notnull(x) else None)
            else:
                # Leave as datetime objects (DataTables JS will handle display)
                df[col] = temp_dates
        return df

    @staticmethod
    def apply_string_case(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """
        Applies various string casing transformations to specified columns.
        mappings: List of dicts containing 'column' and 'case_type'
        """
        for entry in mappings:
            if not isinstance(entry, dict):
                continue

            col = entry.get("column")
            case_type = entry.get("case_type", "lower")

            if col in df.columns:
                # We use .astype(str) to ensure no errors on mixed-type columns
                # then apply the corresponding Pandas string method
                if case_type == "lower":
                    df[col] = df[col].astype(str).str.lower()
                elif case_type == "upper":
                    df[col] = df[col].astype(str).str.upper()
                elif case_type == "title":
                    df[col] = df[col].astype(str).str.title()
                elif case_type == "capitalize":
                    df[col] = df[col].astype(str).str.capitalize()
                elif case_type == "swapcase":
                    df[col] = df[col].astype(str).str.swapcase()

        return df

    @staticmethod
    def normalize_json_column(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        """Rule: Converts columns with dynamic nested JSON into flat columns."""
        for entry in mappings:
            json_col = entry.get("column")
            prefix = entry.get("prefix", "")

            if json_col not in df.columns:
                continue

            try:
                print(f"---TRANSFORM: Normalizing JSON column '{json_col}'---")

                def safe_parse_and_flatten(val):
                    if not isinstance(val, str) or not val.strip():
                        return {}
                    try:
                        # Parse string into Python object
                        data = json.loads(val.strip())
                        # Flatten if it's a dictionary; wrap if it's a single value
                        return _recursive_flatten(data) if isinstance(data, dict) else {"value": data}
                    except (json.JSONDecodeError, TypeError):
                        return {}

                # Apply the parsing/flattening row-by-row
                flattened_data = df[json_col].apply(safe_parse_and_flatten).tolist()

                # Use json_normalize to create a DataFrame from the list of flat dicts
                normalized_df = pd.json_normalize(flattened_data)
                normalized_df.index = df.index

                # Apply prefixing for the new columns
                if prefix:
                    normalized_df.columns = [f"{prefix}{c}" for c in normalized_df.columns]

                # Remove original JSON column and join the new data
                df = df.drop(columns=[json_col])
                df = pd.concat([df, normalized_df], axis=1)

            except Exception as e:
                print(f"Error executing normalize_json_column on {json_col}: {str(e)}")

        return df

    @staticmethod
    def convert_dict_to_json(df: pd.DataFrame, subset_columns: List[str]) -> pd.DataFrame:
        """Rule: Converts Python dictionary objects in a column to JSON strings."""
        cols = _ensure_list(subset_columns)
        for col in df.columns.intersection(cols):
            df[col] = df[col].apply(lambda x: json.dumps(x) if isinstance(x, (dict, list)) else x)
        return df

    @staticmethod
    def filter_data(
        df: pd.DataFrame, column: str = None, operator: str = "==", value: str = None, **kwargs
    ) -> pd.DataFrame:
        """
        Filters the dataframe based on a column, operator, and value.
        """
        if not column or column not in df.columns or value is None:
            return df

        # Convert value to numeric if the column is numeric to avoid type errors
        if pd.api.types.is_numeric_dtype(df[column]):
            try:
                comparison_value = float(value)
            except ValueError:
                comparison_value = value
        else:
            comparison_value = str(value)

        # Apply Filtering Logic
        if operator == "==":
            df = df[df[column] == comparison_value]
        elif operator == "!=":
            df = df[df[column] != comparison_value]
        elif operator == ">":
            df = df[df[column] > comparison_value]
        elif operator == "<":
            df = df[df[column] < comparison_value]
        elif operator == ">=":
            df = df[df[column] >= comparison_value]
        elif operator == "<=":
            df = df[df[column] <= comparison_value]
        elif operator == "contains":
            # Safely handle strings and ignore case
            df = df[df[column].astype(str).str.contains(str(value), na=False, case=False)]
        elif operator == "not contains":
            df = df[~df[column].astype(str).str.contains(str(value), na=False, case=False)]

        return df.reset_index(drop=True)

    @staticmethod
    def melt_data(
        df: pd.DataFrame,
        id_vars: List[str],
        value_vars: List[str],
        var_name: str = "Category",
        value_name: str = "Value",
    ) -> pd.DataFrame:
        """
        Rule: Unpivot the dataset from wide to long format.
        """
        if not id_vars:
            return df

        # Ensure id_vars and value_vars exist in current df
        id_vars = [c for c in id_vars if c in df.columns]
        value_vars = [c for c in value_vars if c in df.columns]

        # Perform the melt
        melted = df.melt(id_vars=id_vars, value_vars=value_vars, var_name=var_name, value_name=value_name)

        return melted

    @staticmethod
    def pivot_data(
        df: pd.DataFrame, index_cols: List[str], columns_col: str, value_agg_map: Dict, show_totals: bool = False
    ) -> pd.DataFrame:
        """
        pivot_data: Transforms data from long to wide format with optional hierarchies and totals.
        """
        if not index_cols or not columns_col or not value_agg_map:
            return df

        try:
            # 1. CLEANING: Force the pivot column to uppercase and strip spaces
            # This ensures 'Frank Brown' and 'FRANK  BROWN' become a single column
            df[columns_col] = df[columns_col].astype(str).str.strip().str.upper()

            pivoted = df.pivot_table(
                index=index_cols,
                columns=columns_col,
                values=list(value_agg_map.keys()),
                aggfunc=value_agg_map,
                fill_value=0,
                margins=show_totals,
                margins_name="TOTAL",
            )

            # 2. FLATTENING: Use a clean joiner
            new_cols = []
            for val, col in pivoted.columns:
                # Handle the 'TOTAL' margin safely
                col_label = str(col)
                name = f"{val}_{col_label}" if col_label != "nan" else val
                new_cols.append(name)

            pivoted.columns = new_cols
            pivoted = pivoted.reset_index()

            # 3. SQL SAFETY: Final deduplication check
            # This prevents SQLite from crashing if a collision still exists
            cols = []
            seen = {}
            for c in pivoted.columns:
                c_str = str(c).replace(" ", "_")  # Replace internal spaces with underscores for SQL
                if c_str in seen:
                    seen[c_str] += 1
                    cols.append(f"{c_str}_{seen[c_str]}")
                else:
                    seen[c_str] = 0
                    cols.append(c_str)

            pivoted.columns = cols
            return pivoted

        except Exception as e:
            print(f"Pivot Execution Error: {e}")
            return df

    @staticmethod
    def replace_cell_values(df: pd.DataFrame, mappings: List[Dict]) -> pd.DataFrame:
        for entry in mappings:
            col = entry.get("column")
            old_val = str(entry.get("old_value"))
            new_val = str(entry.get("new_value"))

            if col in df.columns:
                # Check original type
                was_datetime = pd.api.types.is_datetime64_any_dtype(df[col])
                was_numeric = pd.api.types.is_numeric_dtype(df[col])

                # Perform replacement
                df[col] = df[col].astype(str).str.replace(old_val, new_val, regex=False)

                # Try to restore type
                if was_datetime:
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                elif was_numeric:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

        return df


class DataAggregationTool:
    @staticmethod
    def group_and_aggregate(
        df: pd.DataFrame, group_columns: str = None, mappings: List[Dict] = None, **kwargs
    ) -> pd.DataFrame:
        if not group_columns or not mappings:
            return df

        # 1. Clean the Group By list
        if isinstance(group_columns, list):
            group_list = [c for c in group_columns if c in df.columns]
        else:
            group_list = [c.strip() for c in group_columns.split(",") if c.strip() in df.columns]

        # 2. Build the Aggregation Map
        # Example: {'Sales': 'sum', 'Customer': 'nunique'}
        agg_dict = {}
        for entry in mappings:
            col = entry.get("column")
            func = entry.get("function", "sum")
            if col in df.columns:
                # Handle the case where the user wants multiple functions for one column
                if col in agg_dict:
                    if isinstance(agg_dict[col], list):
                        agg_dict[col].append(func)
                    else:
                        agg_dict[col] = [agg_dict[col], func]
                else:
                    agg_dict[col] = func

        if not agg_dict or not group_list:
            return df

        try:
            # 3. Perform Aggregation
            result_df = df.groupby(group_list).agg(agg_dict).reset_index()

            # 4. Flatten Multi-index columns if they exist (happens if 1 col has 2 functions)
            if isinstance(result_df.columns, pd.MultiIndex):
                result_df.columns = [f"{col}_{func}" if func else col for col, func in result_df.columns.values]

            return result_df
        except Exception as e:
            print(f"Multi-Agg Error: {e}")
            return df
