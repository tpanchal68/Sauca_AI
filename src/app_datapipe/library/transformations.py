# src/app_datapipe/library/transformations.py
import pandas as pd
import json

# Import the specific classes from your data_manipulation_tools workhorse
from src.app_datapipe.data_manipulation.data_manipulation_tools import (
    DataCleansingTool as clean,
    DataTransformationTool as transform,
    DataAggregationTool as aggregate,
)


class TransformationLibrary:
    """
    Universal Interpreter for the 23 Data Pipe Rules.
    Strictly reuses functions from data_manipulation_tools.py.
    """

    @staticmethod
    def apply_rule(df: pd.DataFrame, rule_config: dict) -> pd.DataFrame:
        print("Applying data transformation rules...")
        print("rule_config: {}".format(rule_config))

        function = rule_config.get("function")
        params = rule_config.get("params", {})

        # Extract collections from the JSON structure
        subset = params.get("subset_columns", [])
        mappings = params.get("mappings", [])

        # ==========================================
        # SECTION 1: QUALITY & NOISE REDUCTION (CLEAN)
        # ==========================================
        if function == "drop_missing_values":
            return clean.drop_missing_values(
                df, subset_columns=subset, how_condition=params.get("how_condition", "any")
            )

        elif function == "fill_missing_values":
            return clean.fill_missing_values(df, mappings=mappings)

        elif function == "fill_missing_with_agg":
            return clean.fill_missing_with_agg(df, mappings=mappings)

        elif function == "remove_noise":
            # Pass the entire params dict as 'rule_params' as expected by the tool
            return clean.remove_noise(df, rule_params=params)

        elif function == "set_precision_point":
            return clean.set_precision_point(df, subset_columns=subset, decimals=params.get("decimals", 2))

        elif function == "delete_duplicates":
            return clean.delete_duplicates(df, subset_columns=subset)

        elif function == "clip_outliers":
            return clean.clip_outliers(df, mappings=mappings)

        elif function == "strip_whitespace":
            return clean.strip_whitespace(df, subset_columns=subset)

        # ==========================================
        # SECTION 2: TEXT & CHARACTER FORMATTING (TRANSFORM)
        # ==========================================
        elif function == "replace_cell_values":
            return transform.replace_cell_values(df, mappings=mappings)

        elif function == "apply_string_case":
            return transform.apply_string_case(df, mappings=mappings)

        # ==========================================
        # SECTION 3: DATA TYPES & TIME-SERIES (TRANSFORM)
        # ==========================================
        elif function == "convert_column_dtype":
            return transform.convert_column_dtype(df, rule_params=params)

        elif function == "convert_datetime_format":
            return transform.convert_datetime_format(df, mappings=mappings)

        elif function == "split_date_column":
            # Passing params containing 'column' and 'target_format'
            return transform.split_date_column(df, rule_params=params)

        # ==========================================
        # SECTION 4: STRUCTURAL & FEATURE ENGINEERING (TRANSFORM)
        # ==========================================
        elif function == "rename_column_headers":
            return transform.rename_column_headers(df, mappings=mappings)

        elif function == "drop_columns":
            return transform.drop_columns(df, subset_columns=subset)

        elif function == "extract_feature_columns":
            return transform.extract_feature_columns(df, subset_columns=subset)

        elif function == "create_new_column":
            return transform.create_new_column(df, mappings=mappings)

        elif function == "convert_delimited_values":
            return transform.convert_delimited_values(
                df, column=params.get("column"), delimiter=params.get("delimiter", ",")
            )

        # ==========================================
        # SECTION 5: ADVANCED SHAPING & AGGREGATION (TRANSFORM / AGG)
        # ==========================================
        elif function == "normalize_json_column":
            return transform.normalize_json_column(df, mappings=mappings)

        elif function == "convert_dict_to_json":
            return transform.convert_dict_to_json(df, subset_columns=subset)

        elif function == "filter_data":
            return transform.filter_data(df, **params)

        elif function == "melt_data":
            return transform.melt_data(
                df,
                id_vars=params.get("id_vars"),
                value_vars=params.get("value_vars"),
                var_name=params.get("var_name", "Category"),
                value_name=params.get("value_name", "Value"),
            )

        elif function == "pivot_data":
            return transform.pivot_data(
                df,
                index_cols=params.get("index_cols"),
                columns_col=params.get("columns_col"),
                value_agg_map=params.get("value_agg_map"),
                show_totals=params.get("show_totals", False),
            )

        elif function == "group_and_aggregate":
            return aggregate.group_and_aggregate(
                df, group_columns=params.get("groupby"), mappings=params.get("mappings")
            )

        return df
