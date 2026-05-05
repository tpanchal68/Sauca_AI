# src/app_viz/library/plots_bokeh/data_processors.py

import pandas as pd
from bokeh.palettes import Category20
from bokeh.models import ColumnDataSource
import numpy as np
from math import pi


class DataProcessorMixin:
    """
    A mixin class providing robust data processing, aggregation, and statistical
    calculation utilities for the Śauca.AI visualization engine.[cite: 4]

    This mixin handles the transformation of raw DataFrames into formats suitable
    for specialized Bokeh glyphs, including statistical transformations for
    boxplots, histograms, and stacked categorical plots.[cite: 4, 5]
    """

    # --- Plot Type Constants for Aggregation Logic (from dynamic_data_aggregator.py) ---
    _PLOTS_NEEDING_AGGREGATION = {
        "vbar",
        "hbar",
        "vbar_stack",
        "hbar_stack",
        "vbar_dodge",
        "hbar_dodge",
        "pie",
        "donut",
        "line",
        "step",
        "varea",
        "varea_step",
    }
    _DEFAULT_AGGREGATION_MAP = {
        "line": "mean",
        "step": "mean",
    }

    def _get_agg_method(self, y_metric, plot_type, user_agg_method=None):
        """
        Determines the appropriate Pandas aggregation method based on
        Y-metric availability, plot type, and user selection.
        """
        print(f"Determining aggregation method for Plot:{plot_type}, Y:{y_metric}...")

        # 1. If no Y-metric is selected, the operation must be a count.
        if not y_metric:
            return "count"

        # 2. Determine base method: User input takes priority, then plot default, then 'sum'
        base_method = (user_agg_method or "").lower()

        # 3. Plot Type Default Override (only if no user input)
        if not base_method and plot_type and plot_type in self._DEFAULT_AGGREGATION_MAP:
            base_method = self._DEFAULT_AGGREGATION_MAP[plot_type]

        # 4. Final Fallback if still unset (e.g., vbar has no entry in map, defaults to sum)
        agg_method = base_method or "sum"

        # 5. Validation
        if agg_method not in ["sum", "mean", "min", "max", "std", "count", "none"]:
            return "sum"  # Default to sum if unrecognized

        print(f"Final determined agg_method: {agg_method}")
        return agg_method

    # COMBINED and REFACTORED: Aggregates data for all needs (Final Optimization)
    def _aggregate_data(
        self,
        x_metric,
        y_metric,
        plot_type,
        agg_method=None,
        overlay_col=None,
        canvas_hover_metrics=None,
        widget_columns=None,
    ):
        """
        Optimized and self-sufficient aggregation of data based on plot configuration and plot type.

        If agg_method is None, it is determined internally using plot_type and y_metric.

        Args:
            x_metric (str): The column to group by.
            y_metric (str): The column to aggregate (can be None for 'count').
            plot_type (str): The type of plot being created (e.g., 'scatter', 'vbar').
            agg_method (str, optional): The aggregation method (e.g., 'sum', 'count', 'none'). Defaults to None.
            overlay_col (str or list, optional): Secondary column(s) to group by.
            canvas_hover_metrics (list, optional): Columns to include in aggregation using 'first'.
            widget_columns (list, optional): Columns used for filtering widgets to be preserved using 'first'.

        Returns:
            pd.DataFrame: The processed (aggregated or raw) DataFrame.
        """
        print("Performing data aggregation...")

        df_temp = self.df.copy()

        # 1. Determine the final aggregation method if not provided
        if agg_method is None:
            # Pass None for user_agg_method to ensure defaults/plot_type logic applies
            agg_method = self._get_agg_method(y_metric, plot_type, user_agg_method=None)
        else:
            agg_method = agg_method.lower()

        print(f"Starting aggregation for Plot:{plot_type}, X:{x_metric}, Y:{y_metric}, Agg:{agg_method}")

        # --- 2. CRITICAL RAW DATA CHECK ---
        # Rule 1: Plot type doesn't require aggregation (e.g., scatter, boxplot)
        is_raw_data_plot = plot_type not in self._PLOTS_NEEDING_AGGREGATION
        # Rule 2: Explicitly requested raw data (via 'none')
        is_raw_data_requested = agg_method == "none"

        if is_raw_data_plot or is_raw_data_requested:
            print(f"Plot type '{plot_type}' requires raw data or aggregation is '{agg_method}'. Returning raw data.")
            print(f"Hover columns provided '{canvas_hover_metrics}' for data aggregation.")
            print(f"Widget columns provided '{widget_columns}' for data aggregation.")
            # Only select required columns for efficiency and clarity
            required_cols = list(
                set([c for c in [x_metric, y_metric] if c] + (canvas_hover_metrics or []) + (widget_columns or []))
            )

            print(f"Additional required columns '{required_cols}' for data aggregation.")
            # Select columns, drop NaNs on primary axis columns, and return
            # Using dropna on primary axis columns to ensure the plotted points are valid
            if required_cols and all(col in df_temp.columns for col in required_cols):
                return (
                    df_temp[required_cols]
                    .dropna(subset=[c for c in [x_metric, y_metric] if c and c in required_cols])
                    .reset_index(drop=True)
                )

            return df_temp.copy()  # Fallback

        # --- 3. Determine Grouping Columns & Aggregation Dictionary ---

        # Handle list-based overlay_col for grouping (allowing for multiple columns)
        if isinstance(overlay_col, list):
            overlay_cols = [col for col in overlay_col if col and col != "none"]
        elif isinstance(overlay_col, str) and overlay_col and overlay_col != "none":
            overlay_cols = [overlay_col]
        else:
            overlay_cols = []

        print(f"Overlay columns provided '{overlay_cols}' for data aggregation.")
        # Determine the columns to group by
        group_cols = [x_metric] + overlay_cols
        group_cols = [
            col for col in group_cols if col and col in df_temp.columns
        ]  # Filter out empty/None/missing columns

        # Cast grouping columns to string for consistent grouping keys
        for col in group_cols:
            df_temp[col] = df_temp[col].astype(str)

        # Define Aggregation Dictionary
        agg_dict = {}

        # 3.1. Primary Y-Metric
        if agg_method != "count" and y_metric in df_temp.columns:
            agg_dict[y_metric] = agg_method

        # 3.2. Columns to Preserve ('first') for hover/widget details
        metrics_to_preserve = (canvas_hover_metrics or []) + (widget_columns or [])
        metrics_to_preserve = [col for col in metrics_to_preserve if col and col != "none"]
        print(f"Metrics to preserve '{metrics_to_preserve}' for data aggregation.")

        all_known_cols = set(group_cols + ([y_metric] if y_metric else []))

        for col in metrics_to_preserve:
            if col in df_temp.columns and col not in all_known_cols:
                agg_dict[col] = "first"

        # Drop NaNs on the columns required for aggregation (grouping keys and the aggregated value)
        required_subset = list(set(group_cols + ([y_metric] if y_metric and agg_method != "count" else [])))
        print(f"Required subset of columns '{required_subset}' for data aggregation.")
        if required_subset:
            df_temp.dropna(subset=required_subset, inplace=True)

        # --- 4. Perform Aggregation ---
        print("group_cols: {}".format(group_cols))
        print("agg_dict: {}".format(agg_dict))
        if not group_cols:
            print("No groups to include in aggregation.")
            # Single-row aggregation (no grouping)
            if agg_method == "count":
                agg_result = len(df_temp)
                agg_df = pd.DataFrame({y_metric or "count": [agg_result]})
            elif agg_dict:
                agg_result = df_temp.agg(agg_dict)
                agg_df = pd.DataFrame(agg_result).transpose()
            else:
                return pd.DataFrame()

        elif agg_method == "count":
            print("Performing 'count' aggregation.")
            # Count is special: use size() and merge with 'first' metrics
            count_col_name = y_metric or "count"
            df_count = df_temp.groupby(group_cols).size().reset_index(name=count_col_name)

            if agg_dict:
                df_hover_details = df_temp.groupby(group_cols).agg(agg_dict).reset_index()
                agg_df = pd.merge(df_count, df_hover_details, on=group_cols, how="left")
            else:
                agg_df = df_count

        else:
            print("Performing 'sum' aggregation.")
            # Standard aggregation (sum, mean, etc.)
            if not agg_dict:
                return df_temp.copy()

            agg_df = df_temp.groupby(group_cols).agg(agg_dict).reset_index()

        # 5. Post-Processing
        # Clean up column names from multi-level indexing (if any)
        agg_df.columns = ["_".join(col).strip() if isinstance(col, tuple) else col for col in agg_df.columns.values]

        # Ensure the final DataFrame is sorted
        if group_cols:
            agg_df = agg_df.sort_values(by=group_cols, ascending=True)

        return agg_df

    def _calculate_boxplot_stats(self, x_col, y_col):
        """Calculates quartiles (Q1, Q2, Q3, IQR, upper/lower fences) for box plot by category."""
        print("Generating box plot statistics.")
        if not y_col or y_col not in self.df.columns:
            return pd.DataFrame()

        # 1. Group the data by the X-column
        grouped = self.df.groupby(x_col)

        # compute quantiles
        qs = grouped[y_col].quantile([0.25, 0.5, 0.75])
        qs = qs.unstack().reset_index(drop=True)
        print("qs: \n{}".format(qs))
        qs.columns = ["q1", "q2", "q3"]
        qs[x_col] = self.df[x_col]

        # compute IQR outlier bounds
        qs["iqr"] = qs.q3 - qs.q1
        qs["upper"] = qs.q3 + 1.5 * qs.iqr
        qs["lower"] = qs.q1 - 1.5 * qs.iqr

        x_col_dtype = self.df[x_col].dtype
        print("x_col_dtype: {}".format(x_col_dtype))

        for gx_name, gy_name in grouped:
            # 1. Dynamically generate the query string based on data type
            if pd.api.types.is_numeric_dtype(x_col_dtype):
                # Numeric columns: query without quotes (e.g., "x_col==5")
                query_str = f"{x_col}=={gx_name}"
            else:
                # Categorical/String columns: query with repr/quotes (e.g., "x_col=='Books_095'")
                query_str = f"{x_col}=={gx_name!r}"

            # 2. Execute the query and check for empty result before accessing index
            result = qs.query(query_str)

            if result.empty:
                # Handle the case where the group exists in the original data (df) but not in the stats (qs)
                print(f"Warning: Group '{gx_name}' not found in aggregated statistics. Skipping boxplot segment.")
                continue  # Skip to the next group

            # Now it is safe to access the index
            qs_idx = result.index[0]

            sliced_data = gy_name[y_col]

            # the upper whisker is the maximum between q3 and upper
            q3 = qs.loc[qs_idx, "q3"]
            upper = qs.loc[qs_idx, "upper"]
            wiskhi = gy_name[(q3 <= sliced_data) & (sliced_data <= upper)][y_col]
            qs.loc[qs_idx, "upper"] = q3 if len(wiskhi) == 0 else wiskhi.max()

            # the lower whisker is the minimum between q1 and lower
            q1 = qs.loc[qs_idx, "q1"]
            lower = qs.loc[qs_idx, "lower"]
            wisklo = gy_name[(lower <= sliced_data) & (sliced_data <= q1)][y_col]
            qs.loc[qs_idx, "lower"] = q1 if len(wisklo) == 0 else wisklo.min()

        print("qs.head(): \n{}".format(qs.head()))
        print("qs.shape: {}".format(qs.shape))
        stats_df = pd.merge(self.df, qs, on=x_col, how="left")
        stats_df = stats_df.reset_index(drop=True)
        print("stats_df.head(): \n{}".format(stats_df.head()))
        print("stats_df.shape: {}".format(stats_df.shape))

        return stats_df

    def _calculate_histogram_data(self, y_col, bins=10):
        """Calculates bins and counts for a histogram."""

        print("df.head(): \n{}".format(self.df.head()))
        print("df.shape: {}".format(self.df.shape))

        data_len = len(self.df[y_col])
        y_min = self.df[y_col].min()
        y_max = self.df[y_col].max()
        print("data_len: {}".format(data_len))
        y_axis_series = pd.Series(self.df[y_col])
        # print("y_axis_series: {}".format(y_axis_series))

        # bin_method = "default"
        bin_method = "freedman_diaconis_rule"
        # bin_method = "sturge_rule"
        # bin_method = "numpy_histogram_bin_edges"

        if bin_method == "sturge_rule":
            bin_count = int(np.ceil(np.log2(data_len)) + 1)
            print("sturge_rule bin_count: {}".format(bin_count))
        elif bin_method == "freedman_diaconis_rule":
            q1 = y_axis_series.quantile(0.25)
            q3 = y_axis_series.quantile(0.75)
            iqr = q3 - q1
            bin_width = (2 * iqr) / (data_len ** (1 / 3))
            bin_count = int(np.ceil((y_max - y_min) / bin_width))
            print("fd bin_count: {}".format(bin_count))
        elif bin_method == "numpy_histogram_bin_edges":
            bin_nums = np.histogram_bin_edges(self.df[y_col])
            bin_count = len(bin_nums)
            print("numpy bin_count: {}".format(bin_count))
        else:
            bin_count = np.linspace(-3, 3, bins)
            print("hardcoded bin_count: {}".format(bin_count))

        hist, edges = np.histogram(y_axis_series, density=True, bins=bin_count)
        print("hist: {}".format(hist))
        print("edges: {}".format(edges))

        # Create a DataFrame for the quad glyph
        agg_df = pd.DataFrame({"count": hist, "left": edges[:-1], "right": edges[1:]})
        return agg_df

    def _calculate_heatmap_data(self, x_col, y_col, agg_method="count"):
        """Aggregates data for a heatmap (counts/sums in a 2D grid)."""
        # Heatmap aggregation is a 2D grouping (x_col and y_col)
        if not x_col or not y_col:
            return pd.DataFrame()

        group_cols = [x_col, y_col]
        agg_metric = "count_value"

        if agg_method == "count" or not agg_method:
            agg_df = self.df.groupby(group_cols).size().reset_index(name=agg_metric)
        else:
            # Assuming y_col is also the value column for aggregation
            agg_df = self.df.groupby(group_cols)[y_col].agg(agg_method).reset_index(name=agg_metric)

        # Convert group keys to string for FactorRange compatibility
        agg_df[x_col] = agg_df[x_col].astype(str)
        agg_df[y_col] = agg_df[y_col].astype(str)

        # The final source will contain: x_col, y_col, and the aggregated count/value
        return agg_df

    def _calculate_band_range_stats(self, x_metric, y_metric):
        """Calculates mean and standard deviation bands for a continuous x-axis (band_range plot)."""
        if x_metric not in self.df.columns or y_metric not in self.df.columns:
            return None

        df_temp = self.df.copy()

        # For band_range, if X is categorical, treat it as such for grouping
        if not pd.api.types.is_numeric_dtype(df_temp[x_metric]):
            df_temp[x_metric] = df_temp[x_metric].astype(str)

        stats = df_temp.groupby(x_metric)[y_metric].agg(["min", "max", "mean", "std"]).reset_index()
        stats.columns = ["x_category", "y_min", "y_max", "y_avg", "y_std"]

        stats["y_plus_std"] = stats["y_avg"] + stats["y_std"].fillna(0)
        stats["y_minus_std"] = stats["y_avg"] - stats["y_std"].fillna(0)

        # Update Y-axis range to accommodate the bands
        if self.plot and self.plot.y_range:
            y_max_padded = stats["y_plus_std"].max() * 1.05
            y_min_final = min(0, stats["y_minus_std"].min())
            self.plot.y_range.end = max(self.plot.y_range.end, y_max_padded)
            self.plot.y_range.start = min(self.plot.y_range.start, y_min_final)

        return stats

    def _calculate_angles(self, agg_df, x_metric, y_metric):
        """Calculates angle and percentage columns for circular charts."""
        if x_metric not in agg_df.columns or y_metric not in agg_df.columns:
            return None

        # 1. Calculate Angles
        total = agg_df[y_metric].sum()
        agg_df["angle"] = agg_df[y_metric] / total * 2 * pi
        agg_df["start_angle"] = agg_df["angle"].cumsum().shift(1).fillna(0)
        agg_df["end_angle"] = agg_df["start_angle"] + agg_df["angle"]

        # 2. Assign Colors
        N = len(agg_df)
        if N > 20:
            palette = Category20[20] * (N // 20 + 1)
        else:
            palette = Category20[N] if N > 2 else Category20[3]

        agg_df["color"] = palette[:N]

        # calculate percentage
        total = agg_df[y_metric].sum()

        if total > 0:
            agg_df["angle"] = (agg_df[y_metric] / total) * 2 * pi
            # Calculate percentage for tooltip
            agg_df["percentage"] = (agg_df[y_metric] / total) * 100
        else:
            agg_df["angle"] = 0
            agg_df["percentage"] = 0

        return agg_df

    def _calculate_vbar_stack_range(self, agg_df, groups, y_metric):
        """
        Calculates the maximum total height for a stacked bar chart (vbar_stack or hbar_stack).

        Args:
            agg_df (pd.DataFrame): The aggregated DataFrame with stacking columns.
            groups (list): List of stacking column names (from overlay_selection).
            y_metric (str): The original numerical column.
        """
        if agg_df.empty:
            return 1  # Default max if data is empty

        # If there are stacking groups, calculate the total sum for each row (each x_category)
        if groups:
            # Sum across all stacking columns to get the total height of each bar
            agg_df["total_stack_sum"] = agg_df[groups].sum(axis=1)
            y_max = agg_df["total_stack_sum"].max()
        else:
            # If no stacking (simple vbar), just find the max of the single value column
            y_max = agg_df[y_metric].max()

        # Add 5% padding to the top for visual comfort
        y_max_padded = y_max * 1.05
        return max(y_max_padded, 1)  # Ensure max is at least 1

    def _calculate_vbar_dodge_range(self, agg_df, groups):
        """
        Calculates the maximum value across all dodged bars (no stacking).

        Args:
            agg_df (pd.DataFrame): The aggregated DataFrame with dodged columns.
            groups (list): List of dodged column names (from overlay_selection).
        """
        if agg_df.empty or not groups:
            return 1  # Default max

        # Find the maximum value across all columns in the 'groups' list (using .values.max() for speed)
        y_max = agg_df[groups].values.max()

        # Add 5% padding to the top for visual comfort
        y_max_padded = y_max * 1.05
        return max(y_max_padded, 1)  # Ensure max is at least 1
