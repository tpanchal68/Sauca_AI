import numpy as np
import pandas as pd
from bokeh.transform import dodge, linear_cmap, factor_cmap
from bokeh.models import (
    ColumnDataSource,
    HoverTool,
    Band,
    ColorBar,
    BoxAnnotation,
    NumeralTickFormatter,
    DatetimeTickFormatter,
    Range1d,
    LinearColorMapper,
    CategoricalColorMapper,
    CategoricalTicker,
    BasicTicker,
    Whisker,
)
from bokeh.palettes import Category20, Viridis256, Spectral11, Turbo256
from src.app_viz.library.plots_bokeh.data_processors import DataProcessorMixin

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)


class BasePlotter(DataProcessorMixin):
    """
    Abstract Base Strategy Class for the Śauca.AI visualization engine.

    This class serves as the core coordinator between raw data, user configuration,
    and Bokeh figure objects. It manages shared state such as axis configurations,
    legend positioning, and dynamic hover tools.

    Attributes:
        plot_fig (bokeh.plotting.figure): The active figure object to be modified.
        df (pd.DataFrame): A local copy of the dataset for processing.
        config (dict): Plot-specific parameters (colors, types, metrics).
        x_col (str): The primary independent variable dimension.
        y_col (str): The primary dependent variable/metric.
    """

    def __init__(
        self, figure, df, trace_config, x_col, plot_title, column_groups, canvas_hover_metrics, widget_columns
    ):
        self.plot_fig = figure
        self.df = df.copy()
        self.config = trace_config
        self.legend_location = trace_config.get("legend_location", "top_right")
        self.x_col = x_col
        self.y_col = trace_config.get("y_metric")
        self.color = trace_config.get("trace_color", "blue")
        self.source_agg = None
        self.plot_title = plot_title
        self.column_groups = column_groups
        self.canvas_hover_metrics = [col for col in canvas_hover_metrics if col and col != "none"]
        print("self.canvas_hover_metrics: {}".format(self.canvas_hover_metrics))
        self.widget_columns = widget_columns

        # Ensure overlay is a list of columns (or empty list)
        self.overlay = trace_config.get("overlay_selections", ["none"])
        self.overlay = [col for col in self.overlay if col and col != "none"]
        print("self.overlay: {}".format(self.overlay))
        if not isinstance(self.overlay, list):
            self.overlay = [self.overlay]
        # Remove 'none' if other options exist
        if "none" in self.overlay and len(self.overlay) > 1:
            self.overlay.remove("none")

    def _update_numerical_range(self, calculated_max: float, is_horizontal: bool = False):
        """
        Dynamically recalibrates the primary numerical axis to accommodate new data.

        Ensures that traces remain visible when data exceeds the initial default
        range by updating the 'end' property of the active Range1d object.
        """
        # Determine the numerical axis range object (Y-range by default, X-range if horizontal)
        numerical_range = self.plot_fig.x_range if is_horizontal else self.plot_fig.y_range

        # Only proceed if the range is a mutable Range1d object (standard numerical range)
        if isinstance(numerical_range, Range1d):
            current_end = numerical_range.end

            # Check if the new data's calculated max is greater than the current range end
            if calculated_max > current_end:
                # Extend the range end to the new, larger value
                numerical_range.end = calculated_max

    def _format_column_name(self, col: str) -> str:
        """Converts a column name (e.g., 'sales_region') into a human-readable label (e.g., 'Sales Region')."""
        return col.replace("_", " ").title()

    def _get_hover_tool(self):
        """
        Constructs context-aware tooltips based on the current plot state.

        Automatically switches between standard metric labels and dynamic
        group/value pairs ($name/@$name) for stacked or dodged charts.
        """
        # Consolidate all columns that should be available for hover.
        hover_cols = self.config.get("custom_hover_metrics", []) + self.canvas_hover_metrics + self.widget_columns

        unique_hover_cols = []
        seen = set()
        x_base_col = self.x_col[0] if isinstance(self.x_col, tuple) and self.x_col else self.x_col

        # --- FIX START: Detect Stack/Dodge plots ---
        is_stacked_or_dodged = self.config["plot_type"] in ["vbar_stack", "hbar_stack", "vbar_dodge", "hbar_dodge"]

        # 1. Handle Y Metric (Value)
        if is_stacked_or_dodged:
            # For stacked/dodged, the 'value' is dynamically located in the column named after the series ($name)
            # We add a special tuple for this: ("Label", "Value")
            # $name gives the column name (e.g., "2021"), @$name gives the value in that column
            unique_hover_cols.append(("Group", "$name"))
            unique_hover_cols.append(("Value", "@$name"))
            # We do NOT add self.y_col here because that column doesn't exist in pivoted data
        else:
            # Standard logic
            if self.y_col and self.y_col not in seen:
                unique_hover_cols.append(self.y_col)
                seen.add(self.y_col)

        # 2. Handle X Metric
        if x_base_col and x_base_col not in seen:
            unique_hover_cols.append(x_base_col)
            seen.add(x_base_col)

        # 3. Add all other specified hover columns
        for col in hover_cols:
            if col and col not in seen:
                unique_hover_cols.append(col)
                seen.add(col)

        for overlay_col in self.overlay:
            if overlay_col not in seen:
                unique_hover_cols.append(overlay_col)
                seen.add(overlay_col)

        tooltips = []
        for item in unique_hover_cols:
            if isinstance(item, tuple):
                tooltips.append(item)
            else:
                tooltips.append((item.capitalize(), f"@{item}"))

        return HoverTool(tooltips=tooltips)

    @property
    def is_circular_plot(self):
        """Helper to determine if current plot is a pie/donut chart."""
        return self.config["plot_type"] in ["pie", "donut"]

    @property
    def is_x_datetime(self):
        """Helper to check if the X-metric is a datetime column."""
        return self.x_col in self.column_groups.get("datetime", [])

    @property
    def is_x_categorical(self):
        """Helper to check if the X-metric is a categorical column."""
        # Treat datetime also as categorical since we convert it to string for FactorRange
        return self.x_col in self.column_groups.get("categorical", []) or self.is_x_datetime

    @property
    def is_hbar_plot(self):
        """Helper to check if the plot type is a horizontal bar chart."""
        return self.config["plot_type"] in ["hbar", "hbar_stack", "hbar_dodge"]

    def _configure_aesthetics(self):
        """
        Applies a standardized visual theme to the Bokeh figure.

        Configures axis labels, grid visibility (prioritizing value axes),
        tick formatters (Numeral/Datetime), and circular plot constraints.
        """

        # --- Circular Plot Aesthetics ---
        if self.is_circular_plot:
            self.plot_fig.aspect_ratio = 1  # Ensure square aspect ratio
            self.plot_fig.xgrid.visible = False
            self.plot_fig.ygrid.visible = False
            self.plot_fig.xaxis.visible = False
            self.plot_fig.yaxis.visible = False

        # --- Common Title/Outline/Grid Configuration ---
        self.plot_fig.title.text = self.plot_title
        self.plot_fig.title.text_font_size = "14pt"
        self.plot_fig.title.align = "center"
        self.plot_fig.title.text_color = "#333333"
        self.plot_fig.outline_line_color = "#cccccc"

        self.plot_fig.xaxis.axis_label_text_font_size = "12pt"
        self.plot_fig.yaxis.axis_label_text_font_size = "12pt"
        self.plot_fig.xaxis.major_tick_line_color = "black"
        self.plot_fig.yaxis.major_tick_line_color = "black"

        # Legend Configuration
        self.plot_fig.legend.location = self.legend_location
        self.plot_fig.legend.click_policy = "hide"

        # Border Configuration
        self.plot_fig.min_border_left = 50
        self.plot_fig.min_border_right = 50
        self.plot_fig.min_border_top = 20
        self.plot_fig.min_border_bottom = 20

        self.plot_fig.axis.minor_tick_line_color = None

        # Grid Configuration: Keep grid lines only on the *value* axis for clarity.
        if self.is_hbar_plot:
            # HBAR: X is Value Axis, Y is Label Axis. Keep X grid.
            self.plot_fig.xgrid.grid_line_color = "black"
            self.plot_fig.ygrid.grid_line_color = None  # Remove grid on the label axis
        elif self.config["plot_type"] == "heatmap":  # NEW: Heatmaps are categorical on both axes (no value grid)
            self.plot_fig.xgrid.grid_line_color = None
            self.plot_fig.ygrid.grid_line_color = None
        elif not self.is_circular_plot:
            # VBAR/Line/Scatter: Y is Value Axis, X is Label Axis. Keep Y grid.
            self.plot_fig.ygrid.grid_line_color = "black"
            self.plot_fig.xgrid.grid_line_color = None  # Remove grid on the label axis

        self.plot_fig.xgrid.grid_line_alpha = 0.1
        self.plot_fig.ygrid.grid_line_alpha = 0.3

        # --- 1. Configure Value Axis (Numeral Formatter) ---
        if self.is_hbar_plot:
            # HBAR: X is Value Axis (Numerical)
            self.plot_fig.xaxis.formatter = NumeralTickFormatter(format="0,0")
        # Explicitly skip applying the numerical formatter to the Y-axis for heatmaps,
        # which are always categorical on the Y-axis.
        elif self.config["plot_type"] == "heatmap":
            # Skip formatter; FactorRange handles categorical Y-axis.
            pass
        else:
            # VBAR/Line/Scatter: Y is Value Axis (Numerical)
            self.plot_fig.yaxis.formatter = NumeralTickFormatter(format="0,0")

        # --- 2. Configure Label Axis (Type, Orientation, Formatter) ---

        # Case A: X-Axis is Datetime
        if self.is_x_datetime:
            self.plot_fig.x_axis_type = "datetime"
            self.plot_fig.xaxis.formatter = DatetimeTickFormatter(
                hours=["%H:%M"], days=["%m/%d"], months=["%Y %m"], years=["%Y"]
            )
            # 45 degrees in radians for VBAR-like label
            self.plot_fig.xaxis.major_label_orientation = 0.785398

        # Case B: X-Axis is Categorical
        elif self.is_x_categorical:
            if self.is_hbar_plot:
                # HBAR: Y is Categorical (Label). Use 0 for horizontal labels.
                self.plot_fig.yaxis.major_label_orientation = 0
            else:
                # VBAR/Line/Scatter: X is Categorical (Label). Use 45 deg for rotation.
                self.plot_fig.xaxis.major_label_orientation = 0.785398

        # Case C: X-Axis is Numerical (and not HBAR)
        else:
            self.plot_fig.xaxis.major_label_orientation = 0  # Horizontal

    def _get_aggregated_data(self, plot_type: str) -> pd.DataFrame:
        """
        Prepares and aggregates the data for a specific plot type using the
        optimized DataProcessorMixin._aggregate_data function.

        This method centralizes the correct parameter passing (including the
        required plot_type and optional agg_method).
        """
        # Retrieve the user's explicit aggregation choice (can be None)

        agg_df = self._aggregate_data(
            x_metric=self.x_col,
            y_metric=self.y_col,
            plot_type=plot_type,
            overlay_col=self.overlay[0] if self.overlay else None,
            canvas_hover_metrics=self.canvas_hover_metrics,
            widget_columns=self.widget_columns,
        )

        return agg_df

    def get_plot(self, source: ColumnDataSource):
        """Placeholder for the main plotting logic."""
        raise NotImplementedError


# ----------------------------------------------------------------------
# CATEGORICAL PLOTTER
# ----------------------------------------------------------------------


class CategoricalPlotter(BasePlotter):
    """
    Orchestrator for categorical visualizations, including Bar and Stacked charts.

    Handles complex data pivots required for side-by-side (dodged) or
    vertical (stacked) bar representations using pivoted DataFrames.
    """

    def create_pivot_table(
        self,
        df: pd.DataFrame,
        values: str,
        index: list,
        columns: str = None,
        aggfunc: str = "sum",
        new_table_name: str = "pivot_table",
    ) -> pd.DataFrame:
        """Rule: Create a pivot table to summarize data. Requires values, index, and aggregation function."""
        print(f"---TRANSFORM: Creating pivot table '{new_table_name}'---")

        # cols_list = [c.strip() for c in columns.split(',')] if columns else None

        agg_func_map = {"mean": np.mean, "sum": np.sum, "count": "count", "min": "min", "max": np.max}
        func = agg_func_map.get(aggfunc.lower(), "sum")
        print("index: {}".format(index))
        pivot_df = df.pivot_table(index=index, columns=columns, values=values, aggfunc=func).fillna(0).reset_index()

        return pivot_df

    def _aggregate_categorical_data(self):
        """
        Prepares raw data into categorical groups, factors, and pivot columns.

        Implements chronological sorting for date-like categories and lexical
        sorting for strings to ensure consistent axis alignment.
        """
        plot_type = self.config["plot_type"]
        agg_df = self._get_aggregated_data(plot_type)
        print("agg_df.head(): \n{}".format(agg_df.head()))
        print("agg_df.shape: {}".format(agg_df.shape))
        agg_df_columns = agg_df.columns.unique().tolist()
        print("agg_df_columns: {}".format(agg_df_columns))
        print("---" * 20)

        if agg_df.empty:
            self.source_agg = ColumnDataSource(pd.DataFrame())
            return pd.DataFrame(), [], []

        self.source_agg = ColumnDataSource(agg_df.to_dict(orient="list"))
        # 1. Get the overlay column needed for the pivot and ensure the overlay column is a string for pivoting
        print("self.overlay: {}".format(list(self.overlay)))
        pivot_column = self.overlay[0] if self.overlay and self.overlay[0] in agg_df.columns else None
        print("pivot_column: {}".format(pivot_column))

        if pivot_column is None:
            # Simple aggregation path for vbar/hbar
            pivoted_df = agg_df.reset_index()
            groups = []
        else:
            agg_df[pivot_column] = agg_df[pivot_column].astype(str)
            group_factors = agg_df[pivot_column].unique().tolist()
            group_factors = [str(f) for f in group_factors]

            # 2. Attempt to sort chronologically if the overlay column looks like a date/time field.
            if group_factors and ("-" in group_factors[0] or "/" in group_factors[0]):
                try:
                    # Sort by converting to datetime (handles 'YYYY-MM-DD' or similar)
                    group_factors.sort(key=lambda x: pd.to_datetime(x, errors="coerce"))
                except Exception:
                    # Fallback to lexical sort if conversion fails
                    group_factors.sort()
            else:
                # Default lexical sort for all other categorical strings
                group_factors.sort()

            index_col_list = [col for col in agg_df_columns if col not in [self.y_col, pivot_column]]
            print("index_col_list: {}".format(index_col_list))
            print("pivot_column: {}".format(pivot_column))

            # 3. Perform the final pivot (Required for dodge/stack charts)
            pivoted_df = self.create_pivot_table(
                agg_df,
                index=index_col_list,
                columns=pivot_column,
                values=self.y_col,
            )
            pivoted_df_cols = pivoted_df.columns.tolist()
            groups = list(set(pivoted_df_cols) - set(agg_df_columns))

        # 4. Create the source from the now-sorted DataFrame
        pivoted_df = pivoted_df.sort_values(by=self.x_col, ascending=True).reset_index(drop=True)
        x_factors = pivoted_df[self.x_col].unique().tolist()
        self.source_agg = ColumnDataSource(pivoted_df.to_dict(orient="list"))

        return pivoted_df, x_factors, groups

    def get_plot(self, source: ColumnDataSource):
        plot_type = self.config["plot_type"]

        df_pivot, x_factors, groups = self._aggregate_categorical_data()
        print("df_pivot.head(): \n{}".format(df_pivot.head()))
        print("x_factors: {}".format(x_factors))
        print("groups: {}".format(groups))
        print("df_pivot.columns: {}".format(df_pivot.columns.tolist()))

        # 4. Calculate new ranges
        x_range = self.plot_fig.x_range
        y_range = self.plot_fig.y_range

        # --- Range Calculation and Update (Required for Stack/Dodge) ---
        is_horizontal = plot_type in ["hbar", "hbar_stack", "hbar_dodge"]
        y_max_padded = 0
        if plot_type in ["vbar_stack", "hbar_stack"]:
            # Assumed to be correct and uses df_pivot and groups
            y_max_padded = self._calculate_vbar_stack_range(df_pivot, groups, self.y_col)
        elif plot_type in ["vbar_dodge", "hbar_dodge"]:
            y_max_padded = self._calculate_vbar_dodge_range(df_pivot, groups)
        else:  # Simple vbar/hbar
            y_max_padded = df_pivot[self.y_col].max() * 1.05

        if y_max_padded > 0:
            # Universal range update using the new helper
            self._update_numerical_range(y_max_padded, is_horizontal=is_horizontal)
            if isinstance(y_range, Range1d):
                y_range.end = y_max_padded
            elif isinstance(x_range, Range1d):
                x_range.end = y_max_padded

        renderers = []

        # --- Prepare Colors (Used for Stack/Dodge) ---
        colors = []
        if groups:
            palette = Category20[len(groups)] if len(groups) <= 20 else Spectral11 * (len(groups) // 11 + 1)
            colors = [palette[i % len(palette)] for i in range(len(groups))]

        # --- Plotting Logic ---

        if plot_type == "vbar_stack":
            renderers = self.plot_fig.vbar_stack(
                stackers=groups,
                x=self.x_col,
                width=0.9,
                color=colors,
                legend_label=groups,
                name=groups,
                source=self.source_agg,
            )

        elif plot_type == "hbar_stack":
            renderers = self.plot_fig.hbar_stack(
                stackers=groups,
                y=self.x_col,
                height=0.9,
                color=colors,
                legend_label=groups,
                name=groups,
                source=self.source_agg,
            )

        elif plot_type == "vbar_dodge":
            DODGE_WIDTH = 0.8
            group_width = DODGE_WIDTH / len(groups)
            start_offset = -(DODGE_WIDTH / 2) + (group_width / 2)
            for i, group in enumerate(groups):
                renderer = self.plot_fig.vbar(
                    x=dodge(self.x_col, start_offset + (i * group_width), range=x_range),
                    top=group,
                    width=0.8 / len(groups),
                    fill_color=colors[i],
                    line_color="white",
                    legend_label=group,
                    name=group,
                    source=self.source_agg,
                )
                renderers.append(renderer)

        elif plot_type == "hbar_dodge":
            DODGE_HEIGHT = 0.8
            group_height = DODGE_HEIGHT / len(groups)
            start_offset = -(DODGE_HEIGHT / 2) + (group_height / 2)
            for i, group in enumerate(groups):
                renderer = self.plot_fig.hbar(
                    y=dodge(self.x_col, start_offset + (i * group_height), range=y_range),
                    right=group,
                    height=0.8 / len(groups),
                    fill_color=colors[i],
                    line_color="white",
                    legend_label=group,
                    name=group,
                    source=self.source_agg,
                )
                renderers.append(renderer)

        if plot_type == "vbar":
            renderer = self.plot_fig.vbar(
                x=self.x_col,
                top=self.y_col,
                width=0.9,
                color=self.color,
                legend_label=self.y_col.capitalize(),
                source=self.source_agg,
            )
            renderers.append(renderer)

        elif plot_type == "hbar":
            renderer = self.plot_fig.hbar(
                y=self.x_col,
                right=self.y_col,
                height=0.9,
                color=self.color,
                legend_label=self.y_col.capitalize(),
                source=self.source_agg,
            )
            renderers.append(renderer)

        self.plot_fig.tags.append(
            {
                "is_aggregated": True,
                "agg_source_name": self.source_agg.name,  # Ensure source has a name!
                "x_col": self.x_col,
                "y_col": self.y_col,
                "plot_type": plot_type,
            }
        )

        # --- Final steps ---
        self._configure_aesthetics()
        if renderers:
            return renderers
        else:
            return None


# ----------------------------------------------------------------------
# CONTINUOUS PLOTTER
# ----------------------------------------------------------------------


class ContinuousPlotter(BasePlotter):
    """
    Handles sequential and area-based plots such as Lines, Steps, and Bands.

    Specializes in rolling statistical calculations (mean and standard deviation)
    to create shaded 'band' regions for trend analysis.
    """

    def get_plot(self, source: ColumnDataSource):
        plot_type = self.config["plot_type"]
        print("Preparing plot: {} ".format(plot_type))
        renderer = None

        agg_df = self._get_aggregated_data(plot_type)
        if agg_df.empty:
            self.source_agg = ColumnDataSource(pd.DataFrame())
        else:
            self.source_agg = ColumnDataSource(agg_df.to_dict(orient="list"))

        # FIX: Dynamically update Y-range based on new data max
        if self.y_col and self.y_col in agg_df.columns:
            # Add 5% padding
            y_max_padded = agg_df[self.y_col].max() * 1.05
            self._update_numerical_range(y_max_padded, is_horizontal=False)

        if plot_type == "line":
            renderer = self.plot_fig.line(
                x=self.x_col,
                y=self.y_col,
                source=self.source_agg,
                line_width=2,
                color=self.color,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "step":
            renderer = self.plot_fig.step(
                x=self.x_col,
                y=self.y_col,
                source=self.source_agg,
                line_width=2,
                color=self.color,
                mode="center",
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "varea":
            renderer = self.plot_fig.varea(
                x=self.x_col,
                y1=0,
                y2=self.y_col,
                source=self.source_agg,
                fill_alpha=0.5,
                color=self.color,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "varea_step":
            self.plot_fig.step(
                x=self.x_col,
                y=self.y_col,
                source=self.source_agg,
                line_width=2,
                color=self.color,
                mode="center",
                legend_label=self.y_col.capitalize(),
            )
            renderer = self.plot_fig.varea(
                x=self.x_col,
                y1=0,
                y2=self.y_col,
                source=self.source_agg,
                fill_alpha=0.2,
                color=self.color,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type in ["band", "band_range"]:
            renderer = self._create_band_plot(source, self.x_col, self.y_col)

        self.plot_fig.tags.append(
            {
                "is_aggregated": True,
                "agg_source_name": self.source_agg.name,
                "x_col": self.x_col,
                "y_col": self.y_col,
                "plot_type": plot_type,
            }
        )

        self._configure_aesthetics()
        # --- Final steps ---
        if renderer:
            return renderer
        else:
            return None

    def _create_band_plot(self, p_source, x_axis, y_axis):
        """Creates a Band plot (a shaded region between two columns)."""

        df = pd.DataFrame(p_source.data)
        print("df.shape: {}".format(df.shape))
        print("df.head(): \n{}".format(df.head()))
        print("df.columns: {}".format(df.columns.tolist()))

        print("df[y_axis]: \n{}".format(df[y_axis]))
        df2 = df[y_axis].rolling(window=300).agg({"y_mean": "mean", "y_std": "std"})

        df = pd.concat([df, df2], axis=1)
        df["lower"] = df.y_mean - df.y_std
        df["upper"] = df.y_mean + df.y_std
        df = df.reset_index()
        print("df.shape: {}".format(df.shape))
        print("df.head(): \n{}".format(df.head()))
        print("df.columns: {}".format(df.columns.tolist()))

        p_source = ColumnDataSource(df.to_dict(orient="list"))

        self.plot_fig.scatter(
            x=x_axis,
            y=y_axis,
            source=p_source,
            color=self.color,
            size=self.config.get("size", 6),
            marker=self.config.get("marker", "dot"),
            fill_alpha=self.config.get("fill_alpha", 0.4),
        )
        self.plot_fig.line(
            x=x_axis, y="y_mean", line_dash=(10, 7), line_width=2, source=p_source, legend_label=self.y_col.capitalize()
        )
        band_renderer = self.plot_fig.add_layout(
            Band(
                base=x_axis,
                lower="lower",
                upper="upper",
                source=p_source,
                fill_alpha=0.3,
                fill_color="yellow",
                line_color=self.color,
                line_width=1,
                line_alpha=0.5,
            )
        )

        return band_renderer


# ----------------------------------------------------------------------
# GLYPH PLOTTER
# ----------------------------------------------------------------------


class GlyphPlotter(BasePlotter):
    """
    Renders fundamental geometric markers including Scatters, Hexes, and Rects.

    Features a robust dual colorbar system capable of mapping both
    numerical gradients (LinearMapper) and categorical factors (FactorMapper).
    """

    def get_plot(self, source: ColumnDataSource):
        plot_type = self.config["plot_type"]
        print("Preparing plot: {} ".format(plot_type))
        renderer = None

        if plot_type in ["scatter", "circle"]:
            # FIX: Dynamically update Y-range based on source data before plotting
            if self.y_col and self.y_col in source.data:
                df_source = pd.DataFrame(source.data)
                # Add 5% padding
                y_max_padded = df_source[self.y_col].max() * 1.05
                self._update_numerical_range(y_max_padded, is_horizontal=False)
            renderer = self._create_scatter_plot(source, self.x_col, self.y_col)

        elif plot_type == "hex":
            renderer = self.plot_fig.hex(
                x=self.x_col,
                y=self.y_col,
                source=source,
                size=8,
                fill_color=self.color,
                line_color=self.color,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "rect":
            # Rect requires width and height. Using fixed values for now.
            renderer = self.plot_fig.rect(
                x=self.x_col,
                y=self.y_col,
                source=source,
                width=0.8,
                height=0.8,
                fill_color=self.color,
                line_color=self.color,
                line_width=1,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "ellipse":
            # Ellipse requires width, height, and angle. Using fixed values.
            renderer = self.plot_fig.ellipse(
                x=self.x_col,
                y=self.y_col,
                source=source,
                width=0.8,
                height=0.4,
                angle=0,
                fill_color=self.color,
                line_color=self.color,
                line_width=1,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "ray":
            # Ray requires length and angle
            renderer = self.plot_fig.ray(
                x=self.x_col,
                y=self.y_col,
                source=source,
                length=50,
                angle=0,
                line_color=self.color,
                line_width=2,
                legend_label=self.y_col.capitalize(),
            )

        elif plot_type == "area":
            renderer = self.plot_fig.area(
                x=self.x_col,
                y=self.y_col,
                source=source,
                fill_color=self.color,
                line_color=self.color,
                alpha=0.4,
                legend_label=self.y_col.capitalize(),
            )

        # --- Final steps ---
        self._configure_aesthetics()
        # --- Final steps ---
        if renderer:
            return renderer
        else:
            return None

    def _create_scatter_plot(self, p_source, x_axis, y_axis):
        """
        Creates the scatter plot with robust Dual ColorBars (Numerical & Categorical).
        """
        # Use the first overlay column for coloring
        color_column = self.overlay[0] if self.overlay and self.overlay[0] != "none" else None

        is_numerical = False
        active_mapper = None
        active_color_spec = self.color

        # Default Label
        single_trace_label = self._format_column_name(self.y_col) if self.y_col else "Trace"

        # --- 1. Determine Initial State ---
        if color_column:
            is_numerical = color_column in self.column_groups["numerical"]

            if is_numerical:
                min_val = self.df[color_column].min()
                max_val = self.df[color_column].max()
                active_mapper = linear_cmap(field_name=color_column, palette=Turbo256, low=min_val, high=max_val)
                active_color_spec = active_mapper
            else:
                categories = self.df[color_column].unique().astype(str).tolist()
                categories.sort()

                # Dynamic Palette Sizing
                base_pal = Category20[20]
                palette = base_pal
                if len(categories) > 20:
                    palette = (base_pal * (len(categories) // 20 + 1))[: len(categories)]
                else:
                    palette = base_pal[: len(categories)]

                active_mapper = factor_cmap(field_name=color_column, palette=palette, factors=categories)
                active_color_spec = active_mapper

        # --- 2. Create Renderers ---
        legend_kwargs = {}
        if not color_column:
            legend_kwargs["legend_label"] = single_trace_label

        plot_renderer = self.plot_fig.scatter(
            x=x_axis,
            y=y_axis,
            source=p_source,
            **legend_kwargs,
            size=self.config.get("size", 6),
            marker=self.config.get("marker", "circle"),
            fill_color=active_color_spec,
            line_color=active_color_spec,
            fill_alpha=self.config.get("fill_alpha", 0.6),
        )

        # --- 3. Construct DUAL ColorBars ---

        # A. Numerical ColorBar
        if is_numerical and color_column:
            mapper_num = active_mapper["transform"]
            title_num = self._format_column_name(color_column)
            vis_num = True
        else:
            mapper_num = LinearColorMapper(palette=Turbo256, low=0, high=1)
            title_num = "Numerical"
            vis_num = False

        cbar_num = ColorBar(
            color_mapper=mapper_num,
            ticker=BasicTicker(),  # <--- EXPLICIT TICKER
            title=title_num,
            title_text_font_style="italic",
            title_text_font_size="12px",
            title_text_align="right",
            location="top_right",
            visible=vis_num,
            name="cbar_num",
        )
        self.plot_fig.add_layout(cbar_num, "right")

        # B. Categorical ColorBar
        # --- Robust Initialization Logic ---

        # 1. Find fallback data (first available categorical column)
        fallback_cat_col = None
        for col in self.overlay:
            if col and col not in self.column_groups.get("numerical", []):
                fallback_cat_col = col
                break

        # 2. Prepare real initial data (prevents "dummy" ticker lock-in)
        init_factors = [""]
        init_palette = Category20[3]

        target_col = color_column if (color_column and not is_numerical) else fallback_cat_col

        if target_col and target_col in self.df.columns:
            init_factors = sorted(self.df[target_col].astype(str).unique().tolist())

            # Palette Sizing
            base_pal = Category20[20]
            if len(init_factors) <= 20:
                init_palette = [base_pal[i % 20] for i in range(len(init_factors))]
            else:
                init_palette = (base_pal * (len(init_factors) // 20 + 1))[: len(init_factors)]

        # 3. Create Mapper
        if not is_numerical and color_column:
            mapper_cat = active_mapper["transform"]
            title_cat = self._format_column_name(color_column)
            vis_cat = True
        else:
            mapper_cat = CategoricalColorMapper(palette=init_palette, factors=init_factors)
            title_cat = "Categorical"
            vis_cat = False

        cbar_cat = ColorBar(
            color_mapper=mapper_cat,
            ticker=CategoricalTicker(),  # <--- CRITICAL FIX: EXPLICIT TICKER
            title=title_cat,
            title_text_font_style="italic",
            title_text_font_size="12px",
            title_text_align="right",
            location="top_right",
            visible=vis_cat,
            name="cbar_cat",
        )
        self.plot_fig.add_layout(cbar_cat, "right")

        return plot_renderer


# ----------------------------------------------------------------------
# STATISTICAL PLOTTER
# ----------------------------------------------------------------------


class StatisticalPlotter(BasePlotter):
    """
    Generates complex analytical views like Boxplots, Histograms, and Heatmaps.

    Implements advanced statistical layouts including whisker calculations
    for outliers and pre-binned quad plots for distribution analysis.
    """

    def get_plot(self, source: ColumnDataSource):
        plot_type = self.config["plot_type"]
        print("Preparing plot: {} ".format(plot_type))
        renderer = None

        # The BoxAnnotation is an exception as it is a layout annotation, not a renderer using a ColumnDataSource.
        if plot_type == "box_annotation":
            renderer = self._create_box_annotation()
        else:
            # All other statistical plots require calculated data
            self._get_statistical_data(plot_type, self.x_col, self.y_col)
            if plot_type == "histogram":
                if not self.source_agg or not self.source_agg.data:
                    return None
            else:
                if not self.source_agg or not self.source_agg.data or self.source_agg.data.get(self.x_col) is None:
                    return None

            if plot_type == "boxplot" or plot_type == "whisker":
                renderer = self._create_boxplot()
            elif plot_type == "histogram":
                renderer = self._create_histogram()
            elif plot_type == "heatmap":
                renderer = self._create_heatmap()
            else:
                renderer = None  # Fallback

        # --- Final steps ---
        self._configure_aesthetics()
        if renderer:
            return renderer
        else:
            return None

    def _get_statistical_data(self, plot_type, x_col, y_col):
        """Prepares aggregated data for statistical plots (boxplot, histogram, etc.)"""
        print("Preparing statistical data for plot: {} ".format(plot_type))
        # Use a consistent name for the grouping/value column if aggregation is 2D
        agg_value_col = "count_value"

        if plot_type in ["boxplot", "whisker"]:
            agg_df = self._calculate_boxplot_stats(x_col, y_col)
            agg_df = agg_df.reset_index(drop=True)
        elif plot_type == "histogram":
            # Histogram typically only depends on the y_col (the variable being binned)
            agg_df = self._calculate_histogram_data(y_col)
            agg_df = agg_df.reset_index(drop=True)
        elif plot_type == "heatmap":
            # Heatmap depends on both X and Y (the two dimensions)
            agg_df = self._calculate_heatmap_data(x_col, y_col)
            agg_df = agg_df.reset_index(drop=True)
        else:
            agg_df = pd.DataFrame()

        print("agg_df.head(): \n{}".format(agg_df.head()))
        print("agg_df.shape: {}".format(agg_df.shape))
        print("agg_df.columns: {}".format(agg_df.columns.values))

        self.source_agg = ColumnDataSource(agg_df.to_dict(orient="list"))
        print("self.source_agg.data: {}".format(self.source_agg.data))
        print("self.source_agg.data columns: {}".format(list(self.source_agg.data)))

        return self.source_agg

    def _create_boxplot(self):
        """Creates the boxplot and whiskers using the Bokeh API."""
        print("Preparing boxplot")
        x_col = self.x_col

        agg_df = pd.DataFrame(self.source_agg.data)
        agg_df = agg_df.reset_index(drop=True)
        x_col_vals = list(sorted(agg_df[x_col].unique()))
        print("x_col_vals: {}".format(x_col_vals))

        # outliers
        outlier_df = agg_df[~agg_df[self.y_col].between(agg_df.lower, agg_df.upper)]
        outlier_df = outlier_df.reset_index(drop=True)
        print("outlier_df.head(): \n{}".format(outlier_df.head()))
        print("outlier_df.shape: {}".format(outlier_df.shape))

        # --- FIX START: Dynamic Palette Scaling ---
        N = len(x_col_vals)
        base_pal = Category20[20]

        # Scale the palette if N > 20
        if N > 20:
            # Repeat the base palette to cover all N factors
            palette = (base_pal * (N // 20 + 1))[:N]
        else:
            # Use a subset of the palette if N <= 20
            palette = base_pal[:N]
        # --- FIX END ---

        # -----------------------------------------------------------
        # 2. FIX: Calculate the required Y-Range and Update the Figure
        # -----------------------------------------------------------
        if not agg_df.empty:
            # Find the range based on the whiskers ('upper' and 'lower')
            y_min = agg_df["lower"].min()
            y_max = agg_df["upper"].max()

            # Check if outliers exist and adjust range if necessary
            if not outlier_df.empty:
                y_col = self.y_col
                outlier_min = outlier_df[y_col].min()
                outlier_max = outlier_df[y_col].max()

                y_min = min(y_min, outlier_min)
                y_max = max(y_max, outlier_max)

            # Add padding (e.g., 10%) to the calculated range for visual space
            y_range_span = y_max - y_min
            padding = y_range_span * 0.10

            # Ensure a sensible range even if all data points are the same
            if padding == 0:
                padding = y_max * 0.10 if y_max != 0 else 1

                # Update the plot's Y-range object
            self.plot_fig.y_range = Range1d(start=y_min - padding, end=y_max + padding)

        # outlier range
        whisker = Whisker(base=x_col, upper="upper", lower="lower", source=self.source_agg)
        whisker.upper_head.size = whisker.lower_head.size = 20
        self.plot_fig.add_layout(whisker)

        # quantile boxes
        # Use the dynamically sized palette
        color_map = factor_cmap(x_col, palette=palette, factors=x_col_vals)
        # print("color_map: {}".format(color_map))

        self.plot_fig.vbar(x_col, 0.7, "q2", "q3", source=self.source_agg, color=color_map, line_color="black")
        self.plot_fig.vbar(x_col, 0.7, "q1", "q2", source=self.source_agg, color=color_map, line_color="black")

        box_renderer = self.plot_fig.scatter(
            x=x_col, y=self.y_col, source=outlier_df, size=6, alpha=0.3, color=color_map
        )

        return box_renderer

    def _create_histogram(self):
        """Creates a histogram (quad plot on pre-binned data)."""
        print("Preparing histogram")

        # Assuming the source_agg contains: ['left', 'right', 'count']
        hist_renderer = self.plot_fig.quad(
            top="count",
            bottom=0,
            left="left",
            right="right",
            source=self.source_agg,
            fill_color=self.color,
            line_color="white",
            line_width=1,
            fill_alpha=0.7,
            legend_label=self._format_column_name(self.x_col),
        )
        # Probability density function
        np_linespace = np.linspace(-3.0, 3.0, 100)
        pdf = np.exp(-0.5 * np_linespace**2) / np.sqrt(2.0 * np.pi)
        self.plot_fig.line(
            np_linespace, pdf, line_width=2, line_color="navy", legend_label=self._format_column_name(self.x_col)
        )

        return hist_renderer

    def _create_heatmap(self):
        """Creates a rectangular heatmap."""
        print("Preparing heatmap")
        x_col = self.x_col
        y_col = self.y_col
        count_col = "count_value"  # The column containing the aggregated count/value

        agg_df = pd.DataFrame(self.source_agg.data)
        agg_df = agg_df.reset_index(drop=True)

        if agg_df.empty:
            return None

        agg_df = agg_df.sort_values(by=[x_col, y_col], ascending=[True, True])
        # Get min/max for color mapping
        min_val = agg_df[count_col].min()
        max_val = agg_df[count_col].max()

        # Color Mapper
        color_mapper = linear_cmap(field_name=count_col, palette=Viridis256, low=min_val, high=max_val)

        # Renderer
        renderer = self.plot_fig.rect(
            x=x_col,
            y=y_col,
            width=1,
            height=1,
            source=self.source_agg,
            line_color=None,
            fill_color=color_mapper,
        )

        # Color Bar
        color_bar = ColorBar(
            color_mapper=color_mapper["transform"],
            title=f"Aggregated {self._format_column_name(self.y_col)}",
            location=(0, 0),
            title_text_font_style="italic",
            orientation="horizontal",
        )
        self.plot_fig.add_layout(color_bar, "below")

        return renderer

    def _create_box_annotation(self):
        """Creates a BoxAnnotation plot."""
        plot_type = self.config["plot_type"]
        print("Preparing plot: {} ".format(plot_type))
        renderer = None

        agg_df = self._get_aggregated_data("line")
        # print("agg_df.head(): \n{}".format(agg_df.head()))

        if agg_df.empty:
            self.source_agg = ColumnDataSource(pd.DataFrame())
        else:
            self.source_agg = ColumnDataSource(agg_df.to_dict(orient="list"))

        renderer = self.plot_fig.line(
            self.x_col,
            self.y_col,
            source=self.source_agg,
            color=self.color,
            legend_label=self._format_column_name(self.x_col),
        )

        y_min = agg_df[self.y_col].min()
        y_max = agg_df[self.y_col].max()
        mid_bottom = y_min * 1.5
        mid_top = y_max * 0.60

        low_box = BoxAnnotation(top=mid_bottom, fill_alpha=0.2, fill_color="#D55E00")
        mid_box = BoxAnnotation(bottom=mid_bottom, top=mid_top, fill_alpha=0.2, fill_color="#0072B2")
        high_box = BoxAnnotation(bottom=mid_top, fill_alpha=0.2, fill_color="#D55E00")

        self.plot_fig.add_layout(low_box)
        self.plot_fig.add_layout(mid_box)
        self.plot_fig.add_layout(high_box)

        return renderer

    # ----------------------------------------------------------------------


# CIRCULAR PLOTTER
# ----------------------------------------------------------------------


class CircularPlotter(BasePlotter):
    """
    Manages angular visualizations such as Pie and Donut charts.

    Calculates wedge start/end angles in radians and manages radius-based
    label placement for optimal geometric fit.
    """

    def get_plot(self, source: ColumnDataSource):
        plot_type = self.config["plot_type"]
        print("Preparing plot: {} ".format(plot_type))
        renderer = None

        agg_df = self._get_aggregated_data(plot_type)
        if agg_df.empty:
            self.source_agg = ColumnDataSource(pd.DataFrame())
        else:
            self.source_agg = ColumnDataSource(agg_df.to_dict(orient="list"))

        angle_df = self._calculate_angles(agg_df, self.x_col, self.y_col)
        print("angle_df.head(): \n{}".format(angle_df.head()))
        print("angle_df.shape: {}".format(angle_df.shape))
        print("angle_df.columns: {}".format(angle_df.columns.tolist()))

        self.source_agg = ColumnDataSource(angle_df.to_dict(orient="list"))

        # --- NEW CONSTANTS FOR CIRCULAR PLOTS ---
        # Reduced outer radius for better fit within the fixed figure range
        OUTER_RADIUS = 0.4
        CENTER_X = 0
        CENTER_Y = 0
        # Radius for placing the percentage label (inside the wedge)
        LABEL_RADIUS = 0.85  # UPDATED: Consistent radius for better alignment
        # Inner radius for donut chart (keeping it 40% of the new outer radius)
        DONUT_INNER_RADIUS = 0.4 * OUTER_RADIUS

        if plot_type == "pie":
            renderer = self.plot_fig.wedge(
                x=CENTER_X,
                y=CENTER_Y,
                radius=OUTER_RADIUS,
                start_angle="start_angle",
                end_angle="end_angle",
                line_color="white",
                fill_color="color",
                legend_field=self.x_col,
                source=self.source_agg,
            )

        elif plot_type == "donut":
            renderer = self.plot_fig.annular_wedge(
                x=CENTER_X,
                y=CENTER_Y,
                outer_radius=OUTER_RADIUS,
                inner_radius=DONUT_INNER_RADIUS,
                start_angle="start_angle",
                end_angle="end_angle",
                line_color="white",
                fill_color="color",
                legend_field=self.x_col,
                source=self.source_agg,
            )

        # Ensure source has a unique name for lookup
        if not self.source_agg.name:
            self.source_agg.name = f"agg_source_{self.x_col}_{self.y_col}"

        self.plot_fig.tags.append(
            {
                "is_aggregated": True,
                "agg_source_name": self.source_agg.name,
                "x_col": self.x_col,
                "y_col": self.y_col,
                "plot_type": plot_type,
            }
        )
        # --- Final steps ---
        self._configure_aesthetics()
        if renderer:
            return renderer
        else:
            return None
