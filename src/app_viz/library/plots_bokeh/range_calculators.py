from bokeh.models import Range1d, FactorRange
import pandas as pd
import numpy as np


class RangeCalculatorMixin:
    """
    Mixin class to calculate and configure plot ranges based on plot type[cite: 9].

    This mixin provides the logic to dynamically determine the boundaries (X and Y ranges)
    and axis labels for various Bokeh chart types, ensuring proper scaling for
    categorical, numerical, and temporal data[cite: 9].
    """

    # --- Setup Methods ---

    def _setup_ranges_and_properties(self, df, x_metric, first_y_metric, plot_type, x_col_type):
        """
        Initializes plot properties and executes initial range calculations[cite: 9].

        Args:
            df (pd.DataFrame): The source dataset[cite: 9].
            x_metric (str): The column name for the X-axis[cite: 9].
            first_y_metric (str): The primary column name for the Y-axis[cite: 9].
            plot_type (str): The specific chart type (e.g., 'vbar', 'scatter')[cite: 9].
            x_col_type (str): The data type of the X column ('categorical', 'datetime', etc.)[cite: 9].
        """
        print("Setting up ranges and properties")
        self.df = df
        self.x_metric = x_metric
        self.first_y_metric = first_y_metric
        self.plot_type = plot_type

        print("x_col_type: {}".format(x_col_type))
        self.is_x_datetime = x_col_type == "datetime"
        # Assuming Categorical includes both string categories and datetime for FactorRange purposes
        self.is_x_categorical = x_col_type == "categorical" or x_col_type == "datetime"

        # 1. Calculate Numerical Range
        self._calculate_numerical_range()

        # 2. Calculate Categorical Range
        self.categorical_range = self._calculate_categorical_range()

    def _calculate_categorical_range(self):
        """
        Generates a FactorRange for categorical or datetime dimensions[cite: 9].

        Returns:
            FactorRange or None: A Bokeh FactorRange object containing sorted unique
            values as strings, or None if the X-axis is purely numerical[cite: 9].
        """
        if not self.is_x_categorical:
            return None

        # FIX: Rely on prepare_datasource (in utils.py) which converts datetime to string.
        # This simplifies the logic to treat all categorical/datetime columns as strings.
        categories = self.df[self.x_metric].astype(str).unique().tolist()
        categories.sort()

        return FactorRange(factors=categories)

    # --- Core Range Calculation Logic ---

    def _calculate_numerical_range(self):
        """
        Calculates a numerical range (min, max + 5% padding) based on the primary Y metric[cite: 9].

        Ensures that data is cleaned of infinities and NaNs before calculation.
        Forces the start of the range to 0 or lower to maintain zero-baseline integrity[cite: 9].

        Returns:
            Range1d: A Bokeh numerical range object with calculated padding[cite: 9].
        """
        y_metric = self.first_y_metric
        df = self.df

        if y_metric in df.columns and pd.api.types.is_numeric_dtype(df[y_metric]):
            # Clean data before calculating min/max
            data = df[y_metric].dropna().replace([np.inf, -np.inf], np.nan).dropna()
            if data.empty:
                self.numerical_range = Range1d(start=0, end=1)
                return self.numerical_range

            y_min = data.min()
            y_max = data.max()

            if y_max == y_min:
                y_max_padded = y_max + 1.0 if y_max >= 0 else y_max * 0.95
            else:
                # Add 5% padding to the top
                padding = (y_max - y_min) * 0.05
                y_max_padded = y_max + padding

            # Ensure the start is at 0 or below the min value
            y_min_final = min(0, y_min)

            self.numerical_range = Range1d(start=y_min_final, end=y_max_padded)
            return self.numerical_range
        else:
            self.numerical_range = Range1d(start=0, end=1)
            return self.numerical_range

    def get_plot_ranges(self, df, x_metric, first_y_metric, plot_type, x_col_type):
        """
        The primary entry point for configuring coordinate systems and axis labels[cite: 9].

        Uses a dynamic method map to dispatch range configuration to specialized
        handlers based on the requested plot type[cite: 9].

        Returns:
            tuple: (x_range, y_range, x_axis_label, y_axis_label)[cite: 9].
        """
        self._setup_ranges_and_properties(df, x_metric, first_y_metric, plot_type, x_col_type)

        # Dynamically call the configuration method based on plot_type.
        method_map = {
            # _config_vbar plot group
            "vbar": "_config_vbar",
            "bar": "_config_vbar",
            "vbar_stack": "_config_vbar",
            "vbar_dodge": "_config_vbar",
            # _config_hbar plot group
            "hbar": "_config_hbar",
            "hbar_stack": "_config_hbar",
            "hbar_dodge": "_config_hbar",
            # _config_boxplot plot group
            "boxplot": "_config_boxplot",
            "whisker": "_config_boxplot",
            # _config_histogram plot group
            "histogram": "_config_histogram",
            # _config_heatmap plot group
            "heatmap": "_config_heatmap",
            # _config_pie plot group
            "pie": "_config_pie",
            "donut": "_config_pie",
            # _config_band_range plot group
            "band": "_config_band_range",
            "band_range": "_config_band_range",
            "box_annotation": "_config_band_range",
            # _config_default plot group
            "line": "_config_default",
            "step": "_config_default",
            "varea": "_config_default",
            "varea_step": "_config_default",
            "area": "_config_default",
            "scatter": "_config_default",
            "circle": "_config_default",
            "hex": "_config_default",
            "patch": "_config_default",
            "rect": "_config_default",
            "ellipse": "_config_default",
            "ray": "_config_default",
        }

        plot_type_key = plot_type.replace("_", "").lower()
        method_name = method_map.get(plot_type.lower(), self._config_default)
        if isinstance(method_name, str):
            config_method = getattr(self, method_name, self._config_default)
        else:
            config_method = self._config_default

        x_range, y_range = config_method()

        return x_range, y_range, self.x_axis_label, self.y_axis_label

    def _config_default(self):
        """
        Default range configuration for standard continuous plots (line, scatter, etc.)[cite: 9].

        Automatically detects if X is datetime, categorical, or numerical and
        applies appropriate Bokeh range objects and capitalized labels[cite: 9].
        """
        x_range = Range1d()

        # X-axis setup
        if self.is_x_datetime:
            x_data = self.df[self.x_metric]
            x_range = Range1d(start=x_data.min(), end=x_data.max())
            self.x_axis_label = f"Time ({self.x_metric.capitalize()})"
        elif self.is_x_categorical and self.categorical_range:
            # If it falls back to default but is categorical, use the FactorRange
            x_range = self.categorical_range
            self.x_axis_label = self.x_metric.capitalize()
        elif self.x_metric in self.df.columns:
            # Assume numerical X
            x_data = self.df[self.x_metric].dropna().replace([np.inf, -np.inf], np.nan).dropna()
            if not x_data.empty:
                x_range = Range1d(start=x_data.min(), end=x_data.max() * 1.05)
            self.x_axis_label = self.x_metric.capitalize()
        else:
            self.x_axis_label = self.x_metric.capitalize()

        # Y-axis setup
        self.y_axis_label = self.first_y_metric.capitalize()
        return x_range, self.numerical_range

    def _config_bar_charts_helper(self, is_horizontal):
        """
        Handles the logic for swapping axes between vertical and horizontal bar charts[cite: 9].

        Args:
            is_horizontal (bool): True for HBar variants, False for VBar variants[cite: 9].
        """

        if self.categorical_range is None:
            self.categorical_range = Range1d(start=0, end=1)

        # The numerical axis (values) must start at 0 for bar charts
        value_range = Range1d(start=0, end=self.numerical_range.end)
        category_range = self.categorical_range

        # Set default labels before swapping/assigning
        value_label = f"Total {self.first_y_metric.capitalize()}"
        category_label = self.x_metric.capitalize()

        if is_horizontal:
            # HBar: X-Axis (Value), Y-Axis (Category)
            x_range = value_range
            y_range = category_range
            self.x_axis_label = value_label
            self.y_axis_label = category_label
        else:
            # VBar: X-Axis (Category), Y-Axis (Value)
            x_range = category_range
            y_range = value_range
            self.x_axis_label = category_label
            self.y_axis_label = value_label

        return x_range, y_range

    def _config_vbar(self):
        """Configures ranges for VBAR charts (VBar, Bar, VBar_Stack)."""
        return self._config_bar_charts_helper(is_horizontal=False)

    def _config_hbar(self):
        """Configures ranges for HBAR charts (HBar, HBar_Stack)."""
        return self._config_bar_charts_helper(is_horizontal=True)

    def _config_boxplot(self):
        """Configures ranges for Box Plot (categorical X, numerical Y)."""
        x_range = self.categorical_range
        self.x_axis_label = self.x_metric.capitalize()

        # Initial Y-range, which will be updated dynamically by the data processor mixin
        self.y_axis_label = self.first_y_metric.capitalize()
        return x_range, Range1d(start=0, end=1)

    def _config_histogram(self):
        """Configures ranges for Histogram (numerical X, Count Y)."""
        # Shares range logic with default plots
        x_range = self.numerical_range
        self.x_axis_label = self.x_metric.capitalize()

        self.y_axis_label = "Count / Frequency"
        # Initial Y-range, which will be updated dynamically by the data processor mixin
        return x_range, Range1d(start=0, end=1)

    def _config_heatmap(self):
        """Configures ranges for Heatmap (categorical X/Y)."""
        self.x_axis_label = self.x_metric.capitalize()
        self.y_axis_label = self.first_y_metric.capitalize()

        # The X range is calculated based on the X-metric
        x_range = self.categorical_range

        # The Y range must be calculated based on the Y-metric (which will be a categorical/dimension for heatmap)
        y_range_values = self.df[self.first_y_metric].unique().astype(str).tolist()
        y_range_values.sort()
        y_range = FactorRange(factors=y_range_values)

        return x_range, y_range

    def _config_band_range(self):
        """Configures ranges for Band Range (categorical or numerical X, numerical Y)."""
        # Shares range logic with default plots
        return self._config_default()

    def _config_pie(self):
        """Configures fixed, square ranges for circular charts (Pie/Donut/Wedge)."""
        x_range = Range1d(-1, 1)
        y_range = Range1d(-1, 1)
        self.x_axis_label = ""
        self.y_axis_label = ""
        return x_range, y_range
