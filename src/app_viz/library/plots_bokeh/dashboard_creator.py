# src/app_viz/library/plots_bokeh/dashboard_creator.py
"""
Bokeh Dashboard Orchestration Engine for Śauca.AI.

This module implements the BokehVisualizer class, which follows the Director
design pattern to build complex, interactive dashboards. It manages the
lifecycle of data sources, widget instantiation, plot coordination, and
the generation of CustomJS callbacks for client-side filtering.
"""

from bokeh.palettes import Turbo256, Category20
from bokeh.plotting import figure
from bokeh.embed import components
from bokeh.layouts import column, row, gridplot, Column
from bokeh.models import CustomJS, Select, ColumnDataSource, Div, RangeSlider, CheckboxGroup, Toggle, HoverTool
from bokeh.models.widgets.tables import DataTable, TableColumn, StringFormatter, NumberFormatter
from src.app_viz.library.plots_bokeh.plot_strategies import (
    CategoricalPlotter,
    ContinuousPlotter,
    GlyphPlotter,
    StatisticalPlotter,
    CircularPlotter,
    BasePlotter,
)
from bokeh.resources import CDN
from bokeh.themes import built_in_themes
from bokeh.io import curdoc
from src.app_viz.library.plots_bokeh.utils import prepare_datasource
from src.app_viz.library.plots_bokeh.plot_js import generate_filter_js_code
from src.app_viz.library.plots_bokeh.range_calculators import RangeCalculatorMixin
import pandas as pd


class BokehVisualizer:
    """
    Main Director class responsible for assembling the Bokeh Dashboard.
    It transforms structured form configuration data into a fully interactive
    web dashboard.
    """

    def __init__(self, df):
        """Initializes the visualizer with a primary dataset and shared data sources."""
        # The raw, clean DataFrame that is the source of all data
        self.df = prepare_datasource(df)

        # The main, shared data source for all plots and widgets
        # It holds the currently *filtered* data.
        self.source = ColumnDataSource(self.df.to_dict(orient="list"))

        # A static copy of the data used by CustomJS for filtering
        self.original_data = self.df.to_dict(orient="list")

        # Store column groups based on the DataFrame (The Stable Method)
        self.column_groups = self._get_column_groups(df)

        # Map for tracking widget details for JS generation
        self.widgets_map = {}

    def _get_column_groups(self, df):
        """Groups DataFrame columns into numerical, categorical, and datetime types (stable method)."""
        numerical_cols = []
        categorical_cols = []
        datetime_cols = []
        type_map = {}

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                numerical_cols.append(col)
                type_map[col] = "numerical"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                datetime_cols.append(col)
                type_map[col] = "datetime"
            else:
                categorical_cols.append(col)
                type_map[col] = "categorical"

        return {
            "numerical": numerical_cols,
            "categorical": categorical_cols,
            "datetime": datetime_cols,
            "type_map": type_map,
            "all": numerical_cols + categorical_cols + datetime_cols,
        }

    def _format_column_name(self, col: str) -> str:
        """Converts a column name (e.g., 'sales_region') into a human-readable label (e.g., 'Sales Region')."""
        # Replace underscores with spaces
        label = col.replace("_", " ")
        # Capitalize the first letter of each word (Title Case)
        label = label.title()
        return label

    class PlotRangeCalculator(RangeCalculatorMixin):
        """Helper class to calculate ranges before figure creation."""

        def __init__(self, df, x_metric, y_metric, plot_type, column_groups):
            self.df = df
            self.x_metric = x_metric
            self.first_y_metric = y_metric
            self.plot_type = plot_type
            self.column_groups = column_groups
            self.x_col_type = self._get_x_col_type()

        def _get_x_col_type(self):
            """Determine the column type for the X-metric."""
            for col_type, cols in self.column_groups.items():
                if self.x_metric in cols:
                    return col_type
            return "categorical"

        def get_ranges_and_labels(self):
            """Call the main range calculation method from the Mixin."""
            return self.get_plot_ranges(self.df, self.x_metric, self.first_y_metric, self.plot_type, self.x_col_type)

    def _get_plotter_class(self, plot_type: str):
        """Maps plot type string to the appropriate Plotter class."""
        if plot_type in ["line", "step", "varea", "varea_step", "band_range", "band"]:
            return ContinuousPlotter
        elif plot_type in ["scatter", "circle", "hex", "rect", "ellipse", "ray"]:
            return GlyphPlotter
        elif plot_type in ["bar", "vbar", "hbar", "vbar_stack", "hbar_stack", "vbar_dodge", "hbar_dodge"]:
            return CategoricalPlotter
        elif plot_type in ["boxplot", "whisker", "histogram", "heatmap", "box_annotation"]:
            return StatisticalPlotter
        elif plot_type in ["pie", "donut"]:
            return CircularPlotter
        else:
            return GlyphPlotter

    def _create_data_table(self):
        """
        Creates a Bokeh DataTable linked to the main, filterable ColumnDataSource.
        """

        # 1. Define Table Columns (TableColumn expects a list of column definitions)
        columns = []

        # Use all columns in the original DataFrame for the table display
        for col_name in self.df.columns:
            title = col_name.replace("_", " ").title()

            # Determine the appropriate formatter based on data type
            col_type = self.column_groups.get("type_map", {}).get(col_name)

            if col_type == "numerical":
                # Use NumberFormatter instance for numerical data
                formatter = NumberFormatter(format="0,0.00")
            elif col_type == "datetime":
                # Dates are already strings (from prepare_datasource), use StringFormatter
                formatter = StringFormatter(font_style="italic")
            else:
                # Default to StringFormatter instance for categorical/text data
                formatter = StringFormatter()

            # The formatter argument MUST be an instance of a CellFormatter class
            columns.append(TableColumn(field=col_name, title=title, formatter=formatter))

        # 2. Create the DataTable
        data_table = DataTable(
            source=self.source,
            columns=columns,
            selectable=True,
            editable=False,
            height=300,
            sizing_mode="stretch_width",
        )

        # 💡 FIX: Create a styled header Div for the top border and title
        header_div = Div(
            text="""
                <div style="
                    border: 1px solid #444; 
                    border-bottom: none; 
                    border-radius: 5px 5px 0 0; 
                    padding: 10px 15px; 
                    background-color: #212529;
                    box-sizing: border-box;
                    width: 100%;
                ">
                    <h3 style="margin: 0; color: #f8f9fa;">Raw Data Records</h3>
                </div>
                """,
            sizing_mode="stretch_width",
            height=45,
        )
        # 💡 FIX: Create a styled footer Div for the bottom border and padding
        footer_div = Div(
            text="""
                <div style="
                    border: 1px solid #444; 
                    border-top: none; 
                    border-radius: 0 0 5px 5px; 
                    padding-bottom: 15px;
                    background-color: #212529; 
                    box-sizing: border-box;
                    width: 100%;
                "></div>
                """,
            sizing_mode="stretch_width",
            height=15,
        )

        # 3. Wrap the Header, DataTable, and Footer in a Column
        # Use spacing=0 to ensure the borders meet without a gap
        enhanced_data_table = column(
            header_div,
            data_table,
            footer_div,
            sizing_mode="stretch_width",
            spacing=0,  # CRITICAL: Ensures the Div borders touch the table
        )

        return enhanced_data_table

    def _create_overlay_widget(self, form_data):
        """
        Creates the Select widget for dynamic overlay selection.
        If no valid columns are available for overlay, returns None.
        """
        print("Creating Overlay Widget")

        plot_configs = form_data.get("plots", [])
        print("plot_configs", plot_configs)

        raw_overlay_selections = []
        for i, plot_config in enumerate(plot_configs):
            trace_configs = plot_config.get("traces", [])
            print("trace_configs", trace_configs)
            for j, trace_config in enumerate(trace_configs):
                # Get the configured overlay selections (list of available columns)
                raw_overlay_selections.extend(trace_config.get("overlay_selections", []))

        raw_overlay_selections = [col for col in raw_overlay_selections if col and col != "none"]
        print("raw_overlay_selections", raw_overlay_selections)

        # Combine numerical and categorical columns, excluding x_metric and y_metric from being re-selected
        x_col = form_data.get("x_metric")
        y_col = form_data.get("y_metric")

        overlay_selections = raw_overlay_selections
        if isinstance(raw_overlay_selections, str):
            overlay_selections = [s.strip() for s in raw_overlay_selections.split(",") if s.strip()]

        print("overlay_selections", overlay_selections)
        selectable_cols = []
        for col_type, cols in self.column_groups.items():
            if col_type in ["numerical", "categorical"]:
                selectable_cols.extend(cols)

        # Filter the selections to only include valid columns
        selectable_cols_set = set(selectable_cols)
        overlay_list = [item for item in overlay_selections if item in selectable_cols_set]
        overlay_list = [col for col in overlay_list if col != x_col and col != y_col]
        overlay_list = sorted(list(set(overlay_list)))

        # NEW: If the list of valid overlay columns is empty, return ""
        if not overlay_list:
            return None

        # The default initial value is the first sorted column (no 'none' option)
        initial_value = overlay_list[0]

        # 1. Check for submitted value for the actual widget being created ('overlay_select')
        submitted_single_value = form_data.get("overlay_select")
        if submitted_single_value and submitted_single_value in overlay_list:
            initial_value = submitted_single_value

        overlay_widget = Select(
            name="overlay_select", title="Overlay Column:", value=initial_value, options=overlay_list
        )

        self.widgets_map["overlay_select"] = {
            "type": "select",
            "columns": overlay_list,
            "widget_id": "overlay_select",  # FIX: Added widget_id
        }

        return overlay_widget

    def _create_widgets(self, form_data: dict):
        """
        Creates Bokeh widget instances based on form data and prepares the widgets_map.
        """
        print("Creating Bokeh widgets...")
        widgets = []
        widget_configs = form_data.get("widgets", [])
        # Force widget_map to clear for this run
        self.widgets_map = {}

        for i, config in enumerate(widget_configs):
            widget_instance = None
            widget_type = config.get("widget_type")
            widget_column = config.get("widget_column")

            if not widget_column:
                continue

            # Use a stable name for the JS arguments
            widget_js_name = f"widget_{i}_{widget_column}"

            # Determine the column type to get choices/range
            col_type = self.column_groups.get("type_map", {}).get(widget_column)

            self.widgets_map[widget_column] = {
                "type": widget_type,
                "widget_id": widget_js_name,
            }

            if widget_type == "select":
                choices = self.df[widget_column].unique().astype(str).tolist()
                choices.sort()
                choices.insert(0, "All")
                widget_instance = Select(
                    name=widget_js_name,
                    title=f"{widget_column.capitalize()} Filter:",
                    options=choices,
                    value="All",
                    width=200,
                )

            elif widget_type == "multiselect" or widget_type == "checkbox":
                if col_type == "categorical":
                    labels = self.df[widget_column].unique().astype(str).tolist()
                    labels.sort()

                    widget_instance = CheckboxGroup(
                        name=widget_js_name,
                        labels=labels,
                        active=[i for i in range(len(labels))],  # All active by default
                        width=200,
                    )
                else:
                    continue

            elif widget_type == "rangeslider" or widget_type == "slider":
                if col_type == "numerical":
                    min_val = self.df[widget_column].min()
                    max_val = self.df[widget_column].max()

                    widget_instance = RangeSlider(
                        name=widget_js_name,
                        title=f"{widget_column.capitalize()} Range:",
                        start=min_val,
                        end=max_val,
                        value=(min_val, max_val),
                        step=(max_val - min_val) / 100 or 1,
                        width=200,
                        format=("0.0a"),
                    )
                else:
                    continue

            elif widget_type == "button":
                labels = self.df[widget_column].unique().astype(str).tolist()
                labels.sort()

                if len(labels) > 0:
                    widget_instance = Toggle(
                        name=widget_js_name,
                        label=f"Filter by {widget_column.capitalize()} (Show: {labels[0]})",
                        button_type="default",
                        active=False,
                    )
                else:
                    continue

            else:
                continue

            if widget_instance:
                widgets.append(widget_instance)

        # NEW: Add the overlay selection widget for scatter and circle plot only
        plot_configs = form_data.get("plots", [])
        print("plot_configs", plot_configs)

        for i, plot_config in enumerate(plot_configs):
            trace_configs = plot_config.get("traces", [])
            print("trace_configs: ", trace_configs)
            print("trace_configs 0: ", trace_configs[0])
            plot_type = trace_configs[0].get("plot_type", [])
            print("plot_type: ", plot_type)
            if plot_type == "circle" or plot_type == "scatter":
                widgets.append(self._create_overlay_widget(form_data))
                print("widgets after overlay:", widgets)

        return widgets

    def _extract_widget_columns(self, form_data: dict) -> list:
        """
        Extracts the list of unique columns used by all filtering widgets
        from the form data structure.
        """
        widget_cols = []
        # The 'widgets' key in form_data holds a list of widget configuration dictionaries
        for widget_config in form_data.get("widgets", []):
            col = widget_config.get("widget_column")
            if col and col != "none":
                widget_cols.append(col)

        # Return only unique column names
        return list(set(widget_cols))

    def _generate_widget_js_args(self, plots, widgets, table_source):
        """
        Maps widgets and other necessary objects to CustomJS arguments.
        (The 'plots' argument is a list of Bokeh figure objects, not Plotter instances)
        """

        # 1. The input 'plots' is already a list of Bokeh figure objects.
        bokeh_plots = plots

        # 2. Collect all unique aggregated sources from all renderers across all plots
        agg_sources = []
        for bokeh_plot in bokeh_plots:
            for renderer in bokeh_plot.renderers:
                source = renderer.data_source
                # Only include sources that are NOT the main source (i.e., aggregated sources)
                if source != self.source and source not in agg_sources:
                    agg_sources.append(source)

        # 3. Find the main plot details for coloring logic by inspecting the figure
        color_bar_num = None
        color_bar_cat = None
        main_plot_y_metric = None

        if bokeh_plots:
            main_plot = bokeh_plots[0]

            # Try to find the ColorBar objects in the plot's boundary elements
            # We now search by the name we assigned in plot_strategies.py
            for loc in [main_plot.above, main_plot.below, main_plot.left, main_plot.right]:
                for item in loc:
                    if hasattr(item, "name"):
                        if item.name == "cbar_num":
                            color_bar_num = item
                        elif item.name == "cbar_cat":
                            color_bar_cat = item

            # Try to infer y_metric from plot tags (if the Plotter classes store it there)
            if main_plot.tags:
                y_metric_tag = next((t for t in main_plot.tags if isinstance(t, dict) and "y_metric" in t), None)
                if y_metric_tag:
                    main_plot_y_metric = y_metric_tag.get("y_metric")

        # 4. The dictionary passed directly to CustomJS (js_args)
        js_args = {
            "source": self.source,
            "table_source": table_source,
            "original_data": self.original_data,
            "plots": bokeh_plots,  # Pass Bokeh figures
            "col_types_map": self.column_groups.get("type_map", {}),  # Correct key for JS
            "agg_sources": agg_sources,
            "widget_map": self.widgets_map,
            # Required for plot_js coloring logic
            "color_bar_num": color_bar_num,
            "color_bar_cat": color_bar_cat,
            "main_plot_y_metric": main_plot_y_metric,
            "Turbo256": Turbo256,
            "Category20": Category20,
        }

        # 5. Add widget instances to JS arguments by their assigned name
        for widget in widgets:
            if isinstance(widget, Column):
                # For Checkbox (which is wrapped in a Column), use the second child
                js_args[widget.children[1].name] = widget.children[1]
            else:
                js_args[widget.name] = widget

        return js_args

    def _generate_summary_panel(self, summary_cols: list) -> Div:
        """
        Generates an HTML Div containing summary statistics for selected columns.
        """
        # Filter out 'none' or empty selections
        valid_cols = [col for col in summary_cols if col and col != "none" and col in self.df.columns]

        if not valid_cols:
            return Div(text="", sizing_mode="stretch_width")

        html_parts = ["""
        <div style="background-color: #1a1d20; border: 1px solid #444; border-radius: 5px; padding: 20px; margin-bottom: 20px; width: 100%; box-sizing: border-box;">
            <h2 style="text-align: center; margin-top: 0; color: #0dcaf0; margin-bottom: 20px;">📊 Data Summary</h2>
            <div style="display: flex; flex-direction: row; flex-wrap: wrap; gap: 20px; justify-content: flex-start; width: 100%; box-sizing: border-box;">
        """]

        for col in valid_cols:
            card_content = ""

            # 1. Numerical Summary
            if col in self.column_groups["numerical"]:
                total = self.df[col].sum()
                avg = self.df[col].mean()
                min_val = self.df[col].min()
                max_val = self.df[col].max()

                card_content = f"""
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>Total:</strong> {total:,.2f}</div>
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>Avg:</strong> {avg:,.2f}</div>
                    <div style="font-size: 0.9em; color: #666; text-align: center;">Min: {min_val:,.2f} | Max: {max_val:,.2f}</div>
                """

            # 2. Datetime Summary
            elif col in self.column_groups["datetime"]:
                min_date = self.df[col].min()
                max_date = self.df[col].max()
                min_str = min_date.strftime("%Y-%m-%d") if pd.notnull(min_date) else "N/A"
                max_str = max_date.strftime("%Y-%m-%d") if pd.notnull(max_date) else "N/A"

                card_content = f"""
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>Start:</strong> {min_str}</div>
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>End:</strong> {max_str}</div>
                """

            # 3. Categorical Summary
            else:
                count = len(self.df)
                unique_count = self.df[col].nunique()

                card_content = f"""
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>Total Rows:</strong> {count:,}</div>
                    <div style="font-size: 1.1em; text-align: center; margin-bottom: 5px;"><strong>Unique Values:</strong> {unique_count:,}</div>
                """

            formatted_col_name = self._format_column_name(col)

            html_parts.append(f"""
                <div style="flex: 1 1 200px; background: #2c3034; border: 1px solid #495057; border-radius: 8px; padding: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); box-sizing: border-box; color: #e9ecef;">
                    <h3 style="text-align: center; margin: 0 0 15px 0; border-bottom: 2px solid #495057; padding-bottom: 10px; color: #f8f9fa;">{self._format_column_name(col)}</h3>
                    {card_content}
                </div>
            """)

        html_parts.append("</div></div>")

        return Div(text="".join(html_parts), sizing_mode="stretch_width")

    def _create_plots(self, form_data: dict) -> tuple:
        """
        Creates all Bokeh plots, widgets, and the final dashboard layout.
        Returns the script, div, and title for embedding.
        """
        print("Creating Bokeh plots...")

        plot_configs = form_data.get("plots", [])
        overlay_widgets = []
        widgets = self._create_widgets(form_data)

        plots = []
        # CRITICAL FIX A: Extract the columns used by the widgets
        widget_columns = self._extract_widget_columns(form_data)

        # --- 1. Iterate over Plots (Figure creation) ---
        for i, plot_config in enumerate(plot_configs):
            x_metric = plot_config.get("x_metric")
            plot_title = plot_config.get("plot_title", f"Dashboard Plot {i + 1}")
            # NEW: Extract canvas-level custom hover metrics
            canvas_hover_metrics = plot_config.get("custom_hover_metrics", [])

            if not plot_config.get("traces"):
                continue

            first_trace = plot_config["traces"][0]
            y_metric = first_trace.get("y_metric")
            plot_type = first_trace.get("plot_type")

            # --- Calculate Ranges and Labels ---
            range_calculator = self.PlotRangeCalculator(
                df=self.df, x_metric=x_metric, y_metric=y_metric, plot_type=plot_type, column_groups=self.column_groups
            )
            x_range, y_range, x_axis_label, y_axis_label = range_calculator.get_ranges_and_labels()

            # --- 2. Create Figure ---
            if plot_type in ["hbar", "hbar_stack", "hbar_dodge"]:
                # height, width = 800, 600
                height = 800
            elif plot_type in ["pie", "donut"]:
                # height, width = 600, 800
                height = 600
            else:
                # height, width = 400, 800
                height = 400

            tools = "box_select,pan,wheel_zoom,box_zoom,reset,save,hover"
            plot_fig = figure(
                title=plot_title,
                x_axis_label=x_axis_label,
                y_axis_label=y_axis_label,
                x_range=x_range,
                y_range=y_range,
                sizing_mode="stretch_width",
                height=height,
                # width=width,
                toolbar_location="above",
                tools=tools,
            )

            # --- 3. Add Traces to Figure ---
            # Temporary list to collect all renderers from all traces on this figure
            trace_renderers = []
            for trace_config in plot_config["traces"]:
                # CRITICAL FIX: Determine the plotter class for *EACH* trace
                trace_plot_type = trace_config.get("plot_type")
                if not trace_plot_type:
                    continue  # Skip if plot type is missing

                plotter_class = self._get_plotter_class(trace_plot_type)

                plotter = plotter_class(
                    plot_fig,
                    self.df,
                    trace_config,
                    x_metric,
                    plot_title,
                    self.column_groups,
                    canvas_hover_metrics,
                    widget_columns,
                )
                # CRITICAL: The get_plot method must return the Bokeh renderer object
                renderer = plotter.get_plot(self.source)
                if renderer:
                    trace_renderers.append(renderer)

            # CRITICAL FIX: Flatten the list of lists into a single list of renderers.
            # This handles the output from vbar_stack/hbar_stack (which return a list).
            flat_renderers = []
            for r_list in trace_renderers:
                if isinstance(r_list, list):
                    flat_renderers.extend(r_list)
                else:
                    flat_renderers.append(r_list)

            # --- 4. Centralized HoverTool Creation ---
            if flat_renderers:
                # Remove any existing HoverTools
                existing_hover_tools = plot_fig.select(dict(type=HoverTool))
                for tool in existing_hover_tools:
                    plot_fig.tools.remove(tool)

                # 1. Temporarily create a plotter instance to use the _get_hover_tool logic
                first_trace_config = plot_config["traces"][0]
                # Use the BasePlotter class that has the necessary arguments
                temp_plotter = BasePlotter(
                    plot_fig,
                    self.df,
                    first_trace_config,
                    x_metric,
                    plot_title,
                    self.column_groups,
                    canvas_hover_metrics,
                    widget_columns,
                )

                # 2. Get the default tooltips list
                tooltips = temp_plotter._get_hover_tool().tooltips

                # 3. Create the HoverTool, explicitly linking it to ALL renderers
                hover_tool = HoverTool(tooltips=tooltips, renderers=flat_renderers)  # Pass the now-FLAT list

                # 4. Add the single, centralized HoverTool to the figure
                plot_fig.add_tools(hover_tool)

            plots.append(plot_fig)

        return plots, widgets

    def _generate_layout_components(self, plots, widgets, data_table, form_data):
        """Generates the final Bokeh layout using the provided layout template."""
        # 5. Generate final layout and components
        if not plots:
            return "", "<div>No plots configured</div>", "Empty Dashboard"

        # A. Plot Layout (Based on User Selection)
        layout_type = form_data.get("layout_template", "column")
        if layout_type == "column":
            plots_layout = column(plots, sizing_mode="stretch_width", spacing=20)
        elif layout_type == "row":
            plots_layout = row(plots, sizing_mode="scale_width", spacing=20)
        elif layout_type == "grid":
            plots_layout = gridplot(plots, ncols=2, sizing_mode="scale_width")
        elif layout_type == "nested":
            if len(plots) > 1:
                top = plots[0]
                bottom = row(plots[1:], sizing_mode="scale_width")
                plots_layout = column(top, bottom, sizing_mode="stretch_width", spacing=20)
            else:
                plots_layout = column(plots)
        else:
            plots_layout = column(plots)

        # B. Define the main content block (Plots + optional Widgets sidebar)
        if widgets:
            # Create the widget sidebar column
            widget_layout = column(
                Div(text="<h3>Dashboard Controls</h3>", width=250),
                *widgets,
                width=250,  # Fixed width for sidebar
                sizing_mode="fixed",
            )
            # Combine Side-by-Side: Widgets | Plots
            main_content = row(widget_layout, plots_layout, sizing_mode="stretch_width")
        else:
            # No widgets, the plot layout is the main content
            main_content = plots_layout

        # C. Summary Panel (NEW LOCATION: At the very top of the final layout)
        summary_cols = form_data.get("summary_selections", [])
        summary_panel = self._generate_summary_panel(summary_cols)

        # D. Final Layout: Summary Panel (Top) + Main Content (Bottom)
        final_layout_elements = []

        # 1. Summary Panel (Top)
        if summary_panel:
            final_layout_elements.append(summary_panel)

        # 2. Main Content (Widgets + Plots)
        final_layout_elements.append(main_content)

        # 3. Data Table (Bottom)
        if data_table:
            final_layout_elements.append(data_table)

        # Use column() to stack elements vertically
        final_layout = column(*final_layout_elements, sizing_mode="stretch_width", spacing=20)

        # --- 6. Generate Embed Code ---
        dark_theme = built_in_themes["dark_minimal"]
        script, div = components(final_layout, theme=dark_theme)
        # script, div = components(final_layout, CDN.render())

        return script, div, "Bokeh Dashboard"

    def render_dashboard(self, form_data: dict) -> tuple:
        """
        Main method to render the dashboard based on form data.
        """
        plots, widgets = self._create_plots(form_data)
        print("plots: {}".format(plots))
        print("widgets: {}".format(widgets))
        widgets = [value for value in widgets if value is not None]
        if widgets:
            print("widgets has values: {}".format(widgets))
        else:
            print("widgets has no values")

        # 1. Generate JS Code
        js_code = generate_filter_js_code(self.widgets_map)

        # 2. Create Data Table (moved up to get its source)
        enhanced_data_table = self._create_data_table()
        # The actual DataTable is the second child of the returned column layout
        # and we need its source to pass to JS for explicit update/refresh.
        data_table_source = enhanced_data_table.children[1].source  # NEW: Get the source

        # 3. Prepare JS Arguments
        # MODIFIED: Pass the data_table_source
        js_args = self._generate_widget_js_args(plots, widgets, data_table_source)

        # 4. Create CustomJS callback
        callback = CustomJS(args=js_args, code=js_code)

        # 5. Attach callback to all widgets
        for widget in widgets:
            # Different widgets use different properties for change events
            if isinstance(widget, Column):
                widget.children[1].js_on_change("active", callback)
            elif isinstance(widget, Toggle):
                widget.js_on_change("active", callback)
            else:
                widget.js_on_change("value", callback)

        # 6. Generate final layout and components
        return self._generate_layout_components(plots, widgets, enhanced_data_table, form_data)
