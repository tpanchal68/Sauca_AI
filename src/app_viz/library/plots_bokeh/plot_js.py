def generate_filter_js_code(widget_map):
    """
    Generates robust CustomJS for filtering raw data, handling overlay coloring,
    AND re-aggregating for bar/pie charts.
    """

    # We use a JavaScript multiline string with template literals for clarity
    code = """
    // 1. Setup & Access Data
    const full_data = original_data; // The static full dataset
    const indices = []; // To store indices of rows that pass filters

    // 2. Determine which rows pass the Widget Filters
    const nrows = full_data[Object.keys(full_data)[0]].length;

    for (let i = 0; i < nrows; i++) {
        let passes = true;

        // --- Generated Widget Logic will be inserted here ---
        // [WIDGET_LOGIC_MARKER]

        if (passes) {
            indices.push(i);
        }
    }

    // 3. Rebuild the "Raw" Data Source (for Scatter/Line plots)
    const new_raw_data = {};
    for (const key in full_data) {
        new_raw_data[key] = [];
        for (let j = 0; j < indices.length; j++) {
            const idx = indices[j];
            new_raw_data[key].push(full_data[key][idx]);
        }
    }
    source.data = new_raw_data;

    // --- ADDITION FOR DATATABLE ---
    // Explicitly update the data table source and emit change to force a visual refresh.
    if (typeof table_source !== 'undefined') {
        table_source.data = new_raw_data;
        table_source.change.emit(); 
    }
    // -----------------------------


    // 3.5. Apply Coloring/Overlay logic based on 'overlay_select'
    // Assumes plots[0] is the main plot, renderer[0] is the main glyph

    // --- SAFEGUARD: Only define overlay_col if the widget actually exists ---
    let overlay_col = null;
    if (typeof overlay_select !== 'undefined') {
        overlay_col = overlay_select.value;
    }

    // We only execute coloring logic if overlay_col is defined AND has a value
    if (overlay_col) {
        const main_plot = plots[0];
        const renderer = main_plot.renderers[0];

        String.prototype.toTitleCase = function() {
            return this.replace(/\\w\\S*/g, function(txt){
                return txt.charAt(0).toUpperCase() + txt.substr(1).toLowerCase();
            });
        };

        // Check if col_types_map exists before accessing
        const col_type = (typeof col_types_map !== 'undefined') ? col_types_map[overlay_col] : 'categorical';
        const is_numerical = col_type === 'numerical';
        const has_data = new_raw_data[overlay_col] && new_raw_data[overlay_col].length > 0;

        // --- A. Apply Coloring Logic ---
        if (has_data) {
            if (is_numerical) {
                // --- NUMERICAL LOGIC ---
                // Safely hide Categorical Bar
                if (typeof color_bar_cat !== 'undefined' && color_bar_cat) color_bar_cat.visible = false;

                const vals = new_raw_data[overlay_col];
                const min_val = Math.min(...vals);
                const max_val = Math.max(...vals);

                // Update ColorBar - Make Visible and Update Range
                if (typeof color_bar_num !== 'undefined' && color_bar_num) {
                    color_bar_num.visible = true;
                    // Ensure palette exists or use default empty array to prevent crash
                    color_bar_num.color_mapper.palette = (typeof Turbo256 !== 'undefined') ? Turbo256 : []; 
                    color_bar_num.color_mapper.low = min_val;
                    color_bar_num.color_mapper.high = max_val;
                    color_bar_num.title = overlay_col.replace(/_/g, ' ').toTitleCase();

                    // CRITICAL: Force the ColorBar to notice the changes
                    color_bar_num.color_mapper.change.emit(); 

                    // Link Renderer to this mapper
                    renderer.glyph.fill_color = { 
                        field: overlay_col, 
                        transform: color_bar_num.color_mapper 
                    };
                } else {
                     // Fallback if no color bar found
                     const safe_palette = (typeof Turbo256 !== 'undefined') ? Turbo256 : ['#000000'];
                     renderer.glyph.fill_color = { field: overlay_col, transform: {
                        transform: 'linear_cmap', 
                        palette: safe_palette,
                        low: min_val,
                        high: max_val
                    }};
                }

                renderer.glyph.line_color = renderer.glyph.fill_color;
                renderer.legend_field = null; // No legend for continuous

            } else {
                // --- CATEGORICAL LOGIC ---
                if (typeof color_bar_num !== 'undefined' && color_bar_num) color_bar_num.visible = false;

                const categories = [...new Set(new_raw_data[overlay_col].map(String))].sort();

                // 1. Robust Palette Generation
                let base_palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']; 
                if (typeof Category20 !== 'undefined' && Category20["20"]) {
                    base_palette = Category20["20"];
                }

                let palette = [];
                const repeat = Math.ceil(categories.length / base_palette.length) || 1;
                for(let r=0; r<repeat; r++) {
                    palette = palette.concat(base_palette);
                }
                palette = palette.slice(0, categories.length); 
                if (palette.length < 3 && base_palette.length >= 3) palette = base_palette.slice(0,3);

                // 2. Update ColorBar
                if (typeof color_bar_cat !== 'undefined' && color_bar_cat) {
                    // Hide briefly to reset layout
                    color_bar_cat.visible = false;

                    // Assign properties
                    color_bar_cat.color_mapper.factors = categories;
                    color_bar_cat.color_mapper.palette = palette;
                    color_bar_cat.title = overlay_col.replace(/_/g, ' ').toTitleCase();

                    // Re-link transform
                    const new_transform = { 
                        field: overlay_col, 
                        transform: color_bar_cat.color_mapper 
                    };
                    renderer.glyph.fill_color = new_transform;
                    renderer.glyph.line_color = new_transform;

                    // --- EMIT SIGNALS ---
                    color_bar_cat.color_mapper.change.emit(); 

                    // CRITICAL FIX: Force the Ticker to re-evaluate the new factors
                    if (color_bar_cat.ticker) {
                        color_bar_cat.ticker.change.emit();
                    }

                    renderer.change.emit(); 

                    // Show again
                    color_bar_cat.visible = true;
                    color_bar_cat.change.emit();
                } else {
                     renderer.glyph.fill_color = { field: overlay_col, transform: {
                        transform: 'factor_cmap', 
                        palette: palette,
                        factors: categories
                    }};
                    renderer.glyph.line_color = renderer.glyph.fill_color;
                }

                renderer.glyph.line_color = renderer.glyph.fill_color;

                // We are using ColorBar as the legend, so hide standard legend
                renderer.legend_field = null;
                renderer.legend_label = null;
            }
        } else {
             // --- B. Reset to Default Color (If no data left after filter) ---
             renderer.legend_field = null;

             // Check if main_plot_y_metric exists safely
             const safe_label = (typeof main_plot_y_metric !== 'undefined' && main_plot_y_metric) 
                                ? main_plot_y_metric.replace(/_/g, ' ').toTitleCase() 
                                : 'Value';
             renderer.legend_label = safe_label;

             renderer.glyph.fill_color = 'rgba(70, 130, 180, 0.5)';
             renderer.glyph.line_color = 'steelblue';

             // Hide both color bars safely
             if (typeof color_bar_num !== 'undefined' && color_bar_num) color_bar_num.visible = false;
             if (typeof color_bar_cat !== 'undefined' && color_bar_cat) color_bar_cat.visible = false;
        }

        // C. Always force update the plot
        main_plot.change.emit();
        renderer.change.emit(); 
    }
    // END of overlay logic. If overlay_select was undefined, we simply skipped this whole block.


    // 4. Handle Aggregated Plots (Bar, Pie, Donut)
    if (typeof plots !== 'undefined') {

        // Helper to sum arrays
        const sum = arr => arr.reduce((a, b) => a + b, 0);

        for (const plot of plots) {
            if (!plot.tags || plot.tags.length === 0) continue;

            // Look for the specific tag object we added in Python
            const agg_tag = plot.tags.find(t => t.is_aggregated === true);

            if (agg_tag) {
                const x_col = agg_tag.x_col;
                const y_col = agg_tag.y_col;
                const plot_type = agg_tag.plot_type;
                const source_name = agg_tag.agg_source_name;

                // Find the specific datasource for this plot
                const target_source = agg_sources.find(s => s.name === source_name);

                if (!target_source) continue;

                // --- A. Perform GroupBy & Aggregate on the FILTERED raw data ---
                const groups = {};
                const xs = new_raw_data[x_col];
                const ys = new_raw_data[y_col];

                // If no data left, clear plot
                if (!xs || xs.length === 0) {
                    target_source.data = {category:[], value:[], angle:[], start_angle:[], end_angle:[], color:[]};
                    continue;
                }

                for (let k = 0; k < xs.length; k++) {
                    const group_key = xs[k];
                    let val = 1; // Default to count
                    if (ys && typeof ys[k] === 'number') {
                        val = ys[k];
                    }

                    if (!groups[group_key]) groups[group_key] = 0;
                    groups[group_key] += val;
                }

                // --- B. Convert Map back to Arrays ---
                const new_cats = Object.keys(groups).sort(); // Sort for consistent Bar order
                const new_vals = new_cats.map(c => groups[c]);

                // --- C. Handle Circular Math (Pie/Donut) ---
                let new_angles = [];
                let new_starts = [];
                let new_ends = [];
                let colors = []; 
                // Reuse existing colors if possible, or use a default palette
                const default_palette = ['#4daf4a', '#377eb8', '#ff7f0e', '#f781bf', '#a65628', '#984ea3', '#e41a1c', '#ffff33'];

                if (['pie', 'donut'].includes(plot_type)) {
                    const total = sum(new_vals);
                    let current_angle = 0;

                    for (let m = 0; m < new_vals.length; m++) {
                        const val = new_vals[m];
                        const angle = (val / total) * (2 * Math.PI);
                        new_angles.push(angle);
                        new_starts.push(current_angle);
                        new_ends.push(current_angle + angle);
                        current_angle += angle;
                        colors.push(default_palette[m % default_palette.length]);
                    }
                } else {
                     // For bars, we usually just need x (cat) and top (value)
                     // If the chart logic uses 'color' field, strictly fill it
                     for (let m = 0; m < new_vals.length; m++) {
                        colors.push(default_palette[m % default_palette.length]);
                     }
                }

                // --- D. Update the Target Source ---
                const new_agg_data = {};

                if (['pie', 'donut'].includes(plot_type)) {
                    // Circular usually creates standard internal names
                    new_agg_data['category'] = new_cats;
                    new_agg_data['value'] = new_vals;
                    new_agg_data['angle'] = new_angles;
                    new_agg_data['start_angle'] = new_starts;
                    new_agg_data['end_angle'] = new_ends;
                    new_agg_data['color'] = colors;
                    // Also map back to original names for tooltips
                    new_agg_data[x_col] = new_cats;
                    new_agg_data[y_col] = new_vals;
                } else {
                    // Bar charts expect the specific column names
                    new_agg_data[x_col] = new_cats;
                    new_agg_data[y_col] = new_vals;
                    // If you use 'count', ensure it maps correctly
                    if (!y_col) new_agg_data['count'] = new_vals;
                }

                target_source.data = new_agg_data;
                target_source.change.emit();

                // --- E. Update Ranges (Essential for Bar Charts) ---
                // If factors disappear, the axis must update
                if (plot.x_range && plot.x_range.factors) {
                    plot.x_range.factors = new_cats;
                }
                if (plot.y_range && plot.y_range.factors) {
                    plot.y_range.factors = new_cats;
                }
            }
        }
    }

    // 5. Emit changes on the main source
    source.change.emit();
    """

    # --- Generate the Widget Conditions ---
    widget_conditions = []

    for widget_col, config in widget_map.items():
        # Skip the overlay widget in the filtering logic, as it controls coloring, not filtering
        if widget_col == "overlay_select":
            continue

        widget_id = config["widget_id"]

        if config["type"] == "select":
            js = f"""
            if ({widget_id}.value !== 'All') {{
                if (full_data['{widget_col}'][i].toString() !== {widget_id}.value) passes = false;
            }}
            """
            widget_conditions.append(js)

        elif config["type"] == "slider" or config["type"] == "rangeslider":  # RangeSlider
            js = f"""
            if (full_data['{widget_col}'][i] < {widget_id}.value[0] || full_data['{widget_col}'][i] > {widget_id}.value[1]) {{
                passes = false;
            }}
            """
            widget_conditions.append(js)

        elif config["type"] == "checkbox" or config["type"] == "multiselect":
            js = f"""
            const active_inds_{widget_col} = {widget_id}.active;
            const labels_{widget_col} = {widget_id}.labels;
            // Get currently selected strings
            const selected_{widget_col} = active_inds_{widget_col}.map(idx => labels_{widget_col}[idx]);

            if (!selected_{widget_col}.includes(full_data['{widget_col}'][i].toString())) {{
                passes = false;
            }}
            """
            widget_conditions.append(js)

        elif config["type"] == "button":
            js = f"""
            if ({widget_id}.active) {{
                const labels_{widget_col} = {widget_id}.label.match(/Show: (.*)\\)/);
                if (labels_{widget_col} && labels_{widget_col}.length > 1) {{
                    const filter_val = labels_{widget_col}[1];
                    if (full_data['{widget_col}'][i].toString() !== filter_val) passes = false;
                }}
            }}
            """
            widget_conditions.append(js)

    # Insert the conditions into the main code template
    full_js = code.replace("// [WIDGET_LOGIC_MARKER]", "\n".join(widget_conditions))

    return full_js
