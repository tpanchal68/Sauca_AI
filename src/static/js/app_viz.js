// app_viz.js
$(document).ready(function() {
    // --- INITIALIZATION FIX: CRITICAL ---
    // Sets the data-form-index for all existing plots and nested traces on load.
    $('#plots-container').children().each(function(index) {
        const $plot = $(this);
        $plot.data('form-index', index);
        // Also set the index on nested traces
        $plot.find('.trace-list-container').children().each(function(traceIndex) {
            $(this).data('form-index', traceIndex);
        });
    });
    // --- END INITIALIZATION FIX ---

    // --- DATA & CONSTANTS ---

    // Define default hover metrics from the first 3 non-empty values in allHoverChoices.
    // allHoverChoices is an array of [value, label].
    const DEFAULT_HOVER_METRICS = allHoverChoices
        .filter(choice => choice[0] !== '') // Exclude placeholder/empty value
        .slice(0, 3) // Take the first 3
        .map(choice => choice[0]); // Get only the value (column name)

    // Define default overlay column choices from the first non-empty value in overlayChoices.
    // overlayChoices is an array of [value, label].
    const DEFAULT_OVERLAY_SELECTION = overlayChoices[0][0];// This is 'none'

    // NEW: Define default values for Plot Title, X-Metric, and Y-Metric
    const DEFAULT_PLOT_TITLE = "Dashboard Plot 1: Trends";

    // Helper to get the first non-empty column value, prioritizing a preferred group
    function getFirstValidChoice(choices, preferredGroupLabel = null) {
        // 1. Check for preferred group first (used for X-axis default)
        if (preferredGroupLabel) {
            const preferredGroup = choices.find(group => group[0] === preferredGroupLabel);
            if (preferredGroup && Array.isArray(preferredGroup[1]) && preferredGroup[1].length > 0) {
                // Return the value of the first choice in the preferred group
                return preferredGroup[1][0][0];
            }
        }

        // 2. Fallback: Return the first choice in the first available non-empty group
        for (let i = 0; i < choices.length; i++) {
            const group = choices[i];
            const groupChoices = group[1];

            if (Array.isArray(groupChoices) && groupChoices.length > 0) {
                // This is the first valid group, return the value of the first choice in that group
                return groupChoices[0][0];
            }
        }

        // Fallback for flat choices/no valid choices
        return '';
    }

    // Recalculate defaults using the new grouped structure and the new preference
    const DEFAULT_X_METRIC = getFirstValidChoice(xMetricChoices, 'Categorical'); // NEW: Prioritize Categorical
    const DEFAULT_Y_METRIC = getFirstValidChoice(yMetricChoices); // No change in logic

    // --- Global Helper Functions ---

    /**
     * Re-indexes all inputs, labels, and IDs within a field list container after an element is removed.
     * @param {object} $container - jQuery object for the direct parent container (e.g., $('#plots-container')).
     * @param {string} indexPrefix - The base list name prefix (e.g., 'plots', 'widgets', or 'plots-0-traces').
     */
    function reindexFields($container, indexPrefix) {
        $container.children().each(function(index) {
            const $item = $(this);
            const oldIndex = $item.data('form-index');

            if (oldIndex === undefined) return;

            // 1. Determine if re-indexing is needed and update data attribute
            if (oldIndex !== index) {
                // Determine the old/new full index prefix for regex replacement
                const oldPrefix = `${indexPrefix}-${oldIndex}`;
                const newPrefix = `${indexPrefix}-${index}`;
                // Escape special regex characters in the prefix for safety, though only '-' is likely here
                const escapedOldPrefix = oldPrefix.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
                const searchPattern = new RegExp(escapedOldPrefix, 'g');

                $item.data('form-index', index);

                // 2. Re-index all inputs/labels/etc. within the item
                $item.find(':input, label, [id]').each(function() {
                    const $element = $(this);
                    const oldName = $element.attr('name') || '';
                    const oldId = $element.attr('id') || '';

                    // Update name
                    if (oldName.includes(oldPrefix)) {
                        $element.attr('name', oldName.replace(searchPattern, newPrefix));
                    }
                    // Update id
                    if (oldId.includes(oldPrefix)) {
                        $element.attr('id', oldId.replace(searchPattern, newPrefix));
                    }
                    // Update label 'for'
                    if ($element.is('label')) {
                        const oldFor = $element.attr('for');
                        if (oldFor && oldFor.includes(oldPrefix)) {
                            $element.attr('for', oldFor.replace(searchPattern, newPrefix));
                        }
                    }
                });
            }

            // 3. Recursively re-index nested traces (always run this, even if the parent index didn't change)
            if ($item.find('.trace-list-container').length) {
                const traceContainer = $item.find('.trace-list-container');
                const currentPlotIndex = $item.data('form-index'); // Use the potentially new index
                const newTracePrefix = `plots-${currentPlotIndex}-traces`;
                reindexFields(traceContainer, newTracePrefix);
            }
        });
    }

    /**
     * Populates a select field in a newly added element with data from Flask context.
     */
    function populateSelects($newElement, choices, fieldName) {
        $newElement.find(`select[name$="${fieldName}"]`).each(function() {
            const $select = $(this);
            $select.empty();

            // Handle grouped choices structure
            choices.forEach(function(group) {
                const groupLabel = group[0];
                const groupChoices = group[1];

                if (Array.isArray(groupChoices)) {
                    // This is an optgroup
                    const $optgroup = $('<optgroup>').attr('label', groupLabel);
                    groupChoices.forEach(function(choice) {
                        $optgroup.append(new Option(choice[1], choice[0]));
                    });
                    $select.append($optgroup);
                } else {
                    // This is a flat choice (e.g., ['', 'Select Column'])
                    // In a flat choice, group[0] is the value and group[1] is the label
                    // We check if the groupChoices is the label string for the flat choice.
                    const optionValue = group[0];
                    const optionLabel = group[1];
                    $select.append(new Option(optionLabel, optionValue));
                }
            });

            // Set the value. This function is mostly used for x_metric/y_metric/widget_column
            if (fieldName === 'x_metric' || fieldName === 'y_metric') {
                // Set default using the pre-calculated global defaults
                if (fieldName === 'x_metric') {
                    $select.val(DEFAULT_X_METRIC);
                } else {
                    $select.val(DEFAULT_Y_METRIC);
                }
            } else if (fieldName === 'widget_column') {
                 // For widget_column, keep old logic of selecting first non-placeholder value
                 const firstValidValue = getFirstValidChoice(choices);
                 if (firstValidValue) {
                     $select.val(firstValidValue);
                 }
            } else if (fieldName === 'plot_type') {
                // Set default for plot_type
                $select.val('vbar');
            } else if (fieldName === 'custom_hover_metrics') {
                // Set default for custom_hover_metrics (used in add-plot handler)
                $select.val(DEFAULT_HOVER_METRICS);
            }
        });
    }

    /**
     * Updates the column type help text below the widget_column select.
     */
    function updateColumnTypeHelp($select) {
        const column = $select.val();
        const $helpText = $('#column-type-' + $select.attr('id'));
        if (column && columnTypeMap[column]) {
            $helpText.text(`Type: ${columnTypeMap[column]}`);
        } else {
            $helpText.text('');
        }
    }

    // Initial setup for existing widget column help text
    $('#widgets-container select[name$="widget_column"]').each(function() {
        updateColumnTypeHelp($(this));
    });

    // --- NEW: Apply Defaults to the first (existing) plot/trace on load ---
    function applyInitialPlotDefaults() {
        const $firstPlot = $('#plots-container').children().first();

        if ($firstPlot.length) {
            // Set Plot Title
            const $titleInput = $firstPlot.find('input[name$="plot_title"]').first();
            if (!$titleInput.val()) { // Only set if empty
                $titleInput.val(DEFAULT_PLOT_TITLE);
            }

            // Set X-Metric default
            $firstPlot.find('select[name$="x_metric"]').val(DEFAULT_X_METRIC);

            // MODIFIED: Custom Hover Metrics fix for initial load
            $firstPlot.find('select[name$="custom_hover_metrics"]').each(function() {
                const $select = $(this);

                // If Jinja/WTForms failed to render the options (e.g., empty choices array),
                // we must populate them here, otherwise the selection will fail.
                if ($select.children().length === 0) {
                    allHoverChoices.forEach(function(group) {
                        const groupLabel = group[0];
                        const groupChoices = group[1];
                        if (Array.isArray(groupChoices)) {
                            const $optgroup = $('<optgroup>').attr('label', groupLabel);
                            groupChoices.forEach(function(choice) {
                                $optgroup.append(new Option(choice[1], choice[0]));
                            });
                            $select.append($optgroup);
                        }
                    });
                }

                // CRITICAL FIX: Only apply default selection if nothing is currently selected.
                // This respects the data loaded from the server during a POST request.
                // The issue was that the original JS was clearing the selections even if they were present.
                const currentSelections = $select.val();
                if (currentSelections === null || currentSelections.length === 0) {
                    $select.val(DEFAULT_HOVER_METRICS);
                }
            });

            // Set Trace defaults for the first trace
            const $firstTrace = $firstPlot.find('.trace-fields').first();
            if ($firstTrace.length) {
                // Set Y-Metric
                $firstTrace.find('select[name$="y_metric"]').val(DEFAULT_Y_METRIC);
                // Set default plot_type
                $firstTrace.find('select[name$="plot_type"]').val('vbar');
                // Set default overlay selections
                $firstTrace.find('select[name$="overlay_selections"]').val(DEFAULT_OVERLAY_SELECTION);
            }
        }
    }

    // Execute the initial default application
    applyInitialPlotDefaults();

    // ----------------------------------------------------------------------
    // --- CRITICAL TOOLTIP INITIALIZATION FUNCTION (MISSING FROM LAST FILE)
    // ----------------------------------------------------------------------
    function initializeTooltips() {
        // First, dispose any existing tooltips to prevent conflicts
        $('[data-bs-toggle="tooltip"]').tooltip('dispose');

        // Select all elements that have the data-bs-toggle="tooltip" attribute
        // and initialize the Bootstrap Tooltip component on them.
        var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
        tooltipTriggerList.map(function (tooltipTriggerEl) {
            // Check for the global 'bootstrap' object before calling the constructor
            if (typeof bootstrap !== 'undefined' && bootstrap.Tooltip) {
                 return new bootstrap.Tooltip(tooltipTriggerEl);
            }
        });
    }

    // Call the initialization function when the document is ready
    initializeTooltips();
    // ----------------------------------------------------------------------

    // --- 1. PLOTS (FieldList of FormField) ---

    // Event Delegation: Add Plot Canvas
    $(document).on('click', '.add-plot', function() {
        const container = $('#plots-container');
        const count = container.children().length;

        // Append the template
        const $newPlot = $(PLOT_TEMPLATE);
        container.append($newPlot);

        // FIX 1: Correct the dynamic ID, index, and visible label for the new plot
        $newPlot.data('form-index', count);
        $newPlot.find('h5:first').text(`Plot Configuration (ID: ${count + 1})`);
        $newPlot.find('.add-trace').data('plot-index', count); // Update the trace button's index

        // Set Plot Title default
        $newPlot.find('input[name$="plot_title"]').val(`Dashboard Plot ${count + 1}: Trends`);

        // Set X-Metric default (Ensure selects are populated before setting value)
        populateSelects($newPlot, xMetricChoices, 'x_metric');
        $newPlot.find('select[name$="x_metric"]').val(DEFAULT_X_METRIC);

        // Populate options and set default for custom hover metrics
        populateSelects($newPlot, allHoverChoices, 'custom_hover_metrics');
        // populateSelects handles setting DEFAULT_HOVER_METRICS for new elements

        // Traces within the new plot also need defaults
        $newPlot.find('.trace-fields').each(function(traceIndex) {
            const $trace = $(this);
            // NEW: Populate Plot Type choices
            populateSelects($trace, plotTypeChoices, 'plot_type');

            populateSelects($trace, yMetricChoices, 'y_metric'); // Populates Y-Metric

            // Set Y-Metric default
            $trace.find('select[name$="y_metric"]').val(DEFAULT_Y_METRIC);

            // Populate Overlay selections
            $trace.find('select[name$="overlay_selections"]').each(function() {
                const $select = $(this);
                $select.empty();
                overlayChoices.forEach(function(group) {
                    const groupLabel = group[0];
                    const groupChoices = group[1];
                    if (Array.isArray(groupChoices)) {
                        const $optgroup = $('<optgroup>').attr('label', groupLabel);
                        groupChoices.forEach(function(choice) {
                             $optgroup.append(new Option(choice[1], choice[0]));
                        });
                        $select.append($optgroup);
                    } else {
                        $select.append(new Option(group[1], group[0]));
                    }
                });

                // Apply default selection
                $select.val(DEFAULT_OVERLAY_SELECTION);
            });

            // CRITICAL FIX: Explicitly set defaults for required static SelectFields
            $trace.find('select[name$="plot_type"]').val('vbar');
            $trace.find('select[name$="trace_color"]').val('blue');
            $trace.find('select[name$="legend_location"]').val('top_right');
        });

        // Re-index all fields within the container to fix placeholders (plots--1-traces-0-...)
        reindexFields(container, 'plots');

        // CRITICAL FIX: Set the custom hover metrics value AFTER re-indexing to ensure selection persists
        $newPlot.find('select[name$="custom_hover_metrics"]').val(DEFAULT_HOVER_METRICS);

        // NEW: Initialize tooltips for the newly added plot fields
        initializeTooltips();
    });

    // Event Delegation: Remove Plot Canvas
    $(document).on('click', '.remove-plot', function() {
        if ($('#plots-container').children().length > 1) {
            const $plotCanvas = $(this).closest('.plot-canvas-fields');
            $plotCanvas.remove();
            reindexFields($('#plots-container'), 'plots');
        } else {
            alert("You must have at least one Plot Canvas.");
        }
    });


    // --- 2. TRACES (Nested FieldList) ---

    // Event Delegation: Add Trace
    $(document).on('click', '.add-trace', function() {
        const $plotCanvas = $(this).closest('.plot-canvas-fields');
        const plotIndex = $plotCanvas.data('form-index');

        if (plotIndex === undefined || plotIndex === '') {
             console.error("Plot index not found. Cannot add trace. Fix the data-form-index attribute.");
             alert("Error: Plot Canvas index is missing. Please reload or check HTML generation.");
             return;
        }

        const traceContainer = $plotCanvas.find('.trace-list-container');
        const traceCount = traceContainer.children().length;

        // Append the template. Since TRACE_TEMPLATE was generated with a high index (99),
        // we append it first, then let reindexFields handle all index replacements.
        const $newTrace = $(TRACE_TEMPLATE);
        $newTrace.data('form-index', traceCount);
        traceContainer.append($newTrace);

        // NEW: Populate Plot Type choices
        populateSelects($newTrace, plotTypeChoices, 'plot_type');

        // Populate dynamic selects on the new trace
        populateSelects($newTrace, yMetricChoices, 'y_metric'); // Populates Y-Metric

        // Set Y-Metric default
        $newTrace.find('select[name$="y_metric"]').val(DEFAULT_Y_METRIC);

        // FIX: Populate custom_hover_metrics with ALL available columns
        // This is only needed if the trace template accidentally included it, but we populate for safety.
        $newTrace.find('select[name$="custom_hover_metrics"]').each(function() {
            const $select = $(this);
            $select.empty();
            allHoverChoices.forEach(function(group) {
                const groupLabel = group[0];
                const groupChoices = group[1];
                if (Array.isArray(groupChoices)) {
                    const $optgroup = $('<optgroup>').attr('label', groupLabel);
                    groupChoices.forEach(function(choice) {
                         $optgroup.append(new Option(choice[1], choice[0]));
                    });
                    $select.append($optgroup);
                }
            });

            // Apply default selection
            $select.val(DEFAULT_HOVER_METRICS);
        });

        // The overlay_selections field is excluded from the TRACE_TEMPLATE for index > 0.
        // We ensure we don't try to set a default for a field that isn't rendered.

        // CRITICAL FIX: Explicitly set defaults for required static SelectFields
        $newTrace.find('select[name$="plot_type"]').val('vbar');
        $newTrace.find('select[name$="trace_color"]').val('blue');
        $newTrace.find('select[name$="legend_location"]').val('top_right');

        // Re-index fields using the plot prefix (CRUCIAL to fix the placeholders like 'plots-99-traces-...')
        reindexFields(traceContainer, `plots-${plotIndex}-traces`);

        // NEW: Initialize tooltips for the newly added trace fields
        initializeTooltips();
    });

    // Event Delegation: Remove Trace
    $(document).on('click', '.remove-trace', function() {
        const $plotCanvas = $(this).closest('.plot-canvas-fields');
        const traceContainer = $plotCanvas.find('.trace-list-container');

        if (traceContainer.children().length > 1) {
            const $trace = $(this).closest('.trace-fields');
            const plotIndex = $plotCanvas.data('form-index');

            $trace.remove();

            // Re-index fields using the plot prefix
            reindexFields(traceContainer, `plots-${plotIndex}-traces`);
        } else {
             alert("Each Plot Canvas must have at least one Trace.");
        }
    });


    // --- 3. WIDGETS (FieldList of FormField) ---

    // Event Delegation: Add Widget
    $(document).on('click', '.add-widget', function() {
        const container = $('#widgets-container');
        const count = container.children().length;

        // WIDGET_TEMPLATE placeholder is 'widgets-0-'
        let newHtml = WIDGET_TEMPLATE.replace(/widgets-0-/g, `widgets-${count}-`);

        const $newWidget = $(newHtml);
        $newWidget.data('form-index', count);
        container.append($newWidget);

        populateSelects($newWidget, widgetOptions, 'widget_column');

        $newWidget.find('select[name$="widget_column"]').on('change', function() {
            updateColumnTypeHelp($(this));
        });
        updateColumnTypeHelp($newWidget.find('select[name$="widget_column"]'));

        // Ensure widget_type defaults to 'select'
        $newWidget.find('select[name$="widget_type"]').val('select');

        // NEW: Initialize tooltips for the newly added widget fields
        initializeTooltips();
    });

    // Event Delegation: Remove Widget
    $(document).on('click', '.remove-widget', function() {
        const $widget = $(this).closest('.widget-fields');
        $widget.remove();
        reindexFields($('#widgets-container'), 'widgets');
    });

    // Event Delegation: Widget Column Change (for help text on existing/re-indexed fields)
    $(document).on('change', 'select[name$="widget_column"]', function() {
        updateColumnTypeHelp($(this));
    });


    // --- 4. STEP NAVIGATION & SUBMISSION FIX ---

    // Delegation for Tab Clicks
    $('#pills-tab').on('click', '.nav-link', function(e) {
        e.preventDefault();
        const targetStep = $(this).data('step');

        $('#pills-tab .nav-link').removeClass('active');
        $(this).addClass('active');

        $('.step-content').hide();
        $(`.step-content[data-step="${targetStep}"]`).show();
    });

    // Use delegation on the form so the buttons always work, even if the DOM changes
    $('#dashboard-form').on('click', '.next-step, .prev-step', function(e) {
        e.preventDefault();

        const isNext = $(this).hasClass('next-step');
        const targetStep = isNext ? $(this).data('next') : $(this).data('prev');

        // 1. Update the Tab UI
        $('#pills-tab .nav-link').removeClass('active').attr('aria-selected', 'false');
        $(`#step-${targetStep}-tab`).addClass('active').attr('aria-selected', 'true');

        // 2. Switch the Content
        $('.step-content').hide();
        $(`.step-content[data-step="${targetStep}"]`).fadeIn(200);

        // 3. Scroll to top of the wizard
        window.scrollTo(0, 0);
    });

    // CRITICAL FIX: Handle form submission to bypass silent browser validation failure on hidden fields.
    $('#dashboard-form').on('submit', function(e) {
        // Temporarily remove the 'required' attribute from all fields inside hidden step divs.
        $('.step-content:not(:visible)').find(':input[required]').each(function() {
            // Save the required state in a data attribute
            $(this).data('was-required', true);
            $(this).removeAttr('required');
        });

        // Let the form submit now. The server (Flask-WTF) will handle the final validation.

        // AFTER submission, restore the 'required' attribute (important if the submission fails and the user must correct errors).
        setTimeout(() => {
            $('.step-content:not(:visible)').find(':input').each(function() {
                if ($(this).data('was-required')) {
                    $(this).attr('required', 'required');
                    $(this).removeData('was-required');
                }
            });
        }, 100);
    });

    // Initial load: ensure the step corresponding to the active tab is visible
    const activeStep = $('#pills-tab .nav-link.active').data('step');
    if (activeStep) {
        $('.step-content').hide();
        $(`.step-content[data-step="${activeStep}"]`).show();
    }
});
