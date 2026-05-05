// src/static/js/data_source_toggle.js

/**
 * Handles the dynamic visibility of form fields (File Upload vs. Database Connect)
 * based on the 'data_source' dropdown selection.
 */
document.addEventListener('DOMContentLoaded', function() {
    const sourceSelect = document.getElementById('data_source');
    const fileFields = document.getElementById('file-fields');
    const dbFields = document.getElementById('db-fields');

    // Function to show/hide fields
    function toggleFields() {
        // Ensure elements exist before trying to access properties
        if (!sourceSelect || !fileFields || !dbFields) {
            return;
        }

        const selectedSource = sourceSelect.value;

        // Hide all fields first
        fileFields.style.display = 'none';
        dbFields.style.display = 'none';

        // Show fields based on selection
        if (selectedSource === 'file') {
            fileFields.style.display = 'block';
        } else if (selectedSource === 'db') {
            dbFields.style.display = 'block';
        }
    }

    // Attach event listeners only if the selector exists (meaning we are on the ingest page)
    if (sourceSelect) {
        sourceSelect.addEventListener('change', toggleFields);

        // Run on load to ensure the correct fields are visible if the page is re-rendered due to a validation error
        toggleFields();
    }
});
