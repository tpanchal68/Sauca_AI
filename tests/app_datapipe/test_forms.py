import pytest
from io import BytesIO
from werkzeug.datastructures import MultiDict, FileStorage
from src.app_datapipe.forms import DataSourceForm, VisibilityForm, SetPrecisionForm

def test_data_source_form_selection(app):
    """Test that valid data source types are accepted."""
    form = DataSourceForm(data_source="file")
    assert form.data_source.data == "file"


from werkzeug.datastructures import MultiDict, FileStorage


def test_data_source_invalid_file(app):
    """Test that unsupported file extensions fail validation."""
    with app.test_request_context():
        # 1. Create the mock .txt file
        file = FileStorage(
            stream=BytesIO(b"dummy data"),
            filename="test.txt",  # The invalid extension
            content_type="text/plain"
        )

        # 2. Combine EVERYTHING into a single MultiDict
        # This mimics the combined 'request.form' and 'request.files' 
        combined_data = MultiDict({
            'data_source': 'file',
            'data_file': file  # FileField will look for this key
        })

        # 3. Initialize the form with NO data first
        form = DataSourceForm()

        # 4. MANUALLY trigger the process method with the combined data
        # This forces WTForms to map the 'data_file' key to the FileField 
        form.process(formdata=combined_data)

        # 5. Perform validation
        is_valid = form.validate()

        # Debugging output
        print(f"\nDEBUG: is_valid: {is_valid}")
        print(f"DEBUG: File Data: {form.data_file.data}")
        print(f"DEBUG: Errors: {form.data_file.errors}")

        # 6. Assertions
        assert is_valid is False, "Validation should fail for .txt file"
        assert "CSV or Excel files only!" in form.data_file.errors


def test_visibility_form_defaults(app):
    """Verify radio field defaults to 'private'."""
    form = VisibilityForm()
    assert form.visibility.data == "private"


def test_precision_form_defaults(app):
    """Verify that SetPrecisionForm defaults to 2 decimal places."""
    form = SetPrecisionForm()
    assert form.decimals.data == 2
    