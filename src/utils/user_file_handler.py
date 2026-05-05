import os
import uuid
from werkzeug.utils import secure_filename

# Import the directory from your config file
from flask import current_app


def save_user_uploaded_file(file_storage):
    """
    Saves an uploaded file to the configured data/uploads directory.
    Returns metadata required for the persistent audit trail.
    """
    UPLOADS_DIR = current_app.config["UPLOADS_DIR"]
    if not os.path.exists(UPLOADS_DIR):
        os.makedirs(UPLOADS_DIR)

    original_name = secure_filename(file_storage.filename)
    # Generate unique name to prevent collisions and track the source
    unique_name = f"{uuid.uuid4().hex}_{original_name}"
    file_path = os.path.join(UPLOADS_DIR, unique_name)

    file_storage.save(file_path)

    return {"original_filename": original_name, "unique_filename": unique_name, "file_path": file_path}
