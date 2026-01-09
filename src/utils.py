"""
Utility functions for the OCR-TTS system
"""

import os
import uuid
from datetime import datetime


def ensure_dir(directory):
    """Ensure directory exists, create if it doesn't"""
    os.makedirs(directory, exist_ok=True)


def generate_unique_filename(prefix="file", extension=".txt"):
    """Generate a unique filename"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    return f"{prefix}_{timestamp}_{unique_id}{extension}"


def format_text_for_display(text, max_length=100):
    """Format text for display in UI"""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def validate_image_file(filename):
    """Validate if file is a supported image format"""
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    return any(filename.lower().endswith(ext) for ext in valid_extensions)


def get_file_size_mb(filepath):
    """Get file size in MB"""
    if os.path.exists(filepath):
        size_bytes = os.path.getsize(filepath)
        return round(size_bytes / (1024 * 1024), 2)
    return 0
