
from pathlib import Path
from io import BytesIO
from urllib.parse import urlparse

import requests
import warnings

from PIL import (
    Image,
    UnidentifiedImageError
)


SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}

MAX_FILE_SIZE_MB = 10
MIN_IMAGE_WIDTH = 100
MIN_IMAGE_HEIGHT = 100

MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def validate_image(image_source):
    """
    Validate an image supplied as either:
      - Local file path
      - HTTP/HTTPS URL

    Returns:
        tuple: (is_valid, message, image)
    """

    try:

        # Stage 1: Load image from path or URL
        if isinstance(image_source, str) and urlparse(
            image_source
        ).scheme in ("http", "https"):

            response = requests.get(
                image_source,
                timeout=15,
                stream=True
            )

            response.raise_for_status()

            content_length = response.headers.get(
                "Content-Length"
            )

            if content_length and int(content_length) > MAX_FILE_SIZE_BYTES:
                return False, "Image exceeds the 10 MB limit.", None

            image_bytes = bytearray()

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                image_bytes.extend(chunk)

                if len(image_bytes) > MAX_FILE_SIZE_BYTES:
                    return False, "Image exceeds the 10 MB limit.", None

            image_source_data = BytesIO(image_bytes)

        else:

            image_path = Path(image_source)

            if not image_path.exists() or not image_path.is_file():
                return False, "Image file does not exist.", None

            if image_path.stat().st_size > MAX_FILE_SIZE_BYTES:
                return False, "Image exceeds the 10 MB limit.", None

            image_source_data = image_path

        # Stage 2: Validate image structure and format
        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(image_source_data) as img:

                image_format = img.format
                width, height = img.size

                if image_format not in SUPPORTED_FORMATS:
                    return False, "Unsupported image format.", None

                if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                    return False, "Image resolution is too small.", None

                img.verify()

            # Reopen after verify()
            image_source_data.seek(0)

            with Image.open(image_source_data) as img:

                validated_image = img.convert("RGB")

                return (
                    True,
                    "Image validation successful.",
                    validated_image
                )

    except (
        requests.RequestException,
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):

        return (
            False,
            "Unable to load image. Check the file or URL.",
            None
        )

    except Exception as error:

        return False, f"Image validation failed: {error}", None
