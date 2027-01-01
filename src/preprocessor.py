from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    width, height = image.size

    # Match torchvision.transforms.Resize(256): resize the shorter edge
    # to 256 and preserve the aspect ratio.
    if width <= height:
        resized_size = (256, int(256 * height / width))
    else:
        resized_size = (int(256 * width / height), 256)

    image = image.resize(resized_size, resample=Image.Resampling.BILINEAR)

    # Match torchvision.transforms.CenterCrop(224).
    width, height = image.size
    left = int(round((width - 224) / 2.0))
    top = int(round((height - 224) / 2.0))
    image = image.crop((left, top, left + 224, top + 224))

    # Match ToTensor() and Normalize().
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - MEAN) / STD
    pixels = pixels.transpose(2, 0, 1)  # HWC -> CHW
    pixels = np.ascontiguousarray(pixels, dtype=np.float32)

    return pixels[np.newaxis, ...]  # CHW -> NCHW


def preprocess_from_url(url: str) -> np.ndarray:
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with Image.open(BytesIO(response.content)) as image:
        return _preprocess_image(image)


def preprocess_from_path(image_path: str | Path) -> np.ndarray:
    with Image.open(image_path) as image:
        return _preprocess_image(image)