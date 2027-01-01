import torch
import numpy as np
import requests

from PIL import Image
from io import BytesIO
from torchvision import transforms

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Exactly matches your training validation transformations
val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess_from_url(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content)).convert("RGB")

    # Apply the same transformation used during validation
    X = val_transforms(image)

    # Add batch dimension: (3, 224, 224) -> (1, 3, 224, 224)
    X = X.unsqueeze(0)

    return X.to(device)


def preprocess_from_path(image_path):
    image = Image.open(image_path).convert("RGB")

    # Apply the same transformation used during validation
    X = val_transforms(image)

    # Add batch dimension: (3, 224, 224) -> (1, 3, 224, 224)
    X = X.unsqueeze(0)

    return X.to(device)