import glob
import torch
import os
from facial_image_authenticity_detection import FacialImageClassifierResNet18
from keras_image_helper import create_preprocessor
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]

# Find the checkpoint beside this script, independent of the shell's cwd.
script_dir = os.path.dirname(os.path.abspath(__file__))
list_of_files = glob.glob(
    os.path.join(script_dir, "best_facial_image_detection_model*.pth")
)
print(f"Found {len(list_of_files)} model checkpoints.")
if not list_of_files:
    raise FileNotFoundError(
        f"No checkpoint matching 'best_facial_image_detection_model*.pth' "
        f"found in {script_dir}"
    )
latest_file = max(list_of_files, key=os.path.getctime)
print(f"Loading model from: {latest_file}")

# Load model
model = FacialImageClassifierResNet18( size_inner=256, droprate=0.3, num_classes=2)
model.load_state_dict(torch.load(latest_file))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def preprocess_pytorch_style(X):
    # X: shape (1, 224, 224, 3), dtype=float32, values in [0, 255]
    X = X / 255.0

    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    # Convert NHWC → NCHW (batch, height, width, channels → batch, channels, height, width)
    X = X.transpose(0, 3, 1, 2)

    # Normalize
    X = (X - mean) / std

    return X.astype(np.float32)

preprocessor = create_preprocessor(preprocess_pytorch_style, target_size=(224, 224))

# Predict from URL
#url = 'http://bit.ly/mlbookcamp-pants'
# X = preprocessor.from_url(url)

image_name = "test_image_1.jpg"
image_path = PROJECT_ROOT / "images" / image_name
X = preprocessor.from_path(image_path)
X = torch.as_tensor(X, dtype=torch.float32, device=device)

with torch.no_grad():
    pred = model(X).cpu().numpy()[0]

classes = ["Fake", "Real"]

result = dict(zip(classes, pred.tolist()))
predicted_class = classes[np.argmax(pred)]

print("Prediction Probabilities:", result)
print("Predicted Class:", predicted_class)
