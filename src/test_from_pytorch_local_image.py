import glob
import torch
import os
from facial_image_classifier_model import FacialImageClassifierResNet18
import numpy as np
from pathlib import Path
from preprocessor import preprocess_from_path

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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(latest_file, map_location=device))
model.to(device)
model.eval()



image_name = "test_image_1.jpg"
image_path = PROJECT_ROOT / "images" / image_name
X = torch.as_tensor(
    preprocess_from_path(image_path), dtype=torch.float32, device=device
)

with torch.no_grad():
    logits = model(X)
    probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

classes = ["Fake", "Real"]

result = dict(zip(classes, probabilities.tolist()))
predicted_class = classes[np.argmax(probabilities)]

print("Prediction Probabilities:", result)
print("Predicted Class:", predicted_class)
