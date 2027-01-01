
import os
import numpy as np
import onnxruntime as ort
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl
import uvicorn
import glob
import torch
import os
from facial_image_classifier_model import FacialImageClassifierResNet18
import numpy as np
from pathlib import Path
from preprocessor import preprocess_from_url

PROJECT_ROOT = Path(__file__).parents[1]

app = FastAPI(title="facial-image-authenticity-detection", version="1.0.0")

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

classes = [
    "Fake",
    "Real"
]


class PredictRequest(BaseModel):
    url: HttpUrl


class PredictResponse(BaseModel):
    is_successful: bool
    predictions: dict[str, float]
    predicted_class: str | None
    error_summary: str | None


def predict(url: str) -> dict:
    response = {
        "is_successful": False,
        "predictions": {},
        "predicted_class": None,
        "error_summary": None,
    }

    try:

        X = preprocess_from_url(url)
       
        with torch.no_grad():
            logits = model(X)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()

        classes = ["Fake", "Real"]

        predicted_class = classes[np.argmax(probabilities)]
        predictions_dict = dict(zip(classes, probabilities.tolist()))

        response.update(
            is_successful=True,
            predictions=predictions_dict,
            predicted_class=predicted_class,
        )
    except Exception as e:
        response["error_summary"] = f"{type(e).__name__}: {e}"

    return response


@app.get("/")
def root():
    return {"message": "Facial Image Authenticity Classification Service"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: PredictRequest):

    result = predict(str(request.url))

    return PredictResponse(**result)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
