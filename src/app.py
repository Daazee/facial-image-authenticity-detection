import numpy as np
import onnxruntime as ort
from pathlib import Path
from fastapi import FastAPI
import uvicorn
from preprocessor import preprocess_from_url
from prediction_dto import PredictRequest, PredictResponse
from image_validator import validate_image
from face_detector import detect_face

app = FastAPI(title="facial-image-authenticity-detection", version="1.0.0")


onnx_path = Path(__file__).resolve().parent / "facial_image_authenticity_model.onnx"
print(f"Loading ONNX model from: {onnx_path}")
session = ort.InferenceSession(
    str(onnx_path), providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

classes = [
    "Fake",
    "Real"
]


def predict(url: str) -> dict:
    response = {
        "is_successful": False,
        "predictions": {},
        "predicted_class": None,
        "error_summary": None,
    }

    try:
        # X = preprocess_from_url(url).detach().cpu().numpy().astype(
        #     np.float32, copy=False
        # )

        # Validate input image
        is_valid, validation_message, image = validate_image(url)

        if not is_valid:

            return {
                "is_successful": False,
                "is_image_valid": False,
                "is_face_detected": False,
                "predictions": {},
                "predicted_class": None,
                "error_summary": validation_message
            }

        # Stage 2: Detect and extract face
        face_image = detect_face(image)

        if face_image is None:

            return {
                "is_successful": False,
                "is_image_valid": True,
                "is_face_detected": False,
                "predictions": {},
                "predicted_class": None,
                "error_summary": (
                    "No detectable face found. "
                    "Please provide a facial photograph."
                )
            }


        X = preprocess_from_url(url) # using numpy 
        result = session.run([output_name], {input_name: X})
        logits = logits = result[0][0]
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / np.sum(exp_logits)

        predicted_class = classes[np.argmax(probabilities)]
        predictions_dict = dict(zip(classes, probabilities.tolist()))

        response.update(
             is_successful=True,
             is_image_valid = True,
             is_face_detected = True,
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
