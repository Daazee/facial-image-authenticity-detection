from pydantic import BaseModel, HttpUrl

class PredictRequest(BaseModel):
    url: HttpUrl

class PredictResponse(BaseModel):
    is_successful: bool
    is_image_valid: bool
    is_face_detected: bool
    predictions: dict[str, float]
    predicted_class: str | None
    error_summary: str | None
