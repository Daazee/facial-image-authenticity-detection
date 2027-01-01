FROM python:3.13.5-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /uvx /bin/

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --locked --no-install-project --no-dev

COPY src/app.py \
     src/prediction_dto.py \
     src/image_validator.py \
     src/face_detector.py \
     src/preprocessor.py \
     src/facial_image_authenticity_model.onnx \
     src/facial_image_authenticity_model.onnx.data \
     ./

EXPOSE 8080

ENTRYPOINT ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
