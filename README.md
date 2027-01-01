# FIAD (Facial Image Authenticity Detection)

## Problem

AI-generated face images can look realistic, making it harder for people and services that process portraits to distinguish them from photographs of real people. A practical first step is to screen an image for a visible face and estimate whether it is real or AI-generated.

## Model development

The model was developed and trained in Google Colab using transfer learning with a pretrained ResNet-18. The notebook freezes the backbone and trains a classification head with a 256-unit inner layer and 0.3 dropout. Training uses class-weighted cross-entropy, Adam with a learning rate of 0.001, and image augmentation (random crop, horizontal flip, and small rotations). It trains for up to seven epochs and saves the checkpoint with the best validation PR-AUC to Google Drive.

The EDA, preprocessing, augmentation, and training workflow is in the combined [`fiad_01_eda_preprocessing_and_model_training.ipynb`](notebooks/fiad_01_eda_preprocessing_and_model_training.ipynb) notebook. FIAD uses the trained model artifacts (`.pth` and ONNX) for inference.

### Training data and Colab workflow

The raw dataset is not committed to this repository. To run the notebook:

1. Open the notebook in Google Colab and connect a runtime. A GPU runtime is recommended for training; CPU execution is possible but slower.
2. Run the Google Drive mount cell and authorize access to your Drive.
3. Run the dataset setup cell. It downloads four ZIP files from the Hugging Face dataset [`Eren8705/real-vs-ai-cropped-faces`](https://huggingface.co/datasets/Eren8705/real-vs-ai-cropped-faces) and extracts them into this Google Drive folder:

   ```text
   MyDrive/My_ML_Project/Facial_Image_Authencity_Detection/data/raw/
   ```

4. Run the cell that copies the raw dataset from Drive to Colab's local `/content/local_raw` directory. The remaining notebook cells use that local copy for EDA, image checks, preprocessing, and training.

The dataset ZIPs are `fake_faces.zip`, `real_faces_celeba.zip`, `real_faces_ffhq_part1.zip`, and `real_faces_ffhq_part2.zip`. Allow enough free space in Google Drive and the Colab runtime for the extracted dataset. If the automatic Hugging Face download is unavailable, download those archives from the dataset repository, put them in the Drive folder above, extract them under `data/raw/`, then run the Drive-to-Colab copy cell.

The notebook inspects image dimensions, modes, pixel ranges, class counts, and corrupt files. It uses a stratified split of 70% training, 15% validation, and 15% test data.

The trained `.pth` checkpoint and ONNX inference model are included. The combined notebook is the current training source; a separate standalone training script is not present. `01_data_exploration.ipynb` is an earlier partial notebook. The older `02_data_preprocessing.ipynb`, `03_model_training.ipynb`, and `04_model_evaluation.ipynb` files are empty in this checkout.

## API development

After training, the model is served through a FastAPI application. The API accepts an image URL, validates the image, checks whether a face is detectable, and returns the model's real-versus-AI-generated prediction with class probabilities. ONNX Runtime runs inference in the API container.

## How the service works

1. `POST /predict` accepts a JSON object containing an image URL.
2. The service validates the downloaded image format, dimensions, and file size.
3. OpenCV's Haar cascade checks that a face is detectable.
4. Pillow and NumPy resize and normalize the image; ONNX Runtime runs the classifier.
5. The response includes whether the image is valid, whether a face was detected, the predicted class, and probabilities.

The current API checks for a face but sends the original image URL to the classifier; the detected face crop is not currently passed to the model.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/app.py` | FastAPI service and ONNX inference |
| `src/preprocessor.py` | Pillow and NumPy image preprocessing |
| `src/face_detector.py` | OpenCV Haar cascade face detection |
| `src/image_validator.py` | Image URL and image file validation |
| `src/facial_image_authenticity_model.onnx` and `.onnx.data` | ONNX model and its external weights |
| `src/best_facial_image_detection_model.pth` | PyTorch checkpoint for local PyTorch inference |
| `src/Dockerfile` | Container build instructions |
| `notebooks/fiad_01_eda_preprocessing_and_model_training.ipynb` | Combined Colab workflow for EDA, preprocessing, augmentation, and model training |
| `images/` | Example images and deployment screenshots |

## Environment setup

Install [uv](https://docs.astral.sh/uv/) and sync the project environment from the repository root:

```powershell
uv sync --extra training
```

The `training` extra installs PyTorch and torchvision for training or `.pth` inference. The ONNX service does not need that extra in its container.

Run the API locally from the repository root:

```powershell
uv run --extra training -- uvicorn src.app:app --reload --host localhost --port 8080
```

Open the interactive API docs at `http://localhost:8080/docs`. The service also exposes `GET /` and `GET /health`.

## Prediction request

Send an image URL to `POST /predict`:

```json
{
  "url": "https://example.com/face.jpg"
}
```

Images must be JPEG, PNG, or WEBP, at least 100 pixels wide and high, and no larger than 10 MB.

Example response:

```json
{
  "is_successful": true,
  "is_image_valid": true,
  "is_face_detected": true,
  "predictions": {
    "Fake": 0.12,
    "Real": 0.88
  },
  "predicted_class": "Real",
  "error_summary": null
}
```

## Run with Docker

Build from the repository root:

```powershell
docker build -f src/Dockerfile -t facial-image-authenticity-model .
```

Run the container on host port `8080`, mapped to the app's container port `8080`:

```powershell
docker run --rm --name my-authenticity-model -p 8080:8080 facial-image-authenticity-model
```

Then open `http://localhost:8080/docs` or send requests to `http://localhost:8080/predict`.

## AWS ECR and ECS deployment

The container listens on port `8080`. To publish it to Amazon ECR, set the values below for your AWS account, region, and repository, then authenticate, tag, and push the image:

```powershell
$AWS_REGION = "eu-west-1"
$AWS_ACCOUNT_ID = "<your-account-id>"
$ECR_REPOSITORY = "<your-ecr-repository>"
$IMAGE_TAG = "latest"
$ECR_REGISTRY = "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
$IMAGE_URI = "{0}/{1}:{2}" -f $ECR_REGISTRY, $ECR_REPOSITORY, $IMAGE_TAG

aws ecr get-login-password --region $AWS_REGION |
  docker login --username AWS --password-stdin $ECR_REGISTRY

docker tag facial-image-authenticity-model $IMAGE_URI
docker push $IMAGE_URI
```

In Amazon ECS, create or update a task definition to use the pushed image URI and set the container port to `8080`. Deploy that task definition to an ECS service and allow inbound traffic to the service through its load balancer or assigned public endpoint.

## Cloud deployment evidence

Screenshots in `images/` record successful `/docs` access and prediction requests against cloud-hosted instances:

- [Deployment evidence 1](images/deployment_evidence_1.jpg)
- [Deployment evidence 2](images/deployment_evidence_2.jpg)
- [Deployment evidence 3](images/deployment_evidence_3.jpg)

The screenshots show historical public IP endpoints. They may no longer be active.

