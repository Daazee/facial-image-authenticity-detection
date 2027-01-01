import requests
from image_validator import validate_image
from face_detector import detect_face


#image_source = "https://raw.githubusercontent.com/Daazee/facial-image-authenticity-detection/main/images/docker_image_build_from_parent_directory.jpg"
image_source = "http://bit.ly/mlbookcamp-pants"
#image_source = "https://raw.githubusercontent.com/Daazee/facial-image-authenticity-detection/main/images/test_image_1.jpg"

is_valid, message, image = validate_image(image_source)
if not is_valid:
    print(f"Image validation failed: {message}")
    exit(1)

face_image = detect_face(image)

if face_image is None:
    print(f"Face detection failed: No detectable face found.")
    exit(1)



request = {
    "url": image_source
}
url = 'http://localhost:8080/predict'

response = requests.post(url, json=request)
result = response.json()

response = {
        "is_successful": False,
        "predictions": {},
        "predicted_class": None,
        "error_summary": None,
    }
if not result['is_successful']:
    print(f"Error: {result['error_summary']}")
else:
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"\nAll predictions:")
    for cls, prob in result['predictions'].items():
        print(f"  {cls:12s}: {prob:.2%}")
