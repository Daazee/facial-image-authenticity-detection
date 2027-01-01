import requests

url = 'http://localhost:8008/predict'

request = {
    "url": "http://bit.ly/mlbookcamp-pants"
}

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
