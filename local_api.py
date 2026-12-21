"""Exercise the API locally with one GET and one prediction POST."""

import requests

BASE_URL = "http://127.0.0.1:8000"

SAMPLE = {
    "age": 52,
    "workclass": "Self-emp-not-inc",
    "fnlgt": 209642,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 60,
    "native-country": "United-States",
}


if __name__ == "__main__":
    response = requests.get(f"{BASE_URL}/", timeout=30)
    response.raise_for_status()
    print("GET status code:", response.status_code)
    print("Welcome message:", response.json()["message"])

    response = requests.post(
        f"{BASE_URL}/predict", json=SAMPLE, timeout=30
    )
    response.raise_for_status()
    print("POST status code:", response.status_code)
    print("Prediction:", response.json()["prediction"])
