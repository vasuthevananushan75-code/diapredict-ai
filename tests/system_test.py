import unittest
import json

from urllib.request import urlopen, Request
from urllib.error import HTTPError

BASE_URL = "http://127.0.0.1:8000"

SAMPLE = {
    "Pregnancies": 2,
    "Glucose": 140,
    "BloodPressure": 75,
    "SkinThickness": 25,
    "Insulin": 125,
    "BMI": 31.5,
    "DiabetesPedigreeFunction": 0.45,
    "Age": 35
}

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from backend.api import app

client = TestClient(app)

def get(path):
    response = client.get(path)
    return response.status_code, response.content

def predict(data):
    response = client.post("/predict", json=data)
    return response.status_code, response.json()


class DiaPredictTests(unittest.TestCase):

    def test_01_api_home(self):
        status, body = get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"DiaPredict AI", body)

    def test_02_dashboard(self):
        status, body = get("/dashboard")
        self.assertEqual(status, 200)
        self.assertIn(b"DiaPredict AI", body)

    def test_03_api_docs(self):
        status, body = get("/docs")
        self.assertEqual(status, 200)

    def test_04_metrics(self):
        status, body = get("/metrics")
        self.assertEqual(status, 200)
        metrics = json.loads(body)
        self.assertEqual(metrics["testing_records"], 154)
        self.assertTrue(0 <= metrics["accuracy"] <= 1)

    def test_05_eda_report(self):
        status, body = get("/reports/eda")
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(b"\x89PNG"))

    def test_06_evaluation_report(self):
        status, body = get("/reports/evaluation")
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(b"\x89PNG"))

    def test_07_demo_prediction(self):
        status, result = predict(SAMPLE)
        self.assertEqual(status, 200)
        self.assertEqual(result["prediction"], 0)

    def test_08_score_range(self):
        status, result = predict(SAMPLE)
        self.assertEqual(status, 200)
        self.assertTrue(
            0 <= result["positive_class_score"] <= 1
        )

    def test_09_missing_measurement(self):
        data = SAMPLE.copy()
        data["Insulin"] = None
        status, result = predict(data)
        self.assertEqual(status, 200)

    def test_10_invalid_age(self):
        data = SAMPLE.copy()
        data["Age"] = -10
        status, result = predict(data)
        self.assertEqual(status, 422)

    def test_11_invalid_glucose(self):
        data = SAMPLE.copy()
        data["Glucose"] = 0
        status, result = predict(data)
        self.assertEqual(status, 422)

    def test_12_disclaimer(self):
        status, result = predict(SAMPLE)
        self.assertEqual(status, 200)
        self.assertIn("disclaimer", result)
        self.assertIn("Not for medical diagnosis", result["disclaimer"])


if __name__ == "__main__":

    unittest.main(verbosity=2)

