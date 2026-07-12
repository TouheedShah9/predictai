import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_predict_returns_valid_structure():
    payload = {
        "rms": 0.58,
        "kurtosis": 4.6,
        "skewness": 0.05,
        "crest_factor": 5.4,
        "spectral_energy": 2000000000
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "prediction" in data
    assert "confidence" in data
    assert "low_confidence_flag" in data
    assert "explanation" in data
    assert "anomaly_detection" in data

    assert isinstance(data["prediction"], str)
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["explanation"], list)
    assert len(data["explanation"]) == 5


def test_predict_classifies_outer_race_fault_correctly():
    payload = {
        "rms": 0.58,
        "kurtosis": 4.6,
        "skewness": 0.05,
        "crest_factor": 5.4,
        "spectral_energy": 2000000000
    }
    response = client.post("/predict", json=payload)
    data = response.json()
    assert data["prediction"] == "Outer Race Fault"


def test_predict_classifies_normal_correctly():
    payload = {
        "rms": 0.066,
        "kurtosis": -0.05,
        "skewness": -0.1,
        "crest_factor": 4.2,
        "spectral_energy": 170000000
    }
    response = client.post("/predict", json=payload)
    data = response.json()
    assert data["prediction"] == "Normal"


def test_predict_rejects_missing_fields():
    payload = {"rms": 0.5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_anomaly_detection_present():
    payload = {
        "rms": 0.58,
        "kurtosis": 4.6,
        "skewness": 0.05,
        "crest_factor": 5.4,
        "spectral_energy": 2000000000
    }
    response = client.post("/predict", json=payload)
    data = response.json()
    anomaly = data["anomaly_detection"]
    assert "reconstruction_error" in anomaly
    assert "threshold" in anomaly
    assert "is_anomaly" in anomaly
    assert isinstance(anomaly["is_anomaly"], bool)


def test_predict_with_report_endpoint():
    payload = {
        "rms": 0.58,
        "kurtosis": 4.6,
        "skewness": 0.05,
        "crest_factor": 5.4,
        "spectral_energy": 2000000000
    }
    response = client.post("/predict_with_report", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "maintenance_report" in data
    assert isinstance(data["maintenance_report"], str)
    assert len(data["maintenance_report"]) > 0