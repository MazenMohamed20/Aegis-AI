
import pytest

from fastapi.testclient import TestClient

from src.aegis_ai.api.app import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_anomaly(client):
    payload = {
        "cpu_usage": 95,
        "memory_usage": 95,
        "latency_ms": 600,
        "error_rate": 15,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["normal", "anomaly"]
    assert isinstance(result["is_anomaly"], bool)
    assert isinstance(result["anomaly_score"], float)


def test_predict_invalid_cpu_usage(client):
    payload = {
        "cpu_usage": 150,
        "memory_usage": 95,
        "latency_ms": 600,
        "error_rate": 15,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_missing_field(client):
    payload = {
        "cpu_usage": 95,
        "memory_usage": 95,
        "latency_ms": 600,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_monitoring_data_endpoint(client):
    payload = {
        "cpu_usage": 75,
        "memory_usage": 60,
        "latency_ms": 120,
        "error_rate": 2,
    }

    response = client.post(
        "/monitoring-data",
        json=payload,
    )

    assert response.status_code == 200
    assert response.json()["received"] is True
