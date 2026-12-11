
import pytest

from src.aegis_ai.data.generator import generate_monitoring_data
from src.aegis_ai.detection.anomaly_detector import (
    train_anomaly_detector,
)


def test_model_trains_and_returns_metrics():
    data = generate_monitoring_data()

    result = train_anomaly_detector(data)

    assert "model" in result
    assert "metrics" in result
    assert result["metrics"]["test_samples"] == 250


def test_model_returns_valid_roc_auc():
    data = generate_monitoring_data()

    result = train_anomaly_detector(data)
    roc_auc = result["metrics"]["roc_auc"]

    assert 0.0 <= roc_auc <= 1.0


def test_model_predicts_anomalies():
    data = generate_monitoring_data()

    result = train_anomaly_detector(data)

    assert result["metrics"]["predicted_anomalies"] > 0


def test_empty_dataset_is_rejected():
    data = generate_monitoring_data().iloc[0:0]

    with pytest.raises(ValueError, match="must not be empty"):
        train_anomaly_detector(data)


def test_missing_columns_are_rejected():
    data = generate_monitoring_data().drop(columns=["cpu_usage"])

    with pytest.raises(ValueError, match="Missing required columns"):
        train_anomaly_detector(data)


def test_single_class_dataset_is_rejected():
    data = generate_monitoring_data()
    data["is_anomaly"] = 0

    with pytest.raises(ValueError, match="both normal and anomalous"):
        train_anomaly_detector(data)
