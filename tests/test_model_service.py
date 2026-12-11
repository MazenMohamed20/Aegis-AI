
import pandas as pd
import pytest

from src.aegis_ai.data.generator import generate_monitoring_data
from src.aegis_ai.detection.anomaly_detector import train_anomaly_detector
from src.aegis_ai.detection.model_service import (
    save_model,
    load_model,
    predict_anomalies,
)


@pytest.fixture
def trained_model():
    data = generate_monitoring_data()
    result = train_anomaly_detector(data)
    return result["model"]


def test_model_save_and_load(trained_model, tmp_path):
    model_path = tmp_path / "model.joblib"

    save_model(trained_model, model_path)
    loaded_model = load_model(model_path)

    assert loaded_model is not None


def test_predictions_match_after_loading(trained_model, tmp_path):
    model_path = tmp_path / "model.joblib"

    data = generate_monitoring_data(n_samples=20)

    original_predictions = predict_anomalies(
        trained_model, data
    )

    save_model(trained_model, model_path)
    loaded_model = load_model(model_path)

    loaded_predictions = predict_anomalies(
        loaded_model, data
    )

    pd.testing.assert_frame_equal(
        original_predictions,
        loaded_predictions,
    )


def test_missing_model_file():
    with pytest.raises(FileNotFoundError):
        load_model("missing_model.joblib")


def test_empty_prediction_data(trained_model):
    with pytest.raises(ValueError, match="must not be empty"):
        predict_anomalies(trained_model, pd.DataFrame())


def test_missing_prediction_columns(trained_model):
    data = pd.DataFrame({
        "cpu_usage": [50],
        "memory_usage": [60],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        predict_anomalies(trained_model, data)
