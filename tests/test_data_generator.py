
import pandas as pd
import pytest

from src.aegis_ai.data.generator import generate_monitoring_data


def test_default_dataset_shape():
    data = generate_monitoring_data()

    assert data.shape == (1000, 5)


def test_expected_anomaly_counts():
    data = generate_monitoring_data()

    assert (data["is_anomaly"] == 0).sum() == 950
    assert (data["is_anomaly"] == 1).sum() == 50


def test_no_missing_values():
    data = generate_monitoring_data()

    assert not data.isnull().any().any()


def test_metric_ranges():
    data = generate_monitoring_data()

    assert data["cpu_usage"].between(0, 100).all()
    assert data["memory_usage"].between(0, 100).all()
    assert (data["latency_ms"] >= 1).all()
    assert data["error_rate"].between(0, 100).all()


def test_reproducible_data():
    first = generate_monitoring_data(random_state=42)
    second = generate_monitoring_data(random_state=42)

    pd.testing.assert_frame_equal(first, second)


def test_invalid_sample_count():
    with pytest.raises(ValueError):
        generate_monitoring_data(n_samples=0)


def test_invalid_anomaly_ratio():
    with pytest.raises(ValueError):
        generate_monitoring_data(anomaly_ratio=1.5)
