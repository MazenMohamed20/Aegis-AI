
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_monitoring_data(
    n_samples: int = 1000,
    anomaly_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic system monitoring metrics.

    Labels:
        0 = normal observation
        1 = anomalous observation
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    if not 0 <= anomaly_ratio <= 1:
        raise ValueError("anomaly_ratio must be between 0 and 1.")

    rng = np.random.default_rng(random_state)

    n_anomalies = int(n_samples * anomaly_ratio)
    n_normal = n_samples - n_anomalies

    # Generate normal system behavior.
    normal_data = pd.DataFrame(
        {
            "cpu_usage": rng.normal(45, 12, n_normal),
            "memory_usage": rng.normal(55, 10, n_normal),
            "latency_ms": rng.normal(120, 25, n_normal),
            "error_rate": rng.normal(1.0, 0.5, n_normal),
            "is_anomaly": 0,
        }
    )

    # Generate simulated incidents.
    anomaly_data = pd.DataFrame(
        {
            "cpu_usage": rng.normal(92, 4, n_anomalies),
            "memory_usage": rng.normal(90, 5, n_anomalies),
            "latency_ms": rng.normal(500, 100, n_anomalies),
            "error_rate": rng.normal(12, 3, n_anomalies),
            "is_anomaly": 1,
        }
    )

    # Combine normal observations and incidents.
    data = pd.concat(
        [normal_data, anomaly_data],
        ignore_index=True,
    )

    # Keep metric values within realistic ranges.
    data["cpu_usage"] = data["cpu_usage"].clip(0, 100)
    data["memory_usage"] = data["memory_usage"].clip(0, 100)
    data["latency_ms"] = data["latency_ms"].clip(1, None)
    data["error_rate"] = data["error_rate"].clip(0, 100)

    # Mix the rows so incidents are not grouped at the end.
    data = data.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    print("Data generation complete. Sample of generated data:")
    return data
