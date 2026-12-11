from __future__ import annotations

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "cpu_usage",
    "memory_usage",
    "latency_ms",
    "error_rate",
]


def train_anomaly_detector(
    data: pd.DataFrame,
    random_state: int = 42,
) -> dict:
    """Train and evaluate an Isolation Forest anomaly detector."""

    if data.empty:
        raise ValueError("Input data must not be empty.")

    required_columns = FEATURE_COLUMNS + ["is_anomaly"]
    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if data["is_anomaly"].nunique() < 2:
        raise ValueError(
            "Data must contain both normal and anomalous observations."
        )

    X = data[FEATURE_COLUMNS]
    y = data["is_anomaly"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
    )

    # Train without using the ground-truth labels.
    model.fit(X_train)

    # Isolation Forest returns 1 for normal and -1 for anomaly.
    raw_predictions = model.predict(X_test)
    predictions = (raw_predictions == -1).astype(int)

    # Higher scores indicate observations more likely to be anomalous.
    anomaly_scores = -model.score_samples(X_test)

    metrics = {
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(y_test, anomaly_scores),
        "test_samples": len(y_test),
        "actual_anomalies": int(y_test.sum()),
        "predicted_anomalies": int(predictions.sum()),
    }

    return {
        "model": model,
        "metrics": metrics,
    }
