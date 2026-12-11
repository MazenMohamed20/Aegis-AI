
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.aegis_ai.detection.anomaly_detector import FEATURE_COLUMNS


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Default model storage location
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "isolation_forest.joblib"


def save_model(
    model: IsolationForest,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> None:
    """
    Save a trained Isolation Forest model to disk.
    """

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(model, model_path)



def load_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> IsolationForest:
    """
    Load a previously trained Isolation Forest model.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not isinstance(model, IsolationForest):
        raise TypeError(
            "Loaded object is not an IsolationForest model."
        )

    return model



def predict_anomalies(
    model: IsolationForest,
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Predict anomalies in new monitoring observations.

    Returns:
        DataFrame containing predictions and anomaly scores.
    """

    if data.empty:
        raise ValueError("Input data must not be empty.")

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    features = data[FEATURE_COLUMNS]

    if features.isnull().any().any():
        raise ValueError(
            "Input data must not contain missing values."
        )

    if not features.map(
        lambda value: isinstance(value, (int, float))
    ).all().all():
        raise ValueError(
            "All monitoring features must be numeric."
        )

    # Isolation Forest:
    # 1 = Normal
    # -1 = Anomaly
    raw_predictions = model.predict(features)

    # Convert predictions:
    # 0 = Normal
    # 1 = Anomaly
    predictions = (raw_predictions == -1).astype(int)

    # Higher scores indicate higher anomaly likelihood.
    anomaly_scores = -model.score_samples(features)

    return pd.DataFrame(
        {
            "is_anomaly": predictions,
            "anomaly_score": anomaly_scores,
        },
        index=data.index,
    )
