
import pandas as pd

from fastapi import APIRouter, Request

from src.aegis_ai.api.schemas import (
    MonitoringData,
    MonitoringDataResponse,
    PredictionResponse,
)

from src.aegis_ai.detection.model_service import (
    predict_anomalies,
)


router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": "Aegis AI",
        "version": "1.0.0",
    }


@router.post(
    "/monitoring-data",
    response_model=MonitoringDataResponse,
)
async def receive_monitoring_data(data: MonitoringData):

    print("Received monitoring data:", data.model_dump())

    return MonitoringDataResponse(
        message="Monitoring data received successfully.",
        received=True,
        data=data,
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
)
async def predict(
    data: MonitoringData,
    request: Request,
):
    """
    Predict whether incoming monitoring data is anomalous.
    """

    model = request.app.state.model

    input_data = pd.DataFrame(
        [data.model_dump()]
    )

    result = predict_anomalies(
        model,
        input_data,
    )

    is_anomaly = int(result.iloc[0]["is_anomaly"])
    anomaly_score = float(result.iloc[0]["anomaly_score"])

    prediction = (
        "anomaly" if is_anomaly == 1 else "normal"
    )

    return PredictionResponse(
        message="Prediction completed successfully.",
        prediction=prediction,
        is_anomaly=bool(is_anomaly),
        anomaly_score=anomaly_score,
    )
