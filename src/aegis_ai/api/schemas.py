from pydantic import BaseModel, Field
from typing import Literal

class MonitoringData(BaseModel):

    """
    Represents system monitoring metrics
    received by the Aegis AI API.
    """

    cpu_usage: float = Field(
        ge=0,
        le=100,
        description="CPU usage percentage"
    )
    memory_usage: float = Field(
        ge=0,
        le=100,
        description="Memory usage percentage"
    )
    latency_ms: float = Field(
        ge=0,
        description="Latency in milliseconds"
    )
    error_rate: float = Field(
        ge=0,
        le=100,
        description="Error rate as a fraction (0 to 100)"
    )

class MonitoringDataResponse(BaseModel):
    """
    Represents the response after receiving monitoring data.
    """
    message: str
    received :bool
    data: MonitoringData


class PredictionResponse(BaseModel):
    """
    Represents the response after making a prediction.
    """
    message: str
    prediction: Literal["normal", "anomaly"]
    is_anomaly: bool
    anomaly_score: float