
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.aegis_ai.api.routes import router
from src.aegis_ai.detection.model_service import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown.
    """

    print("Starting Aegis AI...")

    # Load the trained AI model once at startup.
    app.state.model = load_model()

    print("AI model loaded successfully.")

    yield # Application is running.

    # Application shutdown.
    print("Shutting down Aegis AI...")


app = FastAPI(
    title="Aegis AI",
    description="AI Operations and Anomaly Detection Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
