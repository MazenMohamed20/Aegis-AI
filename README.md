# Aegis AI

An anomaly detection API for IT operations monitoring. It takes four system metrics, CPU usage, memory usage, latency and error rate, scores them against what normal behaviour looks like, and answers whether the reading is an incident.

## What it does

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | `status`, `application`, `version` |
| `POST /predict` | `prediction` (`normal` or `anomaly`), `is_anomaly`, `anomaly_score` for one reading |
| `POST /monitoring-data` | accepts a reading and echoes it back, the ingest path for a future collector |

A reading is four numbers: `cpu_usage` and `memory_usage` as percentages from 0 to 100, `latency_ms` at 0 or above, and `error_rate` from 0 to 100. The schema rejects anything outside those ranges.

The model is loaded once when the app starts, through the FastAPI lifespan, and kept on `app.state.model`. A missing model file, or a file that is not an Isolation Forest, fails at startup instead of at the first request.

## The model

- Isolation Forest with 200 trees, `contamination="auto"` and `random_state=42`.
- It is trained without labels. The labels exist only to evaluate it: a 75/25 stratified split, then a confusion matrix, a classification report and ROC AUC on the held-out quarter.
- Scores come from `-score_samples`, so a higher number means more unusual.
- The trained model is saved with joblib to `models/isolation_forest.joblib` and reloaded by the API.

## The data

`src/aegis_ai/data/generator.py` builds the training set, and it is synthetic: normal behaviour around 45% CPU, 55% memory, 120 ms latency and a 1% error rate, incidents around 92% CPU, 90% memory, 500 ms and 12%, with 5% anomalies by default, all clipped to realistic ranges.

## Layout

| Path | What is in it |
| --- | --- |
| `src/aegis_ai/api/` | the FastAPI app, the routes and the pydantic schemas |
| `src/aegis_ai/detection/` | training and evaluation, plus the model service that saves, loads and predicts |
| `src/aegis_ai/data/` | the synthetic monitoring data generator |
| `src/aegis_ai/db/`, `src/aegis_ai/monitoring/` | empty packages, reserved for the next phases |
| `models/isolation_forest.joblib` | the trained model the API loads |
| `tests/` | API, detector, model service and generator tests |

## Run it

```bash
pip install -r requirements.txt
uvicorn src.aegis_ai.api.app:app --reload
```

Then send a reading:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cpu_usage": 95, "memory_usage": 95, "latency_ms": 600, "error_rate": 15}'
```

## Tests

```bash
pip install pytest httpx
pytest
```

The suite covers the API endpoints, the anomaly detector, the model service and the data generator. It needs the runtime packages plus `pytest` and `httpx`, which the FastAPI test client imports. `.github/workflows/tests.yml` runs it on every push to `main` and on every pull request.

`src/aegis_ai/main.py` is a placeholder that prints two lines. The API is the entry point.

## Limits

- The model is trained on synthetic data, so its scores are only as realistic as the generator. No real telemetry is in the repo.
- `/monitoring-data` accepts a reading and echoes it. Nothing is stored yet, and the `db` package is empty.
- One reading per request, no batch endpoint.
- Docker is listed as planned in the project plan but is not in the repo.
- `requirements.txt` pins `scikit-learn` to 1.7.2 because `models/isolation_forest.joblib` is a pickle from an older version and newer releases refuse to load it. Retraining with `train_anomaly_detector` and saving with `save_model` would remove the pin.
- No accuracy figures are quoted here because the repo does not record the output of a training run.

