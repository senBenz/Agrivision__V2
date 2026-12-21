"""HTTP API serving one model version. Standalone on purpose: the Docker image only
contains this file, model.joblib and metadata.json (no agentops package, no agent tools).

    GET  /health    liveness/readiness probe
    GET  /version   model version, dataset version, git commit, metrics
    POST /predict   {"records": [{feature: value, ...}, ...]} -> labels and probabilities
"""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app"))
model = joblib.load(MODEL_DIR / "model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
FEATURES: list[str] = metadata["features"]

app = FastAPI(title="adult-income model", version=str(metadata["version"]))


class PredictRequest(BaseModel):
    records: list[dict]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": metadata["version"]}


@app.get("/version")
def version() -> dict:
    keys = ("model_name", "version", "metrics", "git_commit", "author", "registered_at")
    return {key: metadata.get(key) for key in keys} | {"dataset": metadata["dataset"].get("version")}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    if not request.records:
        raise HTTPException(status_code=422, detail="records is empty")
    frame = pd.DataFrame(request.records)
    missing = [feature for feature in FEATURES if feature not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"missing features: {missing}")
    probabilities = model.predict_proba(frame[FEATURES])[:, 1]
    return {
        "version": metadata["version"],
        "predictions": [int(p >= 0.5) for p in probabilities],
        "probabilities": [round(float(p), 4) for p in probabilities],
    }
