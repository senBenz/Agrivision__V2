"""HTTP API serving one crop disease model version. Standalone on purpose: the Docker image only
contains this file, model.keras and metadata.json (no agentops package, no agent tools).

    GET  /health    liveness/readiness probe
    GET  /version   model version, classes, dataset version, git commit, metrics
    POST /predict   {"images": ["<base64 image>", ...]} (1 to 100) -> one diagnosis per image
"""

import base64
import binascii
import io
import json
import os
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app"))
MAX_IMAGES = 100
MAX_PIXELS = 40_000_000  # same cap as agentops.agents.data.images: a bigger photo could exhaust memory


class ImageTooLarge(ValueError):
    pass
model = keras.models.load_model(MODEL_DIR / "model.keras")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
CLASSES: list[str] = metadata["classes"]
IMAGE_SIZE: int = metadata["image_size"]

app = FastAPI(title="crop-disease model", version=str(metadata["version"]))


def load_for_model(data: bytes, size: int) -> np.ndarray:
    """Same as agentops.agents.data.images.load_for_model (a test keeps them identical)."""
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ImageTooLarge(f"{image.width}x{image.height} is over {MAX_PIXELS // 1_000_000} MP")
        pixels = np.asarray(image.convert("RGB"))  # uint8: no full-size float copy of a big photo
    resized = tf.image.resize(pixels, (size, size), method="bilinear").numpy()
    return np.clip(resized, 0, 255).astype(np.float32)


class PredictRequest(BaseModel):
    images: list[str]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": metadata["version"]}


@app.get("/version")
def version() -> dict:
    keys = ("model_name", "version", "metrics", "git_commit", "registered_at")
    return ({key: metadata.get(key) for key in keys}
            | {"classes": len(CLASSES), "image_size": IMAGE_SIZE, "dataset": metadata["dataset"].get("version")})


def _decode(index: int, text: str) -> np.ndarray:
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail=f"image {index}: not valid base64") from None
    try:
        return load_for_model(data, IMAGE_SIZE)
    except (ImageTooLarge, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=422, detail=f"image {index}: too large ({error})") from None
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail=f"image {index}: not a readable image") from None


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    if not 1 <= len(request.images) <= MAX_IMAGES:
        raise HTTPException(status_code=422, detail=f"send between 1 and {MAX_IMAGES} images")
    batch = np.stack([_decode(i, text) for i, text in enumerate(request.images)])
    probabilities = model.predict(batch, verbose=0)
    predictions = []
    for row in probabilities:
        top = np.argsort(row)[::-1][:3]
        predictions.append({
            "label": CLASSES[top[0]],
            "confidence": round(float(row[top[0]]), 4),
            "top3": [{"label": CLASSES[i], "confidence": round(float(row[i]), 4)} for i in top],
        })
    return {"model_version": metadata["version"], "predictions": predictions}
