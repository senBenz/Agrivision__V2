"""Client of the crop disease model, the service released by the training pipeline."""

import base64
from dataclasses import dataclass

import httpx


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    top3: list[dict]


class ModelClient:
    def __init__(self, url: str, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(base_url=url, timeout=60, transport=transport)

    def predict(self, images: list[bytes]) -> tuple[int, list[Prediction]]:
        """The model version, and one prediction per image in the same order."""
        try:
            answer = self._http.post("/predict", json={"images": [base64.b64encode(i).decode() for i in images]})
            answer.raise_for_status()
            body = answer.json()
            version = int(body["model_version"])
            predictions = [Prediction(p["label"], float(p["confidence"]), p["top3"]) for p in body["predictions"]]
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise ModelUnavailable(f"model service: {error!r}") from error
        if len(predictions) != len(images):
            raise ModelUnavailable(f"model service: {len(predictions)} predictions for {len(images)} images")
        return version, predictions
