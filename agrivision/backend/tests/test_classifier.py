import base64
import json

import httpx
import pytest

from backend.services.classifier import ModelClient, ModelUnavailable, Prediction

ONE = {"label": "37_Tomato_healthy", "confidence": 0.98, "top3": [{"label": "37_Tomato_healthy", "confidence": 0.98}]}


def client(handler) -> ModelClient:
    return ModelClient("http://model.test", transport=httpx.MockTransport(handler))


def test_predict_parses_answer():
    def handler(request):
        assert request.url.path == "/predict"
        assert [base64.b64decode(i) for i in json.loads(request.content)["images"]] == [b"a", b"b"]
        return httpx.Response(200, json={"model_version": 2, "predictions": [ONE, ONE]})

    version, predictions = client(handler).predict([b"a", b"b"])
    assert version == 2
    assert predictions == [Prediction("37_Tomato_healthy", 0.98, ONE["top3"])] * 2


def timeout(request):
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(500), lambda r: httpx.Response(200, text="<html>"), lambda r: httpx.Response(200, json={}),
    lambda r: httpx.Response(200, json={"model_version": 2, "predictions": [ONE]}), timeout,
], ids=["500", "not json", "no predictions", "wrong count", "timeout"])
def test_predict_raises_model_unavailable(handler):
    with pytest.raises(ModelUnavailable):
        client(handler).predict([b"a", b"b"])
