import base64
import importlib
import io
import json
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from agentops.agents.data.images import load_for_model
from agentops.agents.training.pipeline import ModelConfig, build_model
from tests.conftest import synthetic_image

CLASSES = ["00_class_0", "01_class_1", "02_class_2"]


@pytest.fixture(scope="module")
def app_module(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    build_model(ModelConfig(backbone="simple_cnn", image_size=64), num_classes=3).save(folder / "model.keras")
    (folder / "metadata.json").write_text(json.dumps({
        "model_name": "crop-disease", "version": 7, "classes": CLASSES, "image_size": 64,
        "metrics": {"accuracy": 0.95}, "dataset": {"version": "abc"}, "git_commit": "c0ffee"}))
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_DIR", str(folder))
    sys.modules.pop("agentops.serving.app", None)
    module = importlib.import_module("agentops.serving.app")
    yield module
    mp.undo()
    sys.modules.pop("agentops.serving.app", None)


@pytest.fixture(scope="module")
def client(app_module):
    return TestClient(app_module.app)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def test_health_and_version(client):
    assert client.get("/health").json() == {"status": "ok", "version": 7}
    version = client.get("/version").json()
    assert (version["version"], version["classes"], version["dataset"]) == (7, 3, "abc")


def test_predict_returns_one_answer_per_image(client):
    answer = client.post("/predict", json={"images": [_b64(synthetic_image(c, 1)) for c in range(3)]}).json()
    assert answer["model_version"] == 7
    assert len(answer["predictions"]) == 3
    for prediction in answer["predictions"]:
        assert prediction["label"] in CLASSES
        assert 0 <= prediction["confidence"] <= 1
        assert [p["label"] for p in prediction["top3"]][0] == prediction["label"]
        assert len(prediction["top3"]) == 3


@pytest.mark.parametrize("data", [
    synthetic_image(0, 2, mode="L", fmt="PNG"),
    synthetic_image(1, 3, mode="RGBA", fmt="PNG"),
    synthetic_image(2, 4, size=300),
])
def test_predict_accepts_png_grayscale_and_odd_sizes(client, data):
    response = client.post("/predict", json={"images": [_b64(data)]})
    assert response.status_code == 200, response.text


def test_bad_base64_is_422_with_index(client):
    good = _b64(synthetic_image(0, 5))
    response = client.post("/predict", json={"images": [good, "%%% not base64 %%%"]})
    assert response.status_code == 422
    assert "image 1" in response.json()["detail"]


def test_not_an_image_is_422_with_index(client):
    response = client.post("/predict", json={"images": [_b64(b"just some text")]})
    assert response.status_code == 422
    assert "image 0" in response.json()["detail"]


@pytest.mark.parametrize("count", [0, 101])
def test_empty_or_too_many_images_is_422(client, count):
    image = _b64(synthetic_image(0, 6))
    assert client.post("/predict", json={"images": [image] * count}).status_code == 422


def test_serving_and_qa_preprocess_identically(app_module):
    for data in (synthetic_image(0, 7), synthetic_image(1, 8, mode="L", fmt="PNG"), synthetic_image(2, 9, size=150)):
        np.testing.assert_array_equal(app_module.load_for_model(data, 64), load_for_model(data, 64))


def test_oversized_image_is_422_not_500(client):
    buffer = io.BytesIO()
    Image.new("RGB", (7000, 7000), (0, 120, 0)).save(buffer, format="PNG")  # 49 MP over the 40 MP cap
    response = client.post("/predict", json={"images": [_b64(buffer.getvalue())]})
    assert response.status_code == 422
    assert "image 0" in response.json()["detail"] and "too large" in response.json()["detail"]
