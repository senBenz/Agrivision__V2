import numpy as np
import pandas as pd
import pytest

from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import LocalStorage, ObjectNotFound


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


def test_bytes_json_and_frames_round_trip(storage):
    storage.put_bytes("raw", "a/b.bin", b"hello")
    storage.put_json("reports", "r.json", {"x": 1})
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    storage.put_frame("datasets", "d/train.csv", frame)

    assert storage.get_bytes("raw", "a/b.bin") == b"hello"
    assert storage.get_json("reports", "r.json") == {"x": 1}
    pd.testing.assert_frame_equal(storage.get_frame("datasets", "d/train.csv"), frame)
    assert storage.exists("raw", "a/b.bin")
    assert storage.list_keys("datasets", "d/") == ["d/train.csv"]


def test_missing_object_raises(storage):
    with pytest.raises(ObjectNotFound):
        storage.get_bytes("raw", "nope.csv")


def test_keys_cannot_escape_the_storage_root(storage):
    with pytest.raises(ValueError):
        storage.put_bytes("raw", "../outside.txt", b"x")


def _tiny_model():
    import keras

    keras.utils.set_random_seed(0)
    inputs = keras.Input((4,))
    return keras.Model(inputs, keras.layers.Dense(2, activation="softmax")(inputs))


def test_registry_versions_and_production_pointer(storage):
    registry = ModelRegistry(storage, "crop-disease")
    model = _tiny_model()
    x = np.arange(8, dtype="float32").reshape(2, 4)

    v1 = registry.register(model, {"metrics": {"accuracy": 0.8}})
    v2 = registry.register(model, {"metrics": {"accuracy": 0.9}})

    assert (v1, v2) == (1, 2)
    assert storage.exists("registry", "crop-disease/v1/model.keras")
    assert registry.metadata(2)["metrics"] == {"accuracy": 0.9}
    assert registry.metadata(2)["version"] == 2
    np.testing.assert_allclose(registry.load_model(1).predict(x, verbose=0), model.predict(x, verbose=0), rtol=1e-6)
    assert registry.production() is None

    registry.set_production(2, {"image": "crop-disease:v2"})

    assert registry.production()["version"] == 2
    assert registry.list_versions() == [1, 2]


def test_agent_credentials_are_read_from_the_env_file(tmp_path, monkeypatch):
    from agentops.shared.settings import Settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTOPS_UI_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AGENTOPS_UI_SECRET_KEY", raising=False)
    (tmp_path / ".env").write_text("AGENTOPS_UI_ACCESS_KEY=ui-user\nAGENTOPS_UI_SECRET_KEY=s3cret\n")

    assert Settings().credentials_for("ui") == ("ui-user", "s3cret")


def test_environment_variables_take_precedence_over_the_env_file(tmp_path, monkeypatch):
    from agentops.shared.settings import Settings

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("AGENTOPS_UI_ACCESS_KEY=from-file\nAGENTOPS_UI_SECRET_KEY=from-file\n")
    monkeypatch.setenv("AGENTOPS_UI_ACCESS_KEY", "from-env")
    monkeypatch.setenv("AGENTOPS_UI_SECRET_KEY", "from-env")

    assert Settings().credentials_for("ui") == ("from-env", "from-env")


def test_file_upload_download_round_trip(storage, tmp_path):
    source = tmp_path / "in.tar"
    source.write_bytes(b"archive bytes" * 1000)
    storage.upload_file("raw", "plantvillage/batch_1.tar", source)

    target = tmp_path / "out" / "copy.tar"
    storage.download_file("raw", "plantvillage/batch_1.tar", target)

    assert target.read_bytes() == source.read_bytes()
    assert storage.exists("raw", "plantvillage/batch_1.tar")
    with pytest.raises(ObjectNotFound):
        storage.download_file("raw", "nope.tar", tmp_path / "x.tar")
