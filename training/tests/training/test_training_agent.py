import numpy as np
import pytest

from agentops.agents.data.agent import run_data_agent
from agentops.agents.data.images import load_for_model, read_archive
from agentops.agents.training.agent import run_training_agent
from agentops.agents.training.pipeline import BACKBONES, ModelConfig, build_model
from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import DATASETS, RAW
from tests.conftest import FakeLLM, make_image_batch

# small and fast: no download, 64 px, 2 epochs
QUICK = ModelConfig(backbone="simple_cnn", epochs=2, batch_size=16, image_size=64)


@pytest.fixture
def dataset(storage, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    storage.upload_file(RAW, "plantvillage/batch_1.tar", make_image_batch(tmp_path))
    ref, _ = run_data_agent("plantvillage/batch_1.tar", storage)
    return ref


def test_config_rejects_unknown_backbone_and_out_of_range_params():
    with pytest.raises(ValueError):
        ModelConfig(backbone="resnet152")
    with pytest.raises(ValueError):
        ModelConfig(backbone="mobilenet_v3_small", learning_rate=1.0)
    with pytest.raises(ValueError):
        ModelConfig(backbone="mobilenet_v3_small", epochs=500)


def test_simple_cnn_never_uses_pretrained_weights():
    assert ModelConfig(backbone="simple_cnn").weights is None


@pytest.mark.parametrize("backbone", BACKBONES)
def test_every_backbone_builds_without_downloading(backbone):
    model = build_model(ModelConfig(backbone=backbone, weights=None, image_size=64), num_classes=3)
    assert model.input_shape == (None, 64, 64, 3)
    assert model.output_shape == (None, 3)


def test_registered_model_has_required_metadata(storage, dataset):
    registry = ModelRegistry(storage, "crop-disease")

    model_ref, report = run_training_agent(dataset, storage, registry, author="saad", config=QUICK)

    meta = registry.metadata(int(model_ref.version))
    prefix = dataset.key.rsplit("/", 1)[0]
    assert meta["classes"] == storage.get_json(DATASETS, f"{prefix}/classes.json")
    assert meta["image_size"] == 64
    assert meta["dataset"]["version"] == dataset.version
    assert meta["author"] == "saad"
    assert {"git_commit", "mlflow_run_id", "tensorflow_version", "history"} <= set(meta)
    assert 0.5 < meta["metrics"]["accuracy"] <= 1  # three colours: easy to tell apart
    assert 0 < meta["metrics"]["f1"] <= 1
    assert model_ref.model_uri == f"registry://crop-disease/v{model_ref.version}"
    assert report["config_decided_by"] == "rules"


def test_loaded_model_predicts_one_probability_row_per_image(storage, dataset, tmp_path):
    registry = ModelRegistry(storage, "crop-disease")
    model_ref, _ = run_training_agent(dataset, storage, registry, config=QUICK)

    archive = tmp_path / "test.tar"
    storage.download_file(DATASETS, dataset.key, archive)
    images = np.stack([load_for_model(data, 64) for _, _, data in list(read_archive(archive))[:5]])
    proba = registry.load_model(int(model_ref.version)).predict(images, verbose=0)

    assert proba.shape == (5, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-5)


def test_training_is_reproducible(storage, dataset):
    registry = ModelRegistry(storage, "crop-disease")

    first, _ = run_training_agent(dataset, storage, registry, config=QUICK)
    second, _ = run_training_agent(dataset, storage, registry, config=QUICK)

    m1, m2 = registry.metadata(int(first.version))["metrics"], registry.metadata(int(second.version))["metrics"]
    assert abs(m1["accuracy"] - m2["accuracy"]) <= 0.02  # TensorFlow on CPU is not bit-exact


def test_valid_llm_config_is_used(storage, dataset):
    registry = ModelRegistry(storage, "crop-disease")
    llm = FakeLLM({"backbone": "simple_cnn", "epochs": 1, "batch_size": 8, "image_size": 64, "reason": "quick"})

    _, report = run_training_agent(dataset, storage, registry, llm=llm, config=QUICK)

    assert report["config_decided_by"] == "llm"
    assert report["config"]["epochs"] == 1


def test_invalid_llm_config_falls_back(storage, dataset):
    registry = ModelRegistry(storage, "crop-disease")

    _, report = run_training_agent(dataset, storage, registry, llm=FakeLLM({"backbone": "resnet152"}), config=QUICK)

    assert report["config_decided_by"] == "rules"
    assert report["config"] == QUICK.model_dump()



def test_training_shows_each_epoch_and_logs_curves_to_mlflow(storage, dataset, tmp_path, capsys):
    from mlflow.tracking import MlflowClient

    _, report = run_training_agent(dataset, storage, ModelRegistry(storage, "crop-disease"), config=QUICK)

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("epoch ")]
    assert len(lines) == report["epochs_run"] == 2
    assert all(k in lines[0] for k in ("epoch 1/2", "loss", "val_accuracy", "learning_rate", "s"))
    history = MlflowClient().get_metric_history(report["mlflow_run_id"], "val_accuracy")
    assert [point.step for point in history] == [1, 2]
