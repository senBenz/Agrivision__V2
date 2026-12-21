import pytest

from agentops.agents.data.agent import run_data_agent
from agentops.agents.training.agent import run_training_agent
from agentops.agents.training.pipeline import DEFAULT_CONFIG, FEATURES, ModelConfig, build_pipeline
from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import RAW
from tests.conftest import FakeLLM


@pytest.fixture
def dataset(storage, raw_frame, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    storage.put_bytes(RAW, "batch.csv", raw_frame.to_csv(index=False).encode())
    ref, _ = run_data_agent("batch.csv", storage)
    return ref


def test_sensitive_and_id_like_columns_are_not_features():
    assert not {"sex", "race", "fnlwgt", "education", "income"} & set(FEATURES)


def test_config_rejects_unknown_model_and_out_of_range_params():
    with pytest.raises(ValueError):
        ModelConfig(model="neural_net")
    with pytest.raises(ValueError):
        ModelConfig(model="random_forest", params={"n_estimators": 100000})


def test_training_is_reproducible(storage, dataset):
    registry = ModelRegistry(storage, "adult-income")

    first, _ = run_training_agent(dataset, storage, registry, llm=None)
    second, _ = run_training_agent(dataset, storage, registry, llm=None)

    m1, m2 = registry.metadata(int(first.version)), registry.metadata(int(second.version))
    assert m1["metrics"] == m2["metrics"]


def test_registered_model_has_required_metadata(storage, dataset):
    registry = ModelRegistry(storage, "adult-income")

    model_ref, report = run_training_agent(dataset, storage, registry, llm=None, author="saad")

    meta = registry.metadata(int(model_ref.version))
    assert meta["dataset"]["version"] == dataset.version
    assert meta["author"] == "saad"
    assert "git_commit" in meta and "mlflow_run_id" in meta
    assert 0.5 < meta["metrics"]["accuracy"] <= 1
    assert model_ref.model_uri == f"registry://adult-income/v{model_ref.version}"
    assert report["config_decided_by"] == "rules"
    rows = storage.get_frame("datasets", dataset.key).head(5)
    assert len(registry.load_model(int(model_ref.version)).predict(rows[FEATURES])) == 5


def test_valid_llm_config_is_used(storage, dataset):
    registry = ModelRegistry(storage, "adult-income")
    llm = FakeLLM({"model": "logistic_regression", "params": {"alpha": 2.0}, "reason": "fast baseline"})

    _, report = run_training_agent(dataset, storage, registry, llm=llm)

    assert report["config"] == {"model": "logistic_regression", "params": {"alpha": 2.0}}
    assert report["config_decided_by"] == "llm"


def test_invalid_llm_config_falls_back(storage, dataset):
    registry = ModelRegistry(storage, "adult-income")
    llm = FakeLLM({"model": "random_forest", "params": {"max_depth": -3}})

    _, report = run_training_agent(dataset, storage, registry, llm=llm)

    assert report["config"] == DEFAULT_CONFIG.model_dump()
    assert report["config_decided_by"] == "rules"
