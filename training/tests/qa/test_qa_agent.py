import base64
import io

import pytest
from PIL import Image

from agentops.agents.data.agent import run_data_agent
from agentops.agents.qa.agent import load_qa_config, run_qa_agent
from agentops.agents.training.agent import run_training_agent
from agentops.agents.training.pipeline import ModelConfig
from agentops.gate.engine import load_rules
from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import RAW, REGISTRY, REPORTS
from tests.conftest import FakeLLM, make_image_batch

QUICK = ModelConfig(backbone="simple_cnn", epochs=2, batch_size=16, image_size=64)
METRICS = {"accuracy", "f1", "top3_accuracy", "min_class_recall", "expected_calibration_error",
           "pytest_passed", "pytest_failed", "drifted_columns_share"}


@pytest.fixture
def trained(storage, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    storage.upload_file(RAW, "plantvillage/batch_1.tar", make_image_batch(tmp_path))
    dataset, _ = run_data_agent("plantvillage/batch_1.tar", storage)
    registry = ModelRegistry(storage, "crop-disease")

    def train():
        return run_training_agent(dataset, storage, registry, config=QUICK)[0]

    return registry, dataset, train


def _check(report, name):
    return next(check for check in report.checks if check.name == name)


def test_first_model_report(storage, trained):
    registry, dataset, train = trained
    model_ref = train()

    report, info = run_qa_agent(model_ref, dataset, storage, registry, run_id="run1")

    assert METRICS <= set(report.metrics)
    assert {c.name for c in report.checks} == {"metrics", "regression", "drift", "model_tests"}
    assert _check(report, "regression").details["baseline"] is None
    assert _check(report, "metrics").details["worst_classes"]
    assert storage.exists(REPORTS, "qa/run1.json")
    assert report.summary
    assert len(info["sample"]) == 5
    assert Image.open(io.BytesIO(base64.b64decode(info["sample"][0]))).size == (72, 72)


def test_second_model_is_compared_with_production(storage, trained):
    registry, dataset, train = trained
    first = train()
    registry.set_production(int(first.version), {"image": "crop-disease:v1"})
    second = train()

    report, info = run_qa_agent(second, dataset, storage, registry, run_id="run2")

    assert "accuracy_delta_vs_prod" in report.metrics
    assert "expected_calibration_error_delta_vs_prod" in report.metrics
    assert info["baseline_version"] == int(first.version)


def test_production_with_other_classes_is_not_compared(storage, trained):
    registry, dataset, train = trained
    first = train()
    registry.set_production(int(first.version), {"image": "crop-disease:v1"})
    key = f"crop-disease/v{first.version}/metadata.json"
    storage.put_json(REGISTRY, key, {**storage.get_json(REGISTRY, key), "classes": ["00_a", "01_b", "02_c"]})
    second = train()

    report, _ = run_qa_agent(second, dataset, storage, registry, run_id="run3")

    regression = _check(report, "regression")
    assert regression.skipped and regression.details["reason"] == "class lists differ"
    assert "accuracy_delta_vs_prod" not in report.metrics


def test_valid_llm_perturbations_are_used(storage, trained):
    registry, dataset, train = trained
    llm = FakeLLM({"brightness": 0.3, "noise_std": 5, "blur_radius": 0.5, "rotate_degrees": 10, "reason": "field"})

    _, info = run_qa_agent(train(), dataset, storage, registry, run_id="run4", llm=llm)

    assert info["config_decided_by"] == "llm"
    assert info["model_test_config"]["perturbations"]["brightness"] == 0.3
    assert info["model_test_config"]["perturbations"]["flip"] is True  # not proposed: default kept


def test_out_of_range_llm_perturbations_fall_back(storage, trained):
    registry, dataset, train = trained

    _, info = run_qa_agent(train(), dataset, storage, registry, run_id="run5", llm=FakeLLM({"brightness": 0.9}))

    assert info["config_decided_by"] == "rules"
    assert info["model_test_config"] == load_qa_config()["model_tests"] | {"sample_size": 256}


def test_project_gate_rules_only_use_metrics_qa_produces(storage, trained):
    """A rule on a metric QA never produces would silently pass (when_missing) or always reject."""
    registry, dataset, train = trained
    report, _ = run_qa_agent(train(), dataset, storage, registry, run_id="run6")
    for rule in load_rules("config/gate_rules.yaml").rules:
        assert rule.metric in report.metrics or rule.when_missing == "pass", rule.name
