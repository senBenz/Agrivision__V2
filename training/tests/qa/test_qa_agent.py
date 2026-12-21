import pytest

from agentops.agents.data.agent import run_data_agent
from agentops.agents.qa.agent import load_qa_config, run_qa_agent
from agentops.agents.training.agent import run_training_agent
from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import RAW, REPORTS
from tests.conftest import FakeLLM, make_raw

CHECKS = {"metrics", "regression", "fairness", "drift", "model_tests"}


@pytest.fixture
def trained(storage, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    storage.put_bytes(RAW, "b1.csv", make_raw(2000, seed=0).to_csv(index=False).encode())
    dataset, _ = run_data_agent("b1.csv", storage)
    registry = ModelRegistry(storage, "adult-income")
    model, _ = run_training_agent(dataset, storage, registry)
    return dataset, model, registry


def test_first_model_report(storage, trained):
    dataset, model, registry = trained

    report, info = run_qa_agent(model, dataset, storage, registry, run_id="r1")

    assert {check.name for check in report.checks} == CHECKS
    assert "accuracy" in report.metrics and "pytest_failed" in report.metrics
    assert "accuracy_delta_vs_prod" not in report.metrics  # no production model yet
    assert "demographic_parity_increase_vs_prod" not in report.metrics
    regression = next(c for c in report.checks if c.name == "regression")
    assert regression.details == {"baseline": None}
    assert storage.exists(REPORTS, "qa/r1.json")
    assert storage.exists(REPORTS, "qa/r1-drift.html")
    assert info["config_decided_by"] == "rules"
    assert report.summary


def test_second_model_is_compared_with_production(storage, trained):
    dataset, model, registry = trained
    registry.set_production(int(model.version), {"image": "test"})
    storage.put_bytes(RAW, "b2.csv", make_raw(2000, seed=1).to_csv(index=False).encode())
    dataset2, _ = run_data_agent("b2.csv", storage)
    model2, _ = run_training_agent(dataset2, storage, registry)

    report, info = run_qa_agent(model2, dataset2, storage, registry, run_id="r2")

    assert "accuracy_delta_vs_prod" in report.metrics
    assert "demographic_parity_increase_vs_prod" in report.metrics  # fairness must not get worse
    assert info["baseline_version"] == int(model.version)


def test_valid_llm_test_plan_is_used(storage, trained):
    dataset, model, registry = trained
    llm = FakeLLM(
        {"invariant_features": ["sex", "fnlwgt"],
         "directional": [{"feature": "education-num", "expect": "increase"}], "reason": "domain knowledge"},
        {"summary": "Model is fine."},
    )

    report, info = run_qa_agent(model, dataset, storage, registry, run_id="r3", llm=llm)

    assert info["config_decided_by"] == "llm"
    assert info["model_test_config"]["invariant_features"] == ["sex", "fnlwgt"]
    assert report.summary == "Model is fine."


def test_llm_test_plan_with_unknown_column_falls_back(storage, trained):
    dataset, model, registry = trained
    llm = FakeLLM({"invariant_features": ["shoe_size"], "directional": []})

    _, info = run_qa_agent(model, dataset, storage, registry, run_id="r4", llm=llm)

    assert info["config_decided_by"] == "rules"
    assert info["model_test_config"]["invariant_features"] == load_qa_config()["model_tests"]["invariant_features"]
