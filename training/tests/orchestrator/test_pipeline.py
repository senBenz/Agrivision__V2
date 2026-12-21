import pytest
import yaml

from agentops.orchestrator.pipeline import Deps, Pipeline
from agentops.shared.registry import ModelRegistry
from agentops.shared.runstore import RunStore
from agentops.shared.storage import RAW
from tests.conftest import FakeLLM, make_raw
from tests.release.test_release_agent import FakeDeployer

PERMISSIVE = {"version": 1, "rules": [
    {"name": "min_accuracy", "metric": "accuracy", "op": ">=", "value": 0.5, "severity": "block"},
    {"name": "fair", "metric": "demographic_parity_diff", "op": "<=", "value": 0.01, "severity": "review"},
]}
STRICT = {"version": 1, "rules": [
    {"name": "impossible", "metric": "accuracy", "op": ">=", "value": 1.01, "severity": "block"},
]}


@pytest.fixture
def make_pipeline(storage, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    storage.put_bytes(RAW, "adult/good.csv", make_raw(2000).to_csv(index=False).encode())
    storage.put_bytes(RAW, "adult/broken.csv", make_raw(2000).drop(columns=["age"]).to_csv(index=False).encode())

    def build(rules=PERMISSIVE, llm=None, deployer=None):
        rules_path = tmp_path / "rules.yaml"
        rules_path.write_text(yaml.safe_dump(rules))
        notifications = []
        deps = Deps(storage=lambda agent: storage, llm=llm, deployer=deployer or FakeDeployer(),
                    runstore=RunStore(tmp_path / "runs.db"), rules_path=rules_path,
                    checkpoint_path=tmp_path / "checkpoints.db", model_name="adult-income", author="saad",
                    notify=lambda run_id, level, message: notifications.append((run_id, level, message)))
        return Pipeline(deps), deps, notifications

    return build


@pytest.mark.parametrize("mode", ["agentic", "classic"])
def test_run_waits_for_human_then_deploys(make_pipeline, storage, mode):
    pipeline, deps, notifications = make_pipeline()

    run_id = pipeline.start("adult/good.csv", mode=mode)

    run = deps.runstore.get(run_id)
    assert run["status"] == "waiting_approval"
    assert [e["agent"] for e in run["state"]["events"]] == ["data", "training", "qa", "gate"]
    assert any(level == "approval" for _, level, _ in notifications)
    assert ModelRegistry(storage, "adult-income").production() is None  # nothing deployed yet

    pipeline.decide(run_id, approved=True, by="saad", comment="looks good")

    run = deps.runstore.get(run_id)
    assert run["status"] == "deployed"
    assert run["state"]["approval"]["by"] == "saad"
    assert run["state"]["events"][-1]["agent"] == "release"
    assert ModelRegistry(storage, "adult-income").production()["version"] == 1


@pytest.mark.parametrize("mode", ["agentic", "classic"])
def test_human_rejection_stops_the_run(make_pipeline, mode):
    pipeline, deps, _ = make_pipeline()
    deployer = deps.deployer
    run_id = pipeline.start("adult/good.csv", mode=mode)

    pipeline.decide(run_id, approved=False, by="saad", comment="not convinced")

    assert deps.runstore.get(run_id)["status"] == "rejected"
    assert deployer.calls == []


@pytest.mark.parametrize("mode", ["agentic", "classic"])
def test_gate_rejection_never_reaches_a_human(make_pipeline, mode):
    pipeline, deps, notifications = make_pipeline(rules=STRICT)

    run_id = pipeline.start("adult/good.csv", mode=mode)

    run = deps.runstore.get(run_id)
    assert run["status"] == "rejected"
    assert run["state"]["gate"]["decision"] == "rejected"
    with pytest.raises(ValueError, match="not waiting"):
        pipeline.decide(run_id, approved=True, by="saad")


@pytest.mark.parametrize("mode", ["agentic", "classic"])
def test_agent_failure_stops_pipeline_and_notifies(make_pipeline, mode):
    pipeline, deps, notifications = make_pipeline()

    run_id = pipeline.start("adult/broken.csv", mode=mode)

    run = deps.runstore.get(run_id)
    assert run["status"] == "failed"
    assert "age" in run["state"]["error"]
    assert [e["agent"] for e in run["state"]["events"]] == ["data"]
    assert (run_id, "error", run["state"]["error"]) in notifications


def test_classic_mode_never_calls_the_llm(make_pipeline):
    llm = FakeLLM()
    pipeline, deps, _ = make_pipeline(llm=llm)

    pipeline.start("adult/good.csv", mode="classic")

    assert llm.prompts == []


def test_agentic_mode_consults_the_llm(make_pipeline):
    llm = FakeLLM()  # no answers: every call falls back to rules, but the agent asked
    pipeline, deps, _ = make_pipeline(llm=llm)

    run_id = pipeline.start("adult/good.csv", mode="agentic")

    assert len(llm.prompts) >= 3  # data plan, training config, QA test plan (+ summary)
    assert deps.runstore.get(run_id)["state"]["stats"]["llm_prompts"] >= 3

    pipeline.decide(run_id, approved=True, by="saad")  # resuming must add to the stats, not reset them

    assert deps.runstore.get(run_id)["state"]["stats"]["llm_prompts"] == len(llm.prompts)
