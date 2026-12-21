import pytest
from fastapi.testclient import TestClient

from agentops.ui.app import create_app
from tests.orchestrator.test_pipeline import GOOD, PERMISSIVE, STRICT, make_pipeline  # noqa: F401  (fixture)


@pytest.fixture
def client_for(make_pipeline, storage):
    def build(rules=PERMISSIVE):
        pipeline, deps, _ = make_pipeline(rules=rules)
        app = create_app(pipeline, storage, run_in_background=False)
        return TestClient(app), pipeline, deps
    return build


def test_runs_page_lists_datasets_and_runs(client_for):
    client, pipeline, _ = client_for()
    run_id = pipeline.start(GOOD, mode="classic")

    page = client.get("/")

    assert page.status_code == 200
    assert GOOD in page.text      # dataset choice in the start form
    assert "platform_fingerprints" not in page.text  # not a batch
    assert run_id in page.text                # run listed


def test_start_run_redirects_to_its_page(client_for):
    client, _, deps = client_for()

    response = client.post("/runs", data={"raw_key": GOOD, "mode": "agentic"}, follow_redirects=False)

    assert response.status_code == 303
    run_id = response.headers["location"].rsplit("/", 1)[-1]
    assert deps.runstore.get(run_id)["status"] == "waiting_approval"


def test_waiting_run_shows_approval_form_and_can_be_approved(client_for):
    client, pipeline, deps = client_for()
    run_id = pipeline.start(GOOD, mode="agentic")

    page = client.get(f"/runs/{run_id}")
    assert "Approve and deploy" in page.text
    assert "perfectly_calibrated" in page.text  # gate rules table

    response = client.post(f"/runs/{run_id}/decision",
                           data={"decision": "approve", "by": "saad", "comment": "ok"}, follow_redirects=False)

    assert response.status_code == 303
    assert deps.runstore.get(run_id)["status"] == "deployed"
    assert "Approve and deploy" not in client.get(f"/runs/{run_id}").text


def test_decision_needs_a_name(client_for):
    client, pipeline, deps = client_for()
    run_id = pipeline.start(GOOD, mode="classic")

    response = client.post(f"/runs/{run_id}/decision", data={"decision": "approve", "by": " "})

    assert response.status_code == 400
    assert deps.runstore.get(run_id)["status"] == "waiting_approval"


def test_decision_on_a_run_not_waiting_is_refused(client_for):
    client, pipeline, _ = client_for(rules=STRICT)
    run_id = pipeline.start(GOOD, mode="classic")  # rejected by the gate

    response = client.post(f"/runs/{run_id}/decision", data={"decision": "approve", "by": "saad"})

    assert response.status_code == 409
    assert "not waiting" in response.text


def test_unknown_run_is_404(client_for):
    client, _, _ = client_for()

    assert client.get("/runs/nope").status_code == 404


def test_models_page_shows_production_version(client_for):
    client, pipeline, _ = client_for()
    run_id = pipeline.start(GOOD, mode="classic")
    pipeline.decide(run_id, approved=True, by="saad")

    page = client.get("/models")

    assert "v1" in page.text and "In production" in page.text
    assert "Macro F1" in page.text and "Worst class recall" in page.text and "ROC AUC" not in page.text
    assert "simple cnn" in page.text  # the backbone


def test_run_page_shows_the_weakest_classes(client_for):
    client, pipeline, _ = client_for()
    run_id = pipeline.start(GOOD, mode="classic")

    page = client.get(f"/runs/{run_id}")

    assert "Weakest classes" in page.text and "class_" in page.text
