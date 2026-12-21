import httpx

from agentops.shared.llm import LLM
from agentops.shared.runstore import RunStore


def make_llm(handler) -> LLM:
    return LLM(base_url="http://ollama", model="m", enabled=True, transport=httpx.MockTransport(handler))


def test_llm_returns_parsed_json():
    llm = make_llm(lambda request: httpx.Response(200, json={"message": {"content": '{"plan": "ok"}'}}))

    assert llm.ask_json("system", "prompt") == {"plan": "ok"}
    assert llm.calls == 1


def test_llm_returns_none_on_invalid_json():
    llm = make_llm(lambda request: httpx.Response(200, json={"message": {"content": "not json"}}))

    assert llm.ask_json("system", "prompt") is None


def test_llm_returns_none_when_server_is_down():
    def down(request):
        raise httpx.ConnectError("refused")

    assert make_llm(down).ask_json("system", "prompt") is None


def test_disabled_llm_never_calls_the_server():
    llm = LLM(base_url="http://ollama", model="m", enabled=False)

    assert llm.ask_json("system", "prompt") is None
    assert llm.calls == 0


def test_run_store_create_update_list(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    store.create("r1", mode="agentic", dataset_key="plantvillage/batch_1.tar")
    store.update("r1", status="waiting_approval", state={"events": [1, 2]})
    store.create("r2", mode="classic", dataset_key="plantvillage/batch_2.tar")

    run = store.get("r1")
    assert run["status"] == "waiting_approval"
    assert run["state"] == {"events": [1, 2]}
    assert [r["run_id"] for r in store.list()] == ["r2", "r1"]
    assert store.get("missing") is None
