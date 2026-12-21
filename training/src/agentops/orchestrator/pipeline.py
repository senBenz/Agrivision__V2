"""The pipeline: Data -> Training -> QA -> Quality gate -> human approval -> Release.

The same step functions run in two orchestrations, so the comparison measures only
the orchestration:
    agentic  LangGraph state graph, SQLite checkpoints, human approval with interrupt(),
             agents consult the LLM for their decisions (validated, rule fallback)
    classic  a plain sequential script, fixed rules, no LLM

Any step failure stops the run (status "failed") and sends a notification.
"""

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict
import operator
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from loguru import logger as log

from agentops.agents.data.agent import run_data_agent
from agentops.agents.qa.agent import run_qa_agent
from agentops.agents.release.agent import run_release_agent
from agentops.agents.training.agent import run_training_agent
from agentops.gate.engine import evaluate, load_rules
from agentops.shared.contracts import DatasetRef, Decision, ModelRef, QAReport
from agentops.shared.registry import ModelRegistry
from agentops.shared.runstore import RunStore
from agentops.shared.storage import REPORTS

MODES = ("agentic", "classic")


@dataclass
class Deps:
    storage: Callable[[str], Any]          # agent name -> that agent's storage handle
    llm: Any                               # LLM client or None
    deployer: Any                          # release only
    runstore: RunStore
    rules_path: Path
    checkpoint_path: Path
    model_name: str = "crop-disease"
    author: str = ""
    training_config: Any = None            # base ModelConfig for the Training agent (None: its default)
    notify: Callable[[str, str, str], None] = field(default=lambda run_id, level, message: None)
    image_registry: str = "localhost:5000"


class State(TypedDict, total=False):
    run_id: str
    mode: str
    raw_key: str
    dataset: dict
    data_report: dict
    model: dict
    training_report: dict
    qa_report: dict
    qa_info: dict
    gate: dict
    approval: dict
    release: dict
    status: str
    error: str
    stats: dict
    events: Annotated[list, operator.add]


# ---------------------------------------------------------------- steps (shared by both modes)

class Steps:
    def __init__(self, deps: Deps):
        self.deps = deps

    def _llm(self, state: State):
        return self.deps.llm if state["mode"] == "agentic" else None

    def _registry(self, agent: str) -> ModelRegistry:
        return ModelRegistry(self.deps.storage(agent), self.deps.model_name)

    def data(self, state: State) -> dict:
        ref, report = run_data_agent(state["raw_key"], self.deps.storage("data"), self._llm(state),
                                     author=self.deps.author)
        message = (f"{report['images_after']} of {report['images_before']} images kept, {len(report['classes'])} classes, "
                   f"dataset {ref.version}, cleaning plan by {report['plan_decided_by']}")
        return {"dataset": ref.model_dump(), "data_report": report, "_message": message}

    def training(self, state: State) -> dict:
        dataset = DatasetRef.model_validate(state["dataset"])
        model_ref, report = run_training_agent(dataset, self.deps.storage("training"), self._registry("training"),
                                               self._llm(state), author=self.deps.author,
                                               config=self.deps.training_config)
        message = (f"{report['config']['backbone'].replace('_', ' ')} v{report['version']}, accuracy "
                   f"{report['metrics']['accuracy']:.3f}, macro F1 {report['metrics']['f1']:.3f}, "
                   f"chosen by {report['config_decided_by']}")
        return {"model": model_ref.model_dump(), "training_report": report, "_message": message}

    def qa(self, state: State) -> dict:
        report, info = run_qa_agent(ModelRef.model_validate(state["model"]),
                                    DatasetRef.model_validate(state["dataset"]),
                                    self.deps.storage("qa"), self._registry("qa"),
                                    run_id=state["run_id"], llm=self._llm(state))
        failed = [check.name for check in report.checks if not check.passed]
        message = f"failed checks: {', '.join(failed)}" if failed else "all checks passed"
        return {"qa_report": report.model_dump(mode="json"), "qa_info": info, "_message": message}

    def gate(self, state: State) -> dict:
        report = QAReport.model_validate(state["qa_report"])
        decision = evaluate(report.metrics, load_rules(self.deps.rules_path))
        self.deps.storage("gate").put_json(REPORTS, f"gate/{state['run_id']}.json", decision.model_dump(mode="json"))
        failed = [r.name for r in decision.results if not r.passed]
        if decision.decision is Decision.REJECTED:
            status = "rejected"
            self.deps.notify(state["run_id"], "rejected", f"quality gate rejected the model: {', '.join(failed)}")
        else:
            status = "waiting_approval"
            self.deps.notify(state["run_id"], "approval",
                             f"model waiting for human approval ({decision.decision.value})")
        message = decision.decision.value.replace("_", " ") + (f", failed: {', '.join(failed)}" if failed else "")
        return {"gate": decision.model_dump(mode="json"), "status": status, "_message": message}

    def release(self, state: State) -> dict:
        sample = state["qa_info"]["sample"]  # release has no access to datasets: QA passes a few rows
        report = run_release_agent(ModelRef.model_validate(state["model"]), state.get("approval"),
                                   self.deps.storage("release"), self._registry("release"), self.deps.deployer,
                                   run_id=state["run_id"], sample=sample, llm=self._llm(state),
                                   image_registry=self.deps.image_registry)
        status = "deployed" if report["outcome"] == "deployed" else "rolled_back"
        if status == "rolled_back":
            self.deps.notify(state["run_id"], "error", f"release rolled back: {report.get('error')}")
        return {"release": report, "status": status, "_message": f"{report['outcome']}: {report['image']}"}


# ---------------------------------------------------------------- the pipeline

class Pipeline:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.steps = Steps(deps)
        connection = sqlite3.connect(deps.checkpoint_path, check_same_thread=False)
        self.graph = self._build_graph().compile(checkpointer=SqliteSaver(connection))

    # -- bookkeeping shared by both modes
    def _run_step(self, agent: str, step: Callable[[State], dict], state: State) -> dict:
        start = time.perf_counter()
        try:
            update = step(state)
            message = update.pop("_message", "done")
            level = "ok"
        except Exception as error:  # any agent failure stops the pipeline
            log.exception(f"{agent} agent failed")
            message = f"{agent} agent failed: {error}"
            update, level = {"status": "failed", "error": message}, "error"
            self.deps.notify(state["run_id"], "error", message)
        update["events"] = [{"agent": agent, "level": level, "message": message,
                             "seconds": round(time.perf_counter() - start, 2),
                             "at": datetime.now(UTC).isoformat()}]
        merged = {**state, **update, "events": state.get("events", []) + update["events"]}
        self.deps.runstore.update(state["run_id"], status=merged.get("status", "running"), state=merged)
        return update

    # -- agentic: LangGraph
    def _build_graph(self) -> StateGraph:
        graph = StateGraph(State)
        for agent in ("data", "training", "qa", "gate", "release"):
            step = getattr(self.steps, agent)
            graph.add_node(agent, lambda state, agent=agent, step=step: self._run_step(agent, step, state))
        graph.add_node("human_approval", self._approval_node)

        def stop_if_failed(next_node: str):
            return lambda state: END if state.get("status") == "failed" else next_node

        graph.add_edge(START, "data")
        graph.add_conditional_edges("data", stop_if_failed("training"))
        graph.add_conditional_edges("training", stop_if_failed("qa"))
        graph.add_conditional_edges("qa", stop_if_failed("gate"))
        graph.add_conditional_edges("gate", lambda s: "human_approval" if s.get("status") == "waiting_approval" else END)
        graph.add_conditional_edges("human_approval", lambda s: "release" if s["approval"]["approved"] else END)
        graph.add_edge("release", END)
        return graph

    def _approval_node(self, state: State) -> dict:
        answer = interrupt({"run_id": state["run_id"], "gate": state["gate"]["decision"]})  # pauses here
        return self._record_decision(state, answer)

    def _record_decision(self, state: State, answer: dict) -> dict:
        approval = {"approved": bool(answer["approved"]), "by": answer["by"], "comment": answer.get("comment", ""),
                    "at": datetime.now(UTC).isoformat()}
        verb = "approved" if approval["approved"] else "rejected"
        event = {"agent": "human", "level": "ok" if approval["approved"] else "error",
                 "message": f"{verb} by {approval['by']}" + (f": {approval['comment']}" if approval["comment"] else ""),
                 "seconds": 0.0, "at": approval["at"]}
        status = "running" if approval["approved"] else "rejected"
        merged = {**state, "approval": approval, "status": status, "events": state.get("events", []) + [event]}
        self.deps.runstore.update(state["run_id"], status=status, state=merged)
        return {"approval": approval, "status": status, "events": [event]}

    # -- classic: plain script
    def _classic(self, state: State, steps: list[str]) -> State:
        for agent in steps:
            update = self._run_step(agent, getattr(self.steps, agent), state)
            state = {**state, **update, "events": state.get("events", []) + update["events"]}
            if state.get("status") in ("failed", "rejected", "waiting_approval"):
                break
        return state

    # -- public API (CLI, UI, CI)
    def start(self, raw_key: str, mode: str = "agentic") -> str:
        """Create a run and execute it until the gate / human approval. Returns the run id."""
        run_id = self.create(raw_key, mode)
        self.execute(run_id)
        return run_id

    def create(self, raw_key: str, mode: str = "agentic") -> str:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.deps.runstore.create(run_id, mode=mode, dataset_key=raw_key)
        return run_id

    def execute(self, run_id: str) -> None:
        run = self.deps.runstore.get(run_id)
        state: State = {"run_id": run_id, "mode": run["mode"], "raw_key": run["dataset_key"],
                        "status": "running", "events": []}

        def go():
            if run["mode"] == "agentic":
                self.graph.invoke(state, {"configurable": {"thread_id": run_id}})
            else:
                self._classic(state, ["data", "training", "qa", "gate"])
        self._timed(run_id, run["mode"], go)

    def decide(self, run_id: str, approved: bool, by: str, comment: str = "") -> None:
        run = self.deps.runstore.get(run_id)
        if run is None:
            raise ValueError(f"unknown run {run_id}")
        if run["status"] != "waiting_approval":
            raise ValueError(f"run {run_id} is not waiting for approval (status: {run['status']})")
        if not by.strip():
            raise ValueError("an approval needs the approver's name")
        answer = {"approved": approved, "by": by.strip(), "comment": comment.strip()}

        def resume():
            if run["mode"] == "agentic":
                self.graph.invoke(Command(resume=answer), {"configurable": {"thread_id": run_id}})
            else:
                state = run["state"]
                update = self._record_decision(state, answer)
                state = {**state, **update, "events": state["events"] + update["events"]}
                if approved:
                    self._classic(state, ["release"])
        self._timed(run_id, run["mode"], resume)

    def _timed(self, run_id: str, mode: str, action: Callable[[], None]) -> None:
        """Run an action and add its duration and LLM usage to the run's stats."""
        llm = self.deps.llm if mode == "agentic" else None
        asked, seconds = (llm.asked, llm.seconds) if llm else (0, 0.0)
        # read the stats before: the graph writes its own state (without stats) while it runs
        stats = dict(self.deps.runstore.get(run_id)["state"].get("stats", {}))
        start = time.perf_counter()
        action()
        run = self.deps.runstore.get(run_id)
        stats["seconds"] = round(stats.get("seconds", 0.0) + time.perf_counter() - start, 2)
        stats["llm_prompts"] = stats.get("llm_prompts", 0) + ((llm.asked - asked) if llm else 0)
        stats["llm_seconds"] = round(stats.get("llm_seconds", 0.0) + ((llm.seconds - seconds) if llm else 0.0), 2)
        self.deps.runstore.update(run_id, state={**run["state"], "stats": stats})
