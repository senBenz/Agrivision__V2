"""Web interface: follow runs, read each agent's decisions, approve or reject before production.

Server-rendered HTML (Jinja2), one stylesheet, no JavaScript framework.
"""

import threading
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agentops.shared.registry import ModelRegistry
from agentops.shared.storage import RAW, REPORTS, ObjectNotFound

HERE = Path(__file__).resolve().parent
STAGES = [("data", "Data"), ("training", "Training"), ("qa", "QA"), ("gate", "Quality gate"),
          ("human", "Approval"), ("release", "Release")]
STATUS_LABELS = {
    "running": "Running", "waiting_approval": "Waiting for approval", "rejected": "Rejected",
    "deployed": "Deployed", "rolled_back": "Rolled back", "failed": "Failed", "completed": "Completed",
}


def stage_states(run: dict) -> list[dict]:
    """State of each pipeline stage for the track at the top of a run page."""
    events = {event["agent"]: event for event in run["state"].get("events", [])}
    gate = run["state"].get("gate", {})
    status = run["status"]
    stages = []
    for key, label in STAGES:
        event = events.get(key)
        if event:
            state = "ok" if event["level"] == "ok" else "bad"
            if key == "gate":
                state = {"rejected": "bad", "high_risk": "warn"}.get(gate.get("decision"), "ok")
            if key == "release" and status == "rolled_back":
                state = "bad"
        elif key == "human" and status == "waiting_approval":
            state = "current"
        elif status == "running" and not any(s["state"] == "current" for s in stages):
            state = "current"
        else:
            state = "todo"
        stages.append({"key": key, "label": label, "state": state, "event": event})
    return stages


def create_app(pipeline, storage, run_in_background: bool = True) -> FastAPI:
    app = FastAPI(title="AgentOps")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["status_label"] = lambda status: STATUS_LABELS.get(status, status)
    labels = dict(STAGES) | {"human": "Human"}
    templates.env.globals["agent_label"] = lambda agent: labels.get(agent, agent.capitalize())
    runstore = pipeline.deps.runstore

    def in_background(action):
        if run_in_background:
            threading.Thread(target=action, daemon=True).start()
        else:
            action()

    def get_run(run_id: str) -> dict:
        run = runstore.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"No run with id {run_id}.")
        return run

    @app.get("/", response_class=HTMLResponse)
    def runs_page(request: Request):
        datasets = [key for key in storage.list_keys(RAW) if key.endswith(".tar")]
        return templates.TemplateResponse(request, "runs.html", {"runs": runstore.list(), "datasets": datasets})

    @app.post("/runs")
    def start_run(raw_key: str = Form(...), mode: str = Form("agentic")):
        if not storage.exists(RAW, raw_key):
            raise HTTPException(status_code=400, detail=f"No dataset {raw_key} in the raw bucket.")
        if mode not in ("agentic", "classic"):
            raise HTTPException(status_code=400, detail="Mode must be agentic or classic.")
        run_id = pipeline.create(raw_key, mode=mode)
        in_background(lambda: pipeline.execute(run_id))
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(request: Request, run_id: str):
        run = get_run(run_id)
        return templates.TemplateResponse(request, "run.html", {
            "run": run, "state": run["state"], "stages": stage_states(run),
            "has_drift_report": storage.exists(REPORTS, f"qa/{run_id}-drift.html"),
        })

    @app.post("/runs/{run_id}/decision")
    def decide(run_id: str, decision: str = Form(...), by: str = Form(""), comment: str = Form("")):
        run = get_run(run_id)
        if not by.strip():
            raise HTTPException(status_code=400, detail="Enter your name to approve or reject.")
        if run["status"] != "waiting_approval":
            raise HTTPException(status_code=409, detail=f"This run is not waiting for approval "
                                                        f"(status: {STATUS_LABELS.get(run['status'])}).")
        if decision not in ("approve", "reject"):
            raise HTTPException(status_code=400, detail="Decision must be approve or reject.")
        in_background(lambda: pipeline.decide(run_id, approved=decision == "approve", by=by, comment=comment))
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.get("/runs/{run_id}/drift", response_class=HTMLResponse)
    def drift_report(run_id: str):
        try:
            return HTMLResponse(storage.get_bytes(REPORTS, f"qa/{run_id}-drift.html").decode())
        except ObjectNotFound:
            raise HTTPException(status_code=404, detail="No drift report for this run.")

    @app.get("/models", response_class=HTMLResponse)
    def models_page(request: Request):
        registry = ModelRegistry(storage, pipeline.deps.model_name)
        production = registry.production()
        versions = [registry.metadata(v) for v in reversed(registry.list_versions())]
        return templates.TemplateResponse(request, "models.html",
                                          {"versions": versions, "production": production})

    @app.exception_handler(HTTPException)
    def error_page(request: Request, error: HTTPException):
        return templates.TemplateResponse(request, "error.html", {"error": error},
                                          status_code=error.status_code)

    return app


def _default_app() -> FastAPI:
    from agentops.shared.storage import storage_for
    from agentops.wiring import build_pipeline

    return create_app(build_pipeline(), storage_for("ui"))


def __getattr__(name: str):  # `uvicorn agentops.ui.app:app` builds the real app lazily
    if name == "app":
        return _default_app()
    raise AttributeError(name)
