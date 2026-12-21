"""Release agent: approved model -> image -> canary -> smoke test -> promote or roll back -> report.

Tools: read `registry`, update the production pointer, write `reports`, and the cluster
(through a Deployer). It refuses to run without a recorded human approval.
"""

import json
import re
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger as log

from agentops.shared.contracts import ModelRef
from agentops.shared.model_io import MODEL_FILENAME
from agentops.shared.storage import REPORTS

SERVING_DIR = Path(__file__).resolve().parents[2] / "serving"
MAX_CANARY_LATENCY_MS = 500.0

NOTES_PROMPT = """You are the Release agent of an MLOps pipeline. Write release notes (3 sentences
maximum) for this deployment, for the team. Use only the facts given. Answer ONLY with JSON:
{"notes": "..."}"""


class ApprovalRequired(PermissionError):
    """Raised when the release agent is called without a human approval."""


def _check_approval(approval: dict | None) -> None:
    if not approval or approval.get("approved") is not True or not str(approval.get("by", "")).strip():
        raise ApprovalRequired("deployment needs an explicit human approval (approved=True and a name)")


def _build_context(registry, version: int) -> Path:
    folder = Path(tempfile.mkdtemp(prefix="agentops-build-"))
    metadata = registry.metadata(version)
    (folder / MODEL_FILENAME).write_bytes(registry.model_bytes(version))
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    shutil.copy(SERVING_DIR / "app.py", folder / "app.py")
    # the image runs the TensorFlow version the model was trained with
    dockerfile = (SERVING_DIR / "Dockerfile").read_text()
    tf_version = metadata.get("tensorflow_version")
    if tf_version:
        dockerfile = re.sub(r"^ARG TF_VERSION=.*$", f"ARG TF_VERSION={tf_version}", dockerfile, flags=re.MULTILINE)
    (folder / "Dockerfile").write_text(dockerfile)
    return folder


def _markdown(report: dict) -> str:
    lines = [
        "# Release report",
        "",
        f"- Model: {report['model_name']} v{report['version']}",
        f"- Image: `{report['image']}`",
        f"- Outcome: **{report['outcome']}**",
        f"- Approved by: {report['approved_by']} ({report['approval_comment'] or 'no comment'})",
        f"- Started: {report['started_at']}",
        "",
        "| Step | Result | Seconds |",
        "|---|---|---|",
    ]
    lines += [f"| {s['step']} | {s['result']} | {s['seconds']:.1f} |" for s in report["steps"]]
    if report.get("notes"):
        lines += ["", report["notes"]]
    return "\n".join(lines) + "\n"


def run_release_agent(model_ref: ModelRef, approval: dict | None, storage, registry, deployer,
                      run_id: str, sample: list[str], llm=None, image_registry: str = "localhost:5000") -> dict:
    _check_approval(approval)
    version = int(model_ref.version)
    image = f"{image_registry}/{registry.model_name}:v{version}"
    report = {
        "run_id": run_id, "model_name": registry.model_name, "version": version, "image": image,
        "approved_by": approval["by"], "approval_comment": approval.get("comment", ""),
        "started_at": datetime.now(UTC).isoformat(), "steps": [], "outcome": "failed",
    }

    def step(name: str, action):
        start = time.perf_counter()
        try:
            result = action()
            report["steps"].append({"step": name, "result": "ok", "seconds": time.perf_counter() - start})
            return result
        except Exception as error:
            report["steps"].append({"step": name, "result": f"error: {error}", "seconds": time.perf_counter() - start})
            raise

    build_dir = _build_context(registry, version)
    try:
        step("build and push image", lambda: deployer.build_and_push(build_dir, image))
        try:
            step("deploy canary (1 of 4 pods)", lambda: deployer.deploy_canary(image))
            smoke = step("smoke test canary", lambda: deployer.smoke_test_canary(sample))
            report["smoke_test"] = smoke
            healthy = (smoke.get("healthy") and len(smoke.get("predictions", [])) == len(sample)
                       and smoke.get("latency_ms", float("inf")) <= MAX_CANARY_LATENCY_MS)
            if not healthy:
                raise RuntimeError(f"canary unhealthy: {smoke}")
            step("promote to stable (rolling update)", lambda: deployer.promote(image))
            report["outcome"] = "deployed"
        except Exception as error:
            log.warning(f"Release agent: rolling back ({error})")
            report["outcome"] = "rolled_back"
            report["error"] = str(error)
        finally:
            step("remove canary", deployer.remove_canary)
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)

    if report["outcome"] == "deployed":
        registry.set_production(version, {"image": image, "approved_by": approval["by"],
                                          "approved_at": approval.get("at"), "release_run_id": run_id})
    if llm is not None:
        answer = llm.ask_json(NOTES_PROMPT, json.dumps({k: report[k] for k in ("version", "image", "outcome", "steps")}))
        if answer and isinstance(answer.get("notes"), str):
            report["notes"] = answer["notes"].strip()

    report["finished_at"] = datetime.now(UTC).isoformat()
    storage.put_json(REPORTS, f"release/{run_id}.json", report)
    storage.put_bytes(REPORTS, f"release/{run_id}.md", _markdown(report).encode())
    return report
