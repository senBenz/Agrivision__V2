"""QA agent: candidate image model + versioned dataset -> QAReport for the quality gate.

Tools: read `datasets` and `registry`, write `reports`. It never promotes or deploys.
The checks are plain functions (agentops.agents.qa.checks); the LLM only proposes how strong
the field-condition perturbations should be (within fixed limits) and writes the summary.
"""

import base64
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger as log
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentops.agents.data.images import image_stats, load_for_model, read_archive, read_archive_names
from agentops.agents.qa.checks.classification import multiclass_metrics
from agentops.agents.qa.checks.drift import check_drift
from agentops.agents.qa.checks.model_tests import run_model_tests
from agentops.agents.qa.checks.regression import compare_with_baseline
from agentops.shared.contracts import CheckResult, DatasetRef, ModelRef, QAReport, TaskType
from agentops.shared.storage import DATASETS, REPORTS

CONFIG_PATH = Path(__file__).resolve().parents[4] / "config" / "qa_config.yaml"
SEED = 42
PREDICT_BATCH = 256   # images decoded and predicted at a time (a whole test split does not fit in memory)
SMOKE_SAMPLES = 5     # test images handed to the release agent's smoke test

PLAN_PROMPT = """You are the QA agent of an MLOps pipeline. The model diagnoses crop diseases from
leaf photos taken by farmers in the field. Choose how strong the robustness tests should be, from
field conditions: darker light, sensor noise, slight blur, phone held at an angle.
Limits: brightness 0..0.4 (share darker), noise_std 0..20 (pixel units), blur_radius 0..2 (pixels),
rotate_degrees 0..30. Answer ONLY with JSON:
{"brightness": <float>, "noise_std": <float>, "blur_radius": <float>, "rotate_degrees": <float>,
 "reason": "<one sentence>"}"""

SUMMARY_PROMPT = """You are the QA agent of an MLOps pipeline. Write a short factual summary
(3 sentences maximum) of this QA report for the person who will approve or reject the model.
Mention failed checks and the weakest classes first. Do not invent numbers. Answer ONLY with JSON:
{"summary": "..."}"""


def load_qa_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


class PerturbationPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brightness: float = Field(ge=0, le=0.4)
    noise_std: float = Field(ge=0, le=20)
    blur_radius: float = Field(ge=0, le=2)
    rotate_degrees: float = Field(ge=0, le=30)


def _model_test_config(defaults: dict, llm, context: dict) -> tuple[dict, str]:
    if llm is not None:
        answer = llm.ask_json(PLAN_PROMPT, json.dumps(context))
        if answer is not None:
            try:
                plan = PerturbationPlan.model_validate(answer)
                return {**defaults, "perturbations": {**defaults.get("perturbations", {}),
                                                      **plan.model_dump()}}, "llm"
            except ValidationError as error:
                log.warning(f"QA agent: LLM perturbations rejected ({error.error_count()} errors), using qa_config.yaml")
    return dict(defaults), "rules"


def _summary(report: QAReport, worst: list[dict], llm) -> str:
    failed = [check.name for check in report.checks if not check.passed]
    skipped = [check.name for check in report.checks if check.skipped]
    if llm is not None:
        facts = {"metrics": report.metrics, "failed_checks": failed, "skipped_checks": skipped, "worst_classes": worst}
        answer = llm.ask_json(SUMMARY_PROMPT, json.dumps(facts))
        if answer and isinstance(answer.get("summary"), str) and answer["summary"].strip():
            return answer["summary"].strip()
    status = f"Failed checks: {', '.join(failed)}." if failed else "All QA checks passed."
    weakest = ", ".join(f"{w['class']} {w['recall']:.2f}" for w in worst)
    return (f"{status} Accuracy {report.metrics['accuracy']:.3f}, macro F1 {report.metrics['f1']:.3f}, "
            f"weakest classes (recall): {weakest}." + (f" Skipped: {', '.join(skipped)}." if skipped else ""))


class _ProbaModel:
    """What the behaviour suite expects: predict_proba(images)."""

    def __init__(self, model):
        self._model = model

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        return self._model.predict(images, batch_size=64, verbose=0)


def _predict(model, images: list[bytes], size: int) -> np.ndarray:
    chunks = [model.predict(np.stack([load_for_model(data, size) for data in images[start:start + PREDICT_BATCH]]),
                            verbose=0)
              for start in range(0, len(images), PREDICT_BATCH)]
    return np.concatenate(chunks)


def _archive(storage, key: str, folder: Path) -> list[tuple[str, bytes]]:
    path = folder / key.replace("/", "_")
    storage.download_file(DATASETS, key, path)
    return [(class_folder, data) for class_folder, _, data in read_archive(path)]


def _sample_indices(count: int, size: int) -> set[int]:
    return set(np.random.default_rng(SEED).choice(count, min(size, count), replace=False).tolist())


def _stats_frame(images: list[bytes], size: int) -> pd.DataFrame:
    chosen = _sample_indices(len(images), size)
    return pd.DataFrame([image_stats(data) for i, data in enumerate(images) if i in chosen])


def _archive_stats_frame(storage, key: str, folder: Path, size: int) -> pd.DataFrame:
    """Same as _stats_frame, reading only the sampled images (a training split does not fit in memory)."""
    path = folder / key.replace("/", "_")
    storage.download_file(DATASETS, key, path)
    chosen = _sample_indices(sum(1 for _ in read_archive_names(path)), size)
    return pd.DataFrame([image_stats(data) for i, (_, _, data) in enumerate(read_archive(path)) if i in chosen])


def run_qa_agent(model_ref: ModelRef, dataset: DatasetRef, storage, registry, run_id: str,
                 llm=None, config: dict | None = None) -> tuple[QAReport, dict]:
    config = config or load_qa_config()
    version = int(model_ref.version)
    meta = registry.metadata(version)
    classes, size = meta["classes"], meta["image_size"]
    model = registry.load_model(version)

    with tempfile.TemporaryDirectory(prefix="agentops-qa-") as tmp:
        test = [(folder, data) for folder, data in _archive(storage, dataset.key, Path(tmp)) if folder in classes]
        images = [data for _, data in test]
        y_true = np.array([classes.index(folder) for folder, _ in test])
        proba = _predict(model, images, size)
        metrics, details = multiclass_metrics(y_true, proba, classes)
        checks = [CheckResult(name="metrics", passed=True, details={**metrics, **details})]

        # non-regression: the production model on the SAME test images, if it knows the same classes
        production = registry.production()
        baseline_version, baseline_metrics, regression_check = None, None, None
        if production is not None and production["version"] != version:
            baseline_version = production["version"]
            baseline_meta = registry.metadata(baseline_version)
            if baseline_meta["classes"] != classes:
                regression_check = CheckResult(name="regression", passed=True, skipped=True,
                                               details={"reason": "class lists differ",
                                                        "baseline_version": baseline_version})
            else:
                baseline_proba = _predict(registry.load_model(baseline_version), images, baseline_meta["image_size"])
                baseline_metrics, _ = multiclass_metrics(y_true, baseline_proba, classes)
        if regression_check is None:
            regression_config = config.get("regression", {})
            deltas, regression_check = compare_with_baseline(metrics, baseline_metrics, **regression_config)
            if baseline_version is not None:
                regression_check.details["baseline_version"] = baseline_version
            metrics |= deltas
        checks.append(regression_check)

        # drift: image statistics of the data production was trained on (or this model's) vs the test images
        drift_config = dict(config.get("drift", {}))
        sample_size = drift_config.pop("sample_size", 2000)
        reference_key = (registry.metadata(production["version"])["dataset"]["reference_key"]
                         if production is not None else dataset.reference_key)
        reference = _archive_stats_frame(storage, reference_key, Path(tmp), sample_size)
        drift_metrics, drift_check, snapshot = check_drift(reference, _stats_frame(images, sample_size), **drift_config)
        drift_check.details["reference"] = f"{DATASETS}/{reference_key}"
        metrics |= drift_metrics
        checks.append(drift_check)

    # behaviour tests on a seeded sample of the test images
    defaults = config.get("model_tests", {})
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(len(images), min(defaults.get("sample_size", 256), len(images)), replace=False))
    context = {"classes": len(classes), "sample_images": len(sample), "defaults": defaults.get("perturbations", {})}
    test_config, decided_by = _model_test_config(defaults, llm, context)
    sample_images = np.stack([load_for_model(images[i], size) for i in sample])
    test_metrics, tests_check = run_model_tests(_ProbaModel(model), sample_images, y_true[sample],
                                                TaskType.CLASSIFICATION, qa_config=test_config)
    metrics |= test_metrics
    checks.append(tests_check)

    report = QAReport(model=model_ref, dataset=dataset, metrics=metrics, checks=checks)
    report.summary = _summary(report, details["worst_classes"], llm)

    storage.put_json(REPORTS, f"qa/{run_id}.json", report.model_dump(mode="json"))
    if snapshot is not None:
        storage.put_bytes(REPORTS, f"qa/{run_id}-drift.html", snapshot.get_html_str(as_iframe=False).encode())

    smoke = [base64.b64encode(images[i]).decode() for i in sample[:SMOKE_SAMPLES]]  # for the release smoke test
    info = {"config_decided_by": decided_by, "model_test_config": test_config, "sample": smoke,
            "baseline_version": baseline_version, "report_key": f"{REPORTS}/qa/{run_id}.json"}
    return report, info
