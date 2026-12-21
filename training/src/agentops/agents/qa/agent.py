"""QA agent: candidate model + versioned dataset -> QAReport for the quality gate.

Tools: read `datasets` and `registry`, write `reports`. It never promotes or deploys.
The checks are plain functions (agentops.agents.qa.checks); the LLM only proposes
which behavioural tests to run and writes the human-readable summary.
"""

import json
from pathlib import Path

import yaml
from loguru import logger as log
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from agentops.agents.qa.checks.drift import check_drift
from agentops.agents.qa.checks.fairness import check_fairness
from agentops.agents.qa.checks.metrics import compute_metrics
from agentops.agents.qa.checks.model_tests import run_model_tests
from agentops.agents.qa.checks.regression import compare_with_baseline
from agentops.shared.contracts import CheckResult, DatasetRef, ModelRef, QAReport, TaskType
from agentops.shared.storage import DATASETS, REPORTS

CONFIG_PATH = Path(__file__).resolve().parents[4] / "config" / "qa_config.yaml"

PLAN_PROMPT = """You are the QA agent of an MLOps pipeline. The model predicts whether a person
earns more than $50K a year from census data. Propose behavioural tests from domain knowledge.
- invariant_features: columns that must NOT influence the prediction (protected attributes,
  technical columns such as sampling weights)
- directional: numeric columns where raising the value should "increase" or "decrease" the
  predicted chance of earning >50K
Answer ONLY with JSON: {"invariant_features": [...],
"directional": [{"feature": "<column>", "expect": "increase" | "decrease"}], "reason": "<one sentence>"}"""

SUMMARY_PROMPT = """You are the QA agent of an MLOps pipeline. Write a short factual summary
(3 sentences maximum) of this QA report for the person who will approve or reject the model.
Mention failed checks first. Do not invent numbers. Answer ONLY with JSON: {"summary": "..."}"""


def load_qa_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


class _DirectionalRule(BaseModel):
    feature: str
    expect: str

    @field_validator("expect")
    @classmethod
    def _known(cls, value: str) -> str:
        if value not in ("increase", "decrease"):
            raise ValueError("expect must be increase or decrease")
        return value


class TestPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    invariant_features: list[str]
    directional: list[_DirectionalRule] = []


def _model_test_config(defaults: dict, llm, columns: list[str], numeric: list[str],
                       features: list[str]) -> tuple[dict, str]:
    """Merge an LLM-proposed test plan into the defaults, if it only uses real columns."""
    if llm is not None:
        context = {"columns": columns, "numeric_columns": numeric, "columns_used_by_model": features}
        answer = llm.ask_json(PLAN_PROMPT, json.dumps(context))
        if answer is not None:
            try:
                plan = TestPlan.model_validate(answer)
                unknown = [c for c in plan.invariant_features if c not in columns]
                unknown += [r.feature for r in plan.directional if r.feature not in numeric]
                # a column the model uses cannot be invariant: that test would be meaningless
                unknown += [c for c in plan.invariant_features if c in features]
                if unknown:
                    raise ValueError(f"invalid columns in test plan: {unknown}")
                merged = {**defaults, "invariant_features": plan.invariant_features,
                          "directional": [rule.model_dump() for rule in plan.directional]}
                return merged, "llm"
            except (ValidationError, ValueError) as error:
                log.warning(f"QA agent: LLM test plan rejected ({error}), using qa_config.yaml")
    return dict(defaults), "rules"


def _summary(report: QAReport, llm) -> str:
    failed = [check.name for check in report.checks if not check.passed]
    skipped = [check.name for check in report.checks if check.skipped]
    if llm is not None:
        facts = {"metrics": report.metrics, "failed_checks": failed, "skipped_checks": skipped}
        answer = llm.ask_json(SUMMARY_PROMPT, json.dumps(facts))
        if answer and isinstance(answer.get("summary"), str) and answer["summary"].strip():
            return answer["summary"].strip()
    status = f"Failed checks: {', '.join(failed)}." if failed else "All QA checks passed."
    return (f"{status} Accuracy {report.metrics.get('accuracy', float('nan')):.3f}, "
            f"ROC AUC {report.metrics.get('roc_auc', float('nan')):.3f}."
            + (f" Skipped: {', '.join(skipped)}." if skipped else ""))


def run_qa_agent(model_ref: ModelRef, dataset: DatasetRef, storage, registry, run_id: str,
                 llm=None, config: dict | None = None) -> tuple[QAReport, dict]:
    config = config or load_qa_config()
    version = int(model_ref.version)
    model = registry.load_model(version)
    features = registry.metadata(version)["features"]

    test = storage.get_frame(DATASETS, dataset.key)
    target = dataset.target_column
    inputs = test.drop(columns=[target])  # all columns: invariance tests need sex, race, fnlwgt
    y_true = test[target]
    y_pred = model.predict(inputs[features])
    y_score = model.predict_proba(inputs[features])[:, 1]

    metrics = compute_metrics(y_true, y_pred, TaskType.CLASSIFICATION, y_score=y_score)
    checks = [CheckResult(name="metrics", passed=True, details=dict(metrics))]

    # non-regression: re-evaluate the production model on the SAME test set
    production = registry.production()
    baseline_version, baseline_metrics, baseline_pred = None, None, None
    if production is not None and production["version"] != version:
        baseline_version = production["version"]
        baseline_model = registry.load_model(baseline_version)
        baseline_features = registry.metadata(baseline_version)["features"]
        baseline_pred = baseline_model.predict(inputs[baseline_features])
        baseline_metrics = compute_metrics(
            y_true, baseline_pred, TaskType.CLASSIFICATION,
            y_score=baseline_model.predict_proba(inputs[baseline_features])[:, 1],
        )
    deltas, regression_check = compare_with_baseline(metrics, baseline_metrics,
                                                      **config.get("regression", {}))
    if baseline_version is not None:
        regression_check.details["baseline_version"] = baseline_version
    metrics |= deltas
    checks.append(regression_check)

    fairness_metrics, fairness_check = check_fairness(
        y_true, y_pred, test[dataset.sensitive_columns], TaskType.CLASSIFICATION, **config.get("fairness", {})
    )
    metrics |= fairness_metrics
    # fairness non-regression: production model's predictions on the same people
    if baseline_pred is not None and "demographic_parity_diff" in fairness_metrics:
        baseline_fairness, _ = check_fairness(y_true, baseline_pred, test[dataset.sensitive_columns],
                                              TaskType.CLASSIFICATION, **config.get("fairness", {}))
        if "demographic_parity_diff" in baseline_fairness:
            increase = fairness_metrics["demographic_parity_diff"] - baseline_fairness["demographic_parity_diff"]
            metrics["demographic_parity_increase_vs_prod"] = increase
            fairness_check.details["production_demographic_parity_diff"] = baseline_fairness["demographic_parity_diff"]
    checks.append(fairness_check)

    # drift: data the production model was trained on (or this model's own training data) vs new test data
    reference_key = dataset.reference_key
    if production is not None:
        reference_key = registry.metadata(production["version"])["dataset"]["reference_key"]
    reference = storage.get_frame(DATASETS, reference_key)
    drift_metrics, drift_check, snapshot = check_drift(reference[features], inputs[features],
                                                       **config.get("drift", {}))
    drift_check.details["reference"] = f"{DATASETS}/{reference_key}"
    metrics |= drift_metrics
    checks.append(drift_check)

    numeric = inputs.select_dtypes("number").columns.tolist()
    test_config, decided_by = _model_test_config(config.get("model_tests", {}), llm,
                                                 inputs.columns.tolist(), numeric, features)
    test_metrics, tests_check = run_model_tests(_FeatureSelector(model, features), inputs, y_true,
                                                TaskType.CLASSIFICATION, qa_config=test_config)
    metrics |= test_metrics
    checks.append(tests_check)

    report = QAReport(model=model_ref, dataset=dataset, metrics=metrics, checks=checks)
    report.summary = _summary(report, llm)

    storage.put_json(REPORTS, f"qa/{run_id}.json", report.model_dump(mode="json"))
    if snapshot is not None:
        storage.put_bytes(REPORTS, f"qa/{run_id}-drift.html", snapshot.get_html_str(as_iframe=False).encode())

    sample = json.loads(inputs[features].head(5).to_json(orient="records"))  # for the release smoke test
    info = {"config_decided_by": decided_by, "model_test_config": test_config, "sample": sample,
            "baseline_version": baseline_version, "report_key": f"{REPORTS}/qa/{run_id}.json"}
    return report, info


class _FeatureSelector:
    """Gives the model every column (so invariance tests can shuffle any of them),
    while the model itself only reads its own features."""

    def __init__(self, model, features: list[str]):
        self._model, self._features = model, features

    def predict(self, frame):
        return self._model.predict(frame[self._features])

    def predict_proba(self, frame):
        return self._model.predict_proba(frame[self._features])
