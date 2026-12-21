import math

import pytest
from pydantic import ValidationError

from agentops.shared.contracts import CheckResult, DatasetRef, ModelRef, QAReport, TaskType


def make_model_ref(**overrides) -> ModelRef:
    data = {"model_uri": "models:/churn/3", "task_type": "classification"}
    return ModelRef(**(data | overrides))


def make_dataset_ref(**overrides) -> DatasetRef:
    data = {"bucket": "datasets", "key": "churn/test.csv", "target_column": "churned"}
    return DatasetRef(**(data | overrides))


def test_model_ref_accepts_known_task_type():
    assert make_model_ref().task_type is TaskType.CLASSIFICATION


def test_model_ref_rejects_unknown_task_type():
    with pytest.raises(ValidationError):
        make_model_ref(task_type="clustering")


def test_dataset_ref_rejects_target_listed_as_sensitive():
    with pytest.raises(ValidationError, match="target"):
        make_dataset_ref(sensitive_columns=["gender", "churned"])


def test_qa_report_rejects_non_finite_metric():
    with pytest.raises(ValidationError, match="accuracy"):
        QAReport(model=make_model_ref(), dataset=make_dataset_ref(), metrics={"accuracy": math.nan})


def test_qa_report_passed_is_false_when_any_check_fails():
    report = QAReport(
        model=make_model_ref(),
        dataset=make_dataset_ref(),
        metrics={"accuracy": 0.9},
        checks=[CheckResult(name="metrics", passed=True), CheckResult(name="fairness", passed=False)],
    )
    assert report.passed is False


def test_qa_report_survives_json_round_trip():
    report = QAReport(
        model=make_model_ref(),
        dataset=make_dataset_ref(sensitive_columns=["gender"]),
        metrics={"accuracy": 0.91},
        checks=[CheckResult(name="metrics", passed=True, details={"n_samples": 200})],
    )
    assert QAReport.model_validate_json(report.model_dump_json()) == report


def test_dataset_ref_reference_key_defaults_to_none():
    assert make_dataset_ref().reference_key is None


def test_skipped_check_does_not_fail_report():
    report = QAReport(
        model=make_model_ref(),
        dataset=make_dataset_ref(),
        metrics={},
        checks=[CheckResult(name="fairness", passed=True, skipped=True, details={"reason": "no sensitive columns"})],
    )
    assert report.passed is True
    assert report.checks[0].skipped is True
