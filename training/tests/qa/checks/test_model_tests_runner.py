"""Tests for the runner itself, using tiny throwaway suites written to tmp_path."""

import pandas as pd

from agentops.agents.qa.checks.model_tests import run_model_tests
from agentops.shared.contracts import TaskType


class ConstantModel:
    def predict(self, X):
        return [0] * len(X)


FEATURES = pd.DataFrame({"a": [1, 2, 3]})
LABELS = pd.Series([0, 0, 0])


def run(suite_dir, **kwargs):
    return run_model_tests(
        ConstantModel(), FEATURES, LABELS, TaskType.CLASSIFICATION, suite_dir=suite_dir, **kwargs
    )


def write_suite(tmp_path, **files):
    for name, code in files.items():
        (tmp_path / f"{name}.py").write_text(code)
    return tmp_path


def test_passing_suite_receives_fixtures_and_passes(tmp_path):
    suite = write_suite(
        tmp_path,
        test_ok="""
def test_uses_fixtures(model, features, labels, task_type, qa_config):
    assert len(model.predict(features)) == len(labels)
    assert task_type.value == "classification"
    assert qa_config == {"x": 1}

def test_second():
    assert True
""",
    )

    metrics, check = run(suite, qa_config={"x": 1})

    assert metrics == {"pytest_passed": 2.0, "pytest_failed": 0.0, "pytest_skipped": 0.0}
    assert check.passed


def test_failing_test_is_reported_with_its_message(tmp_path):
    suite = write_suite(
        tmp_path,
        test_mixed="""
def test_ok():
    assert True

def test_broken(model, features):
    assert sum(model.predict(features)) == 99, "model never predicts positives"
""",
    )

    metrics, check = run(suite)

    assert metrics["pytest_failed"] == 1
    assert metrics["pytest_passed"] == 1
    assert not check.passed
    [failure] = check.details["failures"]
    assert failure["test"].endswith("test_broken")
    assert "never predicts positives" in failure["message"]


def test_skipped_tests_do_not_fail_the_check(tmp_path):
    suite = write_suite(
        tmp_path,
        test_skip="""
import pytest

def test_ok():
    assert True

def test_not_configured():
    pytest.skip("nothing to check")
""",
    )

    metrics, check = run(suite)

    assert metrics["pytest_skipped"] == 1
    assert check.passed


def test_empty_suite_fails(tmp_path):
    metrics, check = run(tmp_path)

    assert not check.passed
    assert "no tests" in check.details["reason"]


def test_broken_test_file_fails(tmp_path):
    suite = write_suite(tmp_path, test_syntax="def test_x(:\n    pass\n")

    metrics, check = run(suite)

    assert not check.passed
    assert metrics["pytest_failed"] >= 1
