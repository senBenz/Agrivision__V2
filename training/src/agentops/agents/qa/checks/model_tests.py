"""Behavioural tests on the model: run a pytest suite against it and collect the results.

The suite (agent_qa/model_tests/ by default) is ordinary pytest code. It receives
the model and the data through fixtures provided by this runner:

    model       object with .predict(DataFrame)  (sklearn estimator, MLflow pyfunc, ...)
    features    pd.DataFrame of inputs (test split, target removed)
    labels      pd.Series of true values
    task_type   shared.contracts.TaskType
    qa_config   dict of options for the suite (invariant features, latency limits, ...)

Metric names returned (read by the Quality Gate): pytest_passed, pytest_failed, pytest_skipped.
"""

import contextlib
import io
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from agentops.shared.contracts import CheckResult, TaskType

CHECK_NAME = "model_tests"
DEFAULT_SUITE = Path(__file__).resolve().parent.parent / "model_tests"
MAX_MESSAGE_CHARS = 500


def run_model_tests(
    model: Any,
    features: pd.DataFrame,
    labels: pd.Series,
    task_type: TaskType,
    qa_config: dict | None = None,
    suite_dir: Path = DEFAULT_SUITE,
) -> tuple[dict[str, float], CheckResult]:
    """Run the suite in `suite_dir` against `model`. Return (metrics, check)."""
    plugin = _QAPlugin(model, features, labels, task_type, qa_config or {})
    args = [
        str(suite_dir),
        "-q",
        "-p", "no:cacheprovider",       # don't write .pytest_cache next to the suite
        "--import-mode=importlib",      # don't touch sys.path; allows running the suite many times
        "-o", "addopts=",               # ignore the project's own pytest options
    ]
    with contextlib.redirect_stdout(io.StringIO()):  # keep pytest's console output out of our logs
        exit_code = pytest.main(args, plugins=[plugin])

    failed = plugin.failed_tests()
    passed = [test for test in plugin.passed if test not in {f["test"] for f in failed}]
    metrics = {
        "pytest_passed": float(len(passed)),
        "pytest_failed": float(len(failed)),
        "pytest_skipped": float(len(plugin.skipped)),
    }

    if exit_code == pytest.ExitCode.NO_TESTS_COLLECTED:
        return metrics, CheckResult(
            name=CHECK_NAME, passed=False, details={"reason": f"no tests found in {suite_dir}"}
        )

    check = CheckResult(
        name=CHECK_NAME,
        passed=not failed and exit_code == pytest.ExitCode.OK,
        details={"failures": failed, "skipped": plugin.skipped, "exit_code": int(exit_code)},
    )
    return metrics, check


class _QAPlugin:
    """pytest plugin: provides the fixtures and records each test's outcome."""

    def __init__(self, model, features, labels, task_type, qa_config):
        self._model = model
        self._features = features
        self._labels = labels
        self._task_type = task_type
        self._qa_config = qa_config
        self.passed: list[str] = []
        self.skipped: list[str] = []
        self._failures: dict[str, dict] = {}  # keyed by test id: one entry per failing test

    # ---- fixtures available to the suite ----
    @pytest.fixture(scope="session")
    def model(self):
        return self._model

    @pytest.fixture(scope="session")
    def features(self):
        return self._features

    @pytest.fixture(scope="session")
    def labels(self):
        return self._labels

    @pytest.fixture(scope="session")
    def task_type(self):
        return self._task_type

    @pytest.fixture(scope="session")
    def qa_config(self):
        return self._qa_config

    # ---- hooks: called by pytest as tests run ----
    def pytest_runtest_logreport(self, report):
        if report.failed:  # failed in setup, call or teardown
            self._failures.setdefault(report.nodeid, self._failure(report.nodeid, report.when, report))
        elif report.skipped:
            self.skipped.append(report.nodeid)
        elif report.when == "call":
            self.passed.append(report.nodeid)

    def pytest_collectreport(self, report):
        if report.failed:  # e.g. syntax error or import error in a test file
            test_id = report.nodeid or "collection"
            self._failures.setdefault(test_id, self._failure(test_id, "collect", report))

    def failed_tests(self) -> list[dict]:
        return list(self._failures.values())

    @staticmethod
    def _failure(test_id: str, phase: str, report) -> dict:
        message = report.longreprtext.strip()
        return {"test": test_id, "phase": phase, "message": message[-MAX_MESSAGE_CHARS:]}
