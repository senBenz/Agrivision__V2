"""Runs the real default suite (agentops/agents/qa/model_tests/) against good and deliberately broken models."""

import time

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline

from agentops.agents.qa.checks.model_tests import run_model_tests
from agentops.shared.contracts import TaskType

CLS, REG = TaskType.CLASSIFICATION, TaskType.REGRESSION


def pipeline_on(columns, estimator):
    """Model that only uses `columns`; every other column (like id) is dropped."""
    return make_pipeline(ColumnTransformer([("keep", "passthrough", columns)]), estimator)


@pytest.fixture(scope="module")
def cls_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "id": np.arange(200)})
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    return X, y


@pytest.fixture(scope="module")
def good_classifier(cls_data):
    X, y = cls_data
    return pipeline_on(["a", "b"], LogisticRegression()).fit(X, y)


@pytest.fixture(scope="module")
def reg_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.uniform(0, 10, 200), "id": np.arange(200)})
    y = pd.Series(3 * X["x"] + rng.normal(0, 0.5, 200))
    return X, y


@pytest.fixture(scope="module")
def good_regressor(reg_data):
    X, y = reg_data
    return pipeline_on(["x"], LinearRegression()).fit(X, y)


def failed_tests(check) -> list[str]:
    return [failure["test"] for failure in check.details["failures"]]


def test_good_classifier_passes_whole_suite(good_classifier, cls_data):
    X, y = cls_data

    metrics, check = run_model_tests(good_classifier, X, y, CLS, qa_config={"invariant_features": ["id"]})

    assert check.passed, check.details["failures"]
    assert metrics["pytest_passed"] >= 5


def test_unconfigured_tests_are_skipped_not_failed(good_classifier, cls_data):
    X, y = cls_data

    metrics, check = run_model_tests(good_classifier, X, y, CLS)  # no invariant / directional config

    assert check.passed
    assert metrics["pytest_skipped"] >= 2


def test_wrong_number_of_predictions_fails(good_classifier, cls_data):
    class DropsLastRow:
        def predict(self, X):
            return good_classifier.predict(X)[:-1]

    X, y = cls_data
    _, check = run_model_tests(DropsLastRow(), X, y, CLS)

    assert any("test_one_prediction_per_row" in t for t in failed_tests(check))


def test_unknown_class_label_fails(cls_data):
    class PredictsSeven:
        def predict(self, X):
            return np.full(len(X), 7)

    X, y = cls_data
    _, check = run_model_tests(PredictsSeven(), X, y, CLS)

    assert any("test_predictions_are_valid" in t for t in failed_tests(check))


def test_non_deterministic_model_fails(cls_data):
    class CoinFlip:
        rng = np.random.default_rng()

        def predict(self, X):
            return self.rng.integers(0, 2, len(X))

    X, y = cls_data
    _, check = run_model_tests(CoinFlip(), X, y, CLS)

    assert any("test_predictions_are_deterministic" in t for t in failed_tests(check))


def test_model_depending_on_invariant_feature_fails(cls_data):
    X, y = cls_data
    uses_id = pipeline_on(["a", "b", "id"], LogisticRegression()).fit(X, (X["id"] >= 100).astype(int))

    _, check = run_model_tests(uses_id, X, y, CLS, qa_config={"invariant_features": ["id"]})

    assert any("test_invariance" in t for t in failed_tests(check))


def test_expected_direction_passes(good_regressor, reg_data):
    X, y = reg_data

    _, check = run_model_tests(
        good_regressor, X, y, REG, qa_config={"directional": [{"feature": "x", "expect": "increase"}]}
    )

    assert check.passed, check.details["failures"]


def test_wrong_direction_fails(good_regressor, reg_data):
    X, y = reg_data

    _, check = run_model_tests(
        good_regressor, X, y, REG, qa_config={"directional": [{"feature": "x", "expect": "decrease"}]}
    )

    assert any("test_directional" in t for t in failed_tests(check))


def test_slow_model_fails_latency(good_classifier, cls_data):
    class Slow:
        def predict(self, X):
            time.sleep(0.02)
            return good_classifier.predict(X)

    X, y = cls_data
    _, check = run_model_tests(Slow(), X, y, CLS, qa_config={"max_latency_ms": 5})

    assert any("test_single_row_latency" in t for t in failed_tests(check))


def test_stable_model_passes_noise_robustness(good_classifier, cls_data):
    X, y = cls_data

    _, check = run_model_tests(good_classifier, X, y, CLS, qa_config={"noise_level": 0.01})

    assert not any("test_noise_robustness" in t for t in failed_tests(check))


def test_jumpy_model_fails_noise_robustness(cls_data):
    class Jumpy:
        """Prediction flips with tiny input changes (depends on the 4th decimal of a)."""

        def predict(self, X):
            return ((X["a"].to_numpy() * 10_000).astype(int) % 2).astype(int)

    X, y = cls_data
    _, check = run_model_tests(Jumpy(), X, y, CLS, qa_config={"noise_level": 0.05, "max_flip_rate": 0.05})

    assert any("test_noise_robustness" in t for t in failed_tests(check))


def test_noise_only_touches_configured_columns(cls_data):
    class DependsOnB:
        """Jumpy on column b only: noise restricted to column a must not flip it."""

        def predict(self, X):
            return ((X["b"].to_numpy() * 10_000).astype(int) % 2).astype(int)

    X, y = cls_data
    _, check = run_model_tests(DependsOnB(), X, y, CLS, qa_config={"noise_features": ["a"]})

    assert not any("test_noise_robustness" in t for t in failed_tests(check))
