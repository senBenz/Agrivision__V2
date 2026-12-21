import pytest

from agentops.agents.qa.checks.regression import compare_with_baseline


def test_no_baseline_passes_with_no_deltas():
    deltas, check = compare_with_baseline({"accuracy": 0.9}, None)
    assert deltas == {}
    assert check.passed


def test_improvement_gives_positive_delta():
    deltas, check = compare_with_baseline({"accuracy": 0.90}, {"accuracy": 0.85})
    assert deltas["accuracy_delta_vs_prod"] == pytest.approx(0.05)
    assert check.passed


def test_lower_error_counts_as_improvement():
    deltas, _ = compare_with_baseline({"rmse": 4.0}, {"rmse": 5.0})
    assert deltas["rmse_delta_vs_prod"] == pytest.approx(1.0)


def test_large_drop_fails():
    _, check = compare_with_baseline({"accuracy": 0.80}, {"accuracy": 0.90})
    assert not check.passed
    assert check.details["regressions"] == ["accuracy"]


def test_small_drop_within_tolerance_passes():
    _, check = compare_with_baseline({"accuracy": 0.89}, {"accuracy": 0.90})
    assert check.passed


def test_metric_missing_from_baseline_is_ignored():
    deltas, _ = compare_with_baseline({"accuracy": 0.9, "f1": 0.8}, {"accuracy": 0.9})
    assert set(deltas) == {"accuracy_delta_vs_prod"}


def test_regression_lower_ece_counts_as_better():
    deltas, check = compare_with_baseline({"expected_calibration_error": 0.05, "min_class_recall": 0.9},
                                          {"expected_calibration_error": 0.10, "min_class_recall": 0.8})
    assert deltas["expected_calibration_error_delta_vs_prod"] == pytest.approx(0.05)
    assert deltas["min_class_recall_delta_vs_prod"] == pytest.approx(0.1)
    assert check.passed
