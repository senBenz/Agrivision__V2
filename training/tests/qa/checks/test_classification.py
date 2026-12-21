import numpy as np
import pytest

from agentops.agents.qa.checks.classification import multiclass_metrics

CLASSES = ["00_a", "01_b", "02_c", "03_d"]


def _one_hot(labels, classes=4, confidence=0.97):
    proba = np.full((len(labels), classes), (1 - confidence) / (classes - 1))
    proba[np.arange(len(labels)), labels] = confidence
    return proba


def test_multiclass_metrics_perfect_and_one_bad_class():
    y_true = np.repeat(np.arange(4), 25)
    predicted = y_true.copy()
    predicted[y_true == 2] = 1  # class 2 is always taken for class 1
    metrics, details = multiclass_metrics(y_true, _one_hot(predicted), CLASSES)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["min_class_recall"] == 0.0
    assert details["worst_classes"][0] == {"class": "02_c", "recall": 0.0}
    assert details["per_class"]["01_b"]["recall"] == 1.0
    assert details["per_class"]["01_b"]["precision"] == pytest.approx(0.5)
    assert details["confusion_matrix"][2][1] == 25
    assert set(metrics) == {"accuracy", "f1", "top3_accuracy", "min_class_recall", "expected_calibration_error"}


def test_perfect_predictions():
    y_true = np.repeat(np.arange(4), 10)
    metrics, _ = multiclass_metrics(y_true, _one_hot(y_true), CLASSES)
    assert metrics["accuracy"] == metrics["f1"] == metrics["min_class_recall"] == metrics["top3_accuracy"] == 1.0


def test_ece_is_zero_for_perfectly_calibrated_bins():
    # every prediction says 80%, and 8 of 10 are right
    y_true = np.zeros(10, dtype=int)
    predicted = np.array([0] * 8 + [1] * 2)
    proba = np.zeros((10, 4))
    proba[np.arange(10), predicted] = 0.8
    proba[np.arange(10), (predicted + 2) % 4] = 0.2
    metrics, _ = multiclass_metrics(y_true, proba, CLASSES)
    assert metrics["expected_calibration_error"] == pytest.approx(0.0)


def test_ece_of_overconfident_model():
    # says 99% every time, right half the time -> ECE 0.49
    y_true = np.array([0, 1] * 10)
    metrics, _ = multiclass_metrics(y_true, _one_hot(np.zeros(20, dtype=int), confidence=0.99), CLASSES)
    assert metrics["expected_calibration_error"] == pytest.approx(0.49)


def test_classes_absent_from_the_test_set_do_not_count_as_zero_recall():
    y_true = np.repeat([0, 1], 10)  # no image of classes 2 and 3
    metrics, details = multiclass_metrics(y_true, _one_hot(y_true), CLASSES)
    assert metrics["min_class_recall"] == 1.0
    assert details["per_class"]["02_c"]["support"] == 0
