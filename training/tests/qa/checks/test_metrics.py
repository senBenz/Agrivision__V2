import pytest

from agentops.agents.qa.checks.metrics import compute_metrics
from agentops.shared.contracts import TaskType


def test_classification_metrics():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]  # 3/4 correct; class 1: precision 1, recall 0.5

    metrics = compute_metrics(y_true, y_pred, TaskType.CLASSIFICATION)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx((0.8 + 2 / 3) / 2)  # macro F1
    assert "roc_auc" not in metrics


def test_classification_adds_roc_auc_when_scores_given():
    metrics = compute_metrics(
        [0, 0, 1, 1], [0, 0, 1, 1], TaskType.CLASSIFICATION, y_score=[0.1, 0.4, 0.35, 0.8]
    )

    assert metrics["roc_auc"] == pytest.approx(0.75)


def test_regression_metrics():
    y_true = [3.0, 5.0, 2.0, 7.0]
    y_pred = [2.0, 5.0, 4.0, 7.0]  # errors: 1, 0, -2, 0

    metrics = compute_metrics(y_true, y_pred, TaskType.REGRESSION)

    assert metrics["mae"] == pytest.approx(0.75)
    assert metrics["rmse"] == pytest.approx((5 / 4) ** 0.5)
    assert metrics["r2"] == pytest.approx(1 - 5 / 14.75)


def test_empty_input_raises():
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([], [], TaskType.CLASSIFICATION)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length"):
        compute_metrics([0, 1], [0], TaskType.CLASSIFICATION)
