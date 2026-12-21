import pandas as pd
import pytest

from agentops.agents.qa.checks.fairness import check_fairness
from agentops.shared.contracts import TaskType

CLS = TaskType.CLASSIFICATION
Y_TRUE = [0, 1] * 50  # 100 rows, balanced labels
GENDER = pd.DataFrame({"gender": ["A"] * 50 + ["B"] * 50})


def test_perfect_predictions_are_fair():
    metrics, check = check_fairness(Y_TRUE, Y_TRUE, GENDER, CLS)

    assert metrics["demographic_parity_diff"] == pytest.approx(0.0)
    assert metrics["equalized_odds_diff"] == pytest.approx(0.0)
    assert check.passed


def test_model_favouring_one_group_fails():
    y_pred = [1] * 50 + [0] * 50  # group A always positive, group B never

    metrics, check = check_fairness(Y_TRUE, y_pred, GENDER, CLS)

    assert metrics["demographic_parity_diff"] == pytest.approx(1.0)
    assert metrics["equalized_odds_diff"] == pytest.approx(1.0)
    assert not check.passed
    by_group = check.details["columns"]["gender"]["by_group"]
    assert by_group["A"]["selection_rate"] == pytest.approx(1.0)
    assert by_group["B"]["selection_rate"] == pytest.approx(0.0)


def test_reports_worst_value_across_sensitive_columns():
    y_pred = [1] * 50 + [0] * 50  # biased on gender
    sensitive = GENDER.assign(region=["X", "Y"] * 50)  # region is balanced -> fair

    metrics, check = check_fairness(Y_TRUE, y_pred, sensitive, CLS)

    assert metrics["demographic_parity_diff"] == pytest.approx(1.0)
    assert check.details["columns"]["region"]["demographic_parity_diff"] == pytest.approx(0.0)


def test_no_sensitive_columns_is_skipped():
    metrics, check = check_fairness(Y_TRUE, Y_TRUE, pd.DataFrame(index=range(100)), CLS)

    assert metrics == {}
    assert check.skipped
    assert check.passed


def test_groups_smaller_than_minimum_are_excluded():
    y_true = Y_TRUE + [0] * 5
    y_pred = Y_TRUE + [1] * 5  # tiny group C is treated very differently
    sensitive = pd.DataFrame({"gender": ["A"] * 50 + ["B"] * 50 + ["C"] * 5})

    metrics, check = check_fairness(y_true, y_pred, sensitive, CLS, min_group_size=30)

    assert metrics["demographic_parity_diff"] == pytest.approx(0.0)
    assert check.details["columns"]["gender"]["excluded_groups"] == ["C"]


def test_column_with_single_group_is_skipped():
    sensitive = pd.DataFrame({"gender": ["A"] * 100})

    metrics, check = check_fairness(Y_TRUE, Y_TRUE, sensitive, CLS)

    assert metrics == {}
    assert check.skipped


def test_multiclass_classification_is_skipped():
    y = [0, 1, 2, 1] * 25

    _, check = check_fairness(y, y, GENDER, CLS)

    assert check.skipped
    assert "binary" in check.details["reason"]


def test_regression_compares_error_between_groups():
    y_true = [0.0] * 100
    y_pred = [1.0] * 50 + [2.0] * 50  # MAE: A=1, B=2, overall=1.5

    metrics, check = check_fairness(y_true, y_pred, GENDER, TaskType.REGRESSION)

    assert metrics["mae_group_gap"] == pytest.approx((2 - 1) / 1.5)
    assert not check.passed


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="length"):
        check_fairness([0, 1], [0, 1], GENDER, CLS)

def test_equalized_odds_not_computed_when_a_group_lacks_positives():
    y = [0] * 50 + [0, 1] * 25  # group A has no positive labels -> its TPR is undefined

    metrics, check = check_fairness(y, y, GENDER, CLS)

    assert "equalized_odds_diff" not in metrics
    assert "equalized_odds_diff" not in check.details["columns"]["gender"]
    assert "A" in check.details["columns"]["gender"]["equalized_odds_undefined_for"]
