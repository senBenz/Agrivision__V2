import numpy as np
import pandas as pd
import pytest

from agentops.agents.qa.checks.drift import check_drift


def make_frame(n: int, age_mean: float = 40, share_city_a: float = 0.5, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.normal(age_mean, 10, n),
            "brightness": rng.normal(50, 10, n),
            "city": rng.choice(["a", "b"], n, p=[share_city_a, 1 - share_city_a]),
        }
    )


def test_same_data_has_no_drift():
    reference = make_frame(300)

    metrics, check, _ = check_drift(reference, reference.copy())

    assert metrics["drifted_columns_count"] == 0
    assert metrics["drifted_columns_share"] == 0
    assert check.passed


def test_shifted_numeric_column_is_detected():
    metrics, check, _ = check_drift(make_frame(300), make_frame(300, age_mean=55, seed=1))

    columns = check.details["columns"]
    assert columns["age"]["drifted"] is True
    assert columns["brightness"]["drifted"] is False
    assert metrics["drifted_columns_count"] == 1
    assert metrics["drifted_columns_share"] == pytest.approx(1 / 3)


def test_shifted_categorical_column_is_detected():
    _, check, _ = check_drift(make_frame(300), make_frame(300, share_city_a=0.9, seed=1))

    assert check.details["columns"]["city"]["drifted"] is True


def test_large_dataset_uses_distance_method_and_still_detects_drift():
    _, check, _ = check_drift(make_frame(3000), make_frame(3000, age_mean=55, seed=1))

    age = check.details["columns"]["age"]
    assert "p_value" not in age["method"]  # Evidently switches to a distance above ~1000 rows
    assert age["drifted"] is True
    assert check.details["columns"]["brightness"]["drifted"] is False


def test_check_fails_when_drifted_share_reaches_threshold():
    current = make_frame(300, age_mean=55, share_city_a=0.9, seed=1)  # 2 of 3 columns drift

    _, strict, _ = check_drift(make_frame(300), current, drift_share=0.5)
    _, lenient, _ = check_drift(make_frame(300), current, drift_share=0.9)

    assert not strict.passed
    assert lenient.passed


def test_excluded_columns_are_not_analysed():
    reference = make_frame(300).assign(id=range(300))
    current = make_frame(300, seed=1).assign(id=range(1000, 1300))  # ids always "drift"

    _, check, _ = check_drift(reference, current, exclude_columns=["id"])

    assert "id" not in check.details["columns"]


def test_columns_missing_from_current_raise():
    with pytest.raises(ValueError, match="brightness"):
        check_drift(make_frame(300), make_frame(300).drop(columns=["brightness"]))


def test_nothing_left_to_compare_is_skipped():
    frame = make_frame(300)[["age"]]

    metrics, check, snapshot = check_drift(frame, frame, exclude_columns=["age"])

    assert metrics == {}
    assert check.skipped
    assert snapshot is None
