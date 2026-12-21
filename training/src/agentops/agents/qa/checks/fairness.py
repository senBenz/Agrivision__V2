"""Fairness check: does the model treat groups of people differently?

Uses Fairlearn. Pure function, no I/O: the caller passes predictions and the
sensitive columns (DatasetRef.sensitive_columns) taken from the test set.

Metric names returned (read by the Quality Gate):
    classification: demographic_parity_diff, equalized_odds_diff   (0 = fair, 1 = maximally unfair)
    regression:     mae_group_gap   ((worst group MAE - best group MAE) / overall MAE)
Each is the WORST value across all sensitive columns.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
)
from sklearn.metrics import accuracy_score, mean_absolute_error

from agentops.shared.contracts import CheckResult, TaskType

CHECK_NAME = "fairness"


def check_fairness(
    y_true: Sequence,
    y_pred: Sequence,
    sensitive: pd.DataFrame,
    task_type: TaskType,
    max_disparity: float = 0.1,
    max_mae_gap: float = 0.25,
    min_group_size: int = 30,
) -> tuple[dict[str, float], CheckResult]:
    """Return (metrics, check).

    Groups with fewer than `min_group_size` rows are excluded (too noisy to judge)
    and listed in the details. The check is skipped, not failed, when it cannot run:
    no sensitive column, no column with 2+ large-enough groups, or multiclass labels.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if not len(y_true) == len(y_pred) == len(sensitive):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}, sensitive={len(sensitive)}"
        )
    if sensitive.shape[1] == 0:
        return _skipped("no sensitive columns")

    is_classification = task_type is TaskType.CLASSIFICATION
    if is_classification and not set(np.unique(np.concatenate([y_true, y_pred]))) <= {0, 1}:
        return _skipped("fairness metrics need binary 0/1 labels")

    columns: dict[str, dict] = {}
    for column in sensitive.columns:
        groups = sensitive[column].astype(str).reset_index(drop=True)
        counts = groups.value_counts()
        kept = counts[counts >= min_group_size].index
        excluded = sorted(counts[counts < min_group_size].index)

        if len(kept) < 2:
            columns[column] = {
                "skipped": True,
                "reason": f"fewer than 2 groups with at least {min_group_size} rows",
                "excluded_groups": excluded,
            }
            continue

        mask = groups.isin(kept).to_numpy()
        yt, yp, g = y_true[mask], y_pred[mask], groups[mask]
        if is_classification:
            scores, by_group = _classification_scores(yt, yp, g)
        else:
            scores, by_group = _regression_scores(yt, yp, g)
        for name, rows in by_group.items():
            rows["count"] = int(counts[name])

        columns[column] = {**scores, "by_group": by_group, "excluded_groups": excluded}

    evaluated = {name: info for name, info in columns.items() if not info.get("skipped")}
    if not evaluated:
        return _skipped("no sensitive column has 2 or more large-enough groups", columns=columns)

    metric_names = ["demographic_parity_diff", "equalized_odds_diff"] if is_classification else ["mae_group_gap"]
    # worst value across columns; a metric undefined for every column is left out
    # (the Gate treats a missing metric as a failed rule, so it still gets attention)
    metrics = {
        name: max(info[name] for info in evaluated.values() if name in info)
        for name in metric_names
        if any(name in info for info in evaluated.values())
    }

    if is_classification:
        passed = all(value <= max_disparity for value in metrics.values())
        thresholds = {"max_disparity": max_disparity}
    else:
        passed = metrics["mae_group_gap"] <= max_mae_gap
        thresholds = {"max_mae_gap": max_mae_gap}

    check = CheckResult(
        name=CHECK_NAME,
        passed=passed,
        details={"columns": columns, "min_group_size": min_group_size, **thresholds},
    )
    return metrics, check


def _classification_scores(y_true, y_pred, groups) -> tuple[dict[str, float], dict]:
    frame = MetricFrame(
        metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )
    scores: dict = {
        "demographic_parity_diff": float(demographic_parity_difference(y_true, y_pred, sensitive_features=groups)),
    }
    # Equalized odds compares true/false positive rates, which are undefined for a group
    # whose labels are all 0 or all 1. Fairlearn would count them as 0 and report a fake gap.
    one_class = sorted(str(name) for name, labels in pd.Series(y_true).groupby(groups.to_numpy()) if labels.nunique() < 2)
    if one_class:
        scores["equalized_odds_undefined_for"] = one_class
    else:
        scores["equalized_odds_diff"] = float(equalized_odds_difference(y_true, y_pred, sensitive_features=groups))
    return scores, _by_group(frame)


def _regression_scores(y_true, y_pred, groups) -> tuple[dict[str, float], dict]:
    frame = MetricFrame(
        metrics={"mae": mean_absolute_error},
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=groups,
    )
    overall = float(frame.overall["mae"])
    by_mae = frame.by_group["mae"]
    gap = float((by_mae.max() - by_mae.min()) / overall) if overall > 0 else 0.0
    return {"mae_group_gap": gap}, _by_group(frame)


def _by_group(frame: MetricFrame) -> dict[str, dict[str, float]]:
    """MetricFrame per-group table -> plain JSON-friendly dict {group: {metric: value}}."""
    return {
        str(group): {metric: float(value) for metric, value in row.items()}
        for group, row in frame.by_group.to_dict(orient="index").items()
    }


def _skipped(reason: str, **details) -> tuple[dict[str, float], CheckResult]:
    return {}, CheckResult(name=CHECK_NAME, passed=True, skipped=True, details={"reason": reason, **details})
