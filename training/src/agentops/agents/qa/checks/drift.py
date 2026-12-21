"""Data drift check: does the test data still look like the training data?

Uses Evidently. Pure function, no I/O: the caller passes the training split
(reference, DatasetRef.reference_key) and the test split (current).

Evidently picks a statistical test per column, depending on type and size:
  small data  -> p-value tests (K-S numeric, Z-test / chi-square categorical): drift if p < threshold
  large data  -> distances (Wasserstein, Jensen-Shannon):                       drift if distance >= threshold

Metric names returned (read by the Quality Gate): drifted_columns_count, drifted_columns_share.
The Evidently snapshot is returned too, so the report publisher can save its HTML view.
"""

from collections.abc import Iterable

import pandas as pd
from evidently import Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from agentops.shared.contracts import CheckResult

CHECK_NAME = "drift"


def check_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    exclude_columns: Iterable[str] = (),
    drift_share: float = 0.5,
) -> tuple[dict[str, float], CheckResult, Snapshot | None]:
    """Return (metrics, check, snapshot).

    exclude_columns: columns not to compare (target, ids, timestamps...).
    drift_share:     the check fails when at least this share of columns drifted.
    """
    exclude = set(exclude_columns)
    columns = [c for c in reference.columns if c not in exclude]

    missing = [c for c in columns if c not in current.columns]
    if missing:
        raise ValueError(f"columns missing from current data: {missing}")
    if not columns:
        return {}, CheckResult(name=CHECK_NAME, passed=True, skipped=True,
                               details={"reason": "no columns left to compare"}), None

    snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(
        reference_data=reference[columns], current_data=current[columns]
    )

    per_column: dict[str, dict] = {}
    for result in snapshot.dict()["metrics"]:
        config, value = result["config"], result["value"]
        if config["type"].endswith("ValueDrift"):
            per_column[config["column"]] = {
                "method": config["method"],
                "score": float(value),
                "threshold": float(config["threshold"]),
                "drifted": _is_drifted(config["method"], value, config["threshold"]),
            }

    count = sum(info["drifted"] for info in per_column.values())
    share = count / len(per_column)
    metrics = {"drifted_columns_count": float(count), "drifted_columns_share": share}
    check = CheckResult(
        name=CHECK_NAME,
        passed=share < drift_share,
        details={"columns": per_column, "drift_share": drift_share},
    )
    return metrics, check, snapshot


def _is_drifted(method: str, score: float, threshold: float) -> bool:
    # p-value: small = distributions differ. distance: large = distributions differ.
    if "p_value" in method:
        return bool(score < threshold)
    return bool(score >= threshold)
