"""Non-regression check: compare the candidate model's metrics with production's.

Pure function, no I/O. The production metrics (baseline) are fetched elsewhere
(loaders/baseline_loader.py) and passed in.
"""

from agentops.shared.contracts import CheckResult

# True = higher is better, False = lower is better.
# Metrics not listed here are ignored by the comparison.
HIGHER_IS_BETTER = {
    "accuracy": True,
    "f1": True,
    "roc_auc": True,
    "r2": True,
    "mae": False,
    "rmse": False,
    "top3_accuracy": True,
    "min_class_recall": True,
    "expected_calibration_error": False,
}


def compare_with_baseline(
    current: dict[str, float],
    baseline: dict[str, float] | None,
    max_relative_drop: float = 0.02,
) -> tuple[dict[str, float], CheckResult]:
    """Return (deltas, check).

    deltas: one "<metric>_delta_vs_prod" entry per metric present in both dicts.
            A positive delta always means the candidate is better than production.
    check:  fails if any metric got worse by more than `max_relative_drop`
            (relative to the production value, so it works for any metric scale).
    """
    if baseline is None:  # first model ever: nothing to compare against
        return {}, CheckResult(name="regression", passed=True, details={"baseline": None})

    deltas: dict[str, float] = {}
    regressions: list[str] = []
    for name, value in current.items():
        if name not in baseline or name not in HIGHER_IS_BETTER:
            continue
        diff = value - baseline[name]
        delta = diff if HIGHER_IS_BETTER[name] else -diff
        deltas[f"{name}_delta_vs_prod"] = delta

        reference = abs(baseline[name]) or 1.0  # avoid dividing by zero
        if delta / reference < -max_relative_drop:
            regressions.append(name)

    check = CheckResult(
        name="regression",
        passed=not regressions,
        details={"regressions": regressions, "max_relative_drop": max_relative_drop},
    )
    return deltas, check
