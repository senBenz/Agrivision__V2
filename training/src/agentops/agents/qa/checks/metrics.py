"""Performance metrics for a trained model.

Pure functions: no model loading, no I/O. The metric names returned here are the
names the Quality Gate rules refer to (gate_rules.yaml), so do not rename them lightly.
"""

from collections.abc import Sequence

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

from agentops.shared.contracts import TaskType


def compute_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    task_type: TaskType,
    y_score: Sequence[float] | None = None,
) -> dict[str, float]:
    """Return the metrics for the task type.

    classification: accuracy, f1 (macro), and roc_auc if `y_score` (probability of
    the positive class, binary only) is given.
    regression: mae, rmse, r2.
    """
    if len(y_true) == 0:
        raise ValueError("cannot compute metrics on empty input")
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")

    if task_type is TaskType.CLASSIFICATION:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average="macro"),
        }
        if y_score is not None:
            metrics["roc_auc"] = roc_auc_score(y_true, y_score)
    else:
        metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }

    return {name: float(value) for name, value in metrics.items()}
