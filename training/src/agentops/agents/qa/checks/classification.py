"""Multi-class metrics for the image classifier. Pure function, no I/O.

Metric names returned (read by the Quality Gate):
    accuracy, f1 (macro), top3_accuracy, min_class_recall, expected_calibration_error
min_class_recall is the recall of the worst class present in the test set: one disease the model
cannot see is a failure even when the overall accuracy looks fine.
expected_calibration_error: how far the model's confidence is from its real accuracy
(15 equal-width confidence bins, weighted by size). 0 = "90% sure" means right 90% of the time.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ECE_BINS = 15


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, bins: int = ECE_BINS) -> float:
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_true
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total)


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: list[str]) -> tuple[dict[str, float], dict]:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if len(y_true) == 0:
        raise ValueError("cannot compute metrics on empty input")
    if proba.shape != (len(y_true), len(class_names)):
        raise ValueError(f"proba shape {proba.shape} does not match {len(y_true)} images x {len(class_names)} classes")

    labels = np.arange(len(class_names))
    y_pred = proba.argmax(axis=1)
    precision, recall, _, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None,
                                                                      zero_division=0)
    present = support > 0
    k = min(3, len(class_names))
    top_k = np.argsort(proba, axis=1)[:, -k:]

    metrics = {
        "accuracy": float((y_pred == y_true).mean()),
        "f1": float(f1_score(y_true, y_pred, labels=labels[present], average="macro", zero_division=0)),
        "top3_accuracy": float((top_k == y_true[:, None]).any(axis=1).mean()),
        "min_class_recall": float(recall[present].min()),
        "expected_calibration_error": expected_calibration_error(y_true, proba),
    }
    per_class = {name: {"recall": float(recall[i]), "precision": float(precision[i]), "support": int(support[i])}
                 for i, name in enumerate(class_names)}
    worst = sorted((i for i in labels if present[i]), key=lambda i: (recall[i], i))[:3]
    details = {
        "per_class": per_class,
        "worst_classes": [{"class": class_names[i], "recall": float(recall[i])} for i in worst],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return metrics, details
