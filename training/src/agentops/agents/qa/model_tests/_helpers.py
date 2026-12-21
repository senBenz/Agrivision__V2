"""Shared helpers for the model test suite (not a test file: no test_ prefix)."""

import numpy as np
import pandas as pd

from agentops.shared.contracts import TaskType


def predict(model, features: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(features))


def score(model, features: pd.DataFrame, task_type: TaskType) -> np.ndarray:
    """A number per row that should move with the model's output.

    Classification: probability of the last (positive) class if available, else the 0/1 label.
    Regression: the prediction itself.
    """
    if task_type is TaskType.CLASSIFICATION and hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features))[:, -1]
    return predict(model, features).astype(float)
