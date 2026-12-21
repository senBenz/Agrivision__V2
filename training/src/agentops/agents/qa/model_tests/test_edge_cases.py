"""Basic contract of a model: right shape, valid values, same answer twice."""

import numpy as np

from agentops.agents.qa.model_tests._helpers import predict
from agentops.shared.contracts import TaskType


def test_one_prediction_per_row(model, features):
    assert len(predict(model, features)) == len(features)


def test_single_row_prediction(model, features):
    assert len(predict(model, features.iloc[:1])) == 1


def test_predictions_are_valid(model, features, labels, task_type):
    predictions = predict(model, features)
    if task_type is TaskType.CLASSIFICATION:
        unknown = set(np.unique(predictions)) - set(np.unique(labels))
        assert not unknown, f"model predicts classes never seen in the labels: {sorted(unknown)}"
    else:
        assert np.isfinite(predictions.astype(float)).all(), "model returned NaN or infinite predictions"


def test_predictions_are_deterministic(model, features):
    first, second = predict(model, features), predict(model, features)
    if first.dtype.kind in "fc":  # floats: allow tiny numerical noise
        assert np.allclose(first, second), "same input gave different predictions"
    else:
        assert np.array_equal(first, second), "same input gave different predictions"
