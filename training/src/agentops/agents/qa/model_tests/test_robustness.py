"""Robustness: small measurement noise on numeric inputs must not flip predictions.

Each numeric column gets Gaussian noise of `noise_level` x its standard deviation
(default 5%).
  classification: fails if more than `max_flip_rate` of predictions change (default 5%)
  regression:     fails if the mean absolute change exceeds `max_relative_change`
                  (default 10%) of the predictions' standard deviation
"""

import numpy as np

from agentops.agents.qa.model_tests._helpers import predict
from agentops.shared.contracts import TaskType


def test_noise_robustness(model, features, task_type, qa_config):
    noise_level = qa_config.get("noise_level", 0.05)
    max_flip_rate = qa_config.get("max_flip_rate", 0.05)
    # only columns with real measurement error (config); default: every numeric column
    numeric = qa_config.get("noise_features") or features.select_dtypes("number").columns.tolist()

    rng = np.random.default_rng(0)
    noisy = features.copy()
    for column in numeric:
        scale = noise_level * (features[column].std() or 0.0)
        noisy[column] = features[column] + rng.normal(0.0, scale, len(features))

    before, after = predict(model, features), predict(model, noisy)
    if task_type is TaskType.REGRESSION:
        limit = qa_config.get("max_relative_change", 0.10)
        change = float(np.mean(np.abs(after - before)) / (np.std(before) or 1.0))
        assert change <= limit, (
            f"mean change is {change:.1%} of the prediction spread under {noise_level:.0%} noise (max {limit:.0%})"
        )
    else:
        flipped = float(np.mean(after != before))
        assert flipped <= max_flip_rate, (
            f"{flipped:.1%} of predictions changed under {noise_level:.0%} noise (max {max_flip_rate:.0%})"
        )
