"""Invariance: a leaf photographed the other way round is the same leaf."""

import numpy as np
import pytest

from agentops.agents.qa.model_tests._helpers import flip, predict


def test_horizontal_flip_keeps_the_prediction(model, features, qa_config):
    if not qa_config.get("perturbations", {}).get("flip", True):
        pytest.skip("flip test disabled in qa_config")
    max_flip_rate = qa_config.get("max_flip_rate", 0.1)
    changed = float(np.mean(predict(model, flip(features)) != predict(model, features)))
    assert changed <= max_flip_rate, f"{changed:.1%} of predictions changed when the image is mirrored (max {max_flip_rate:.0%})"
