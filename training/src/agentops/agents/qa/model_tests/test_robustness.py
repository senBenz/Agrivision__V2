"""Robustness: field photos are darker, noisier, blurrier and tilted. Small changes like these
must not change the diagnosis. Strengths come from qa_config `perturbations`; 0 skips one."""

import numpy as np
import pytest

from agentops.agents.qa.model_tests._helpers import PERTURBATIONS, predict


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_robust_to(name, model, features, qa_config):
    change, key = PERTURBATIONS[name]
    strength = qa_config.get("perturbations", {}).get(key, 0)
    if not strength:
        pytest.skip(f"{key} is 0 in qa_config")
    max_flip_rate = qa_config.get("max_flip_rate", 0.1)
    changed = float(np.mean(predict(model, change(features, strength)) != predict(model, features)))
    assert changed <= max_flip_rate, f"{changed:.1%} of predictions changed under {name} {strength} (max {max_flip_rate:.0%})"
