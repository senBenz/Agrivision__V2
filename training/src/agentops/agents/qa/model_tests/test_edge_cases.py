"""Edge cases: whatever a farmer uploads, the model answers with valid probabilities."""

import numpy as np
import pytest

from agentops.agents.qa.model_tests._helpers import proba


def _cases(features):
    shape = features.shape[1:]
    rng = np.random.default_rng(0)
    return {
        "all_black": np.zeros((1, *shape), np.float32),
        "all_white": np.full((1, *shape), 255, np.float32),
        "random_noise": rng.uniform(0, 255, (1, *shape)).astype(np.float32),
        "two_images": features[:2],
    }


@pytest.mark.parametrize("case", ["all_black", "all_white", "random_noise", "two_images"])
def test_edge_case_outputs_are_probabilities(case, model, features):
    images = _cases(features)[case]
    out = proba(model, images)
    assert out.ndim == 2 and out.shape[0] == len(images), f"output shape {out.shape} for {len(images)} images"
    assert np.isfinite(out).all(), "output contains NaN or infinity"
    assert np.allclose(out.sum(axis=1), 1, atol=1e-4), "probabilities do not sum to 1"
    assert (out >= 0).all()
