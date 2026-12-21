"""Features that must not matter (ids, names...) must not change predictions."""

import numpy as np
import pytest

from agentops.agents.qa.model_tests._helpers import predict
from agentops.shared.contracts import TaskType


def test_invariance(model, features, task_type, qa_config):
    invariant = qa_config.get("invariant_features", [])
    if not invariant:
        pytest.skip("no invariant_features configured")
    missing = [column for column in invariant if column not in features.columns]
    assert not missing, f"invariant features not in the data: {missing}"

    tolerance = qa_config.get("invariance_tolerance", 0.01)
    baseline = predict(model, features)
    rng = np.random.default_rng(0)
    problems = []
    for column in invariant:
        shuffled = features.copy()
        shuffled[column] = rng.permutation(shuffled[column].to_numpy())
        changed = predict(model, shuffled)
        if task_type is TaskType.CLASSIFICATION:
            share = float(np.mean(changed != baseline))
            if share > tolerance:
                problems.append(f"{column}: {share:.1%} of predictions changed (max {tolerance:.1%})")
        elif not np.allclose(changed, baseline, rtol=1e-3, atol=1e-6):
            problems.append(f"{column}: max change {np.max(np.abs(changed - baseline)):.4g}")

    assert not problems, "predictions depend on invariant features: " + "; ".join(problems)
