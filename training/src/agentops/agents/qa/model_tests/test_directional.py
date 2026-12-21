"""Domain knowledge: raising a feature must not move the output the wrong way.

Each rule raises one feature by one standard deviation and compares the average
output before and after. "increase" fails if the average goes down, "decrease"
fails if it goes up.
"""

import numpy as np
import pytest

from agentops.agents.qa.model_tests._helpers import score


def test_directional(model, features, task_type, qa_config):
    rules = qa_config.get("directional", [])
    if not rules:
        pytest.skip("no directional rules configured")

    before = float(np.mean(score(model, features, task_type)))
    problems = []
    for rule in rules:
        column, expect = rule["feature"], rule["expect"]
        if expect not in ("increase", "decrease"):
            problems.append(f"{column}: unknown expectation '{expect}'")
            continue
        moved = features.copy()
        moved[column] = moved[column] + (moved[column].std() or 1.0)
        change = float(np.mean(score(model, moved, task_type))) - before
        if (expect == "increase" and change < 0) or (expect == "decrease" and change > 0):
            problems.append(f"raising {column} changed the output by {change:+.4g}, expected {expect}")

    assert not problems, "; ".join(problems)
