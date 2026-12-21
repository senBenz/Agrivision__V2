import pytest
import yaml

from agentops.gate.engine import evaluate, load_rules
from agentops.shared.contracts import Decision

RULES = {
    "version": 3,
    "rules": [
        {"name": "min_accuracy", "metric": "accuracy", "op": ">=", "value": 0.8, "severity": "block"},
        {"name": "no_regression", "metric": "accuracy_delta_vs_prod", "op": ">=", "value": -0.01,
         "severity": "block", "when_missing": "pass"},
        {"name": "fairness", "metric": "demographic_parity_diff", "op": "<=", "value": 0.1, "severity": "review"},
    ],
}


@pytest.fixture
def rules(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(RULES))
    return load_rules(path)


def test_all_rules_pass_is_low_risk(rules):
    decision = evaluate({"accuracy": 0.85, "accuracy_delta_vs_prod": 0.01, "demographic_parity_diff": 0.05}, rules)

    assert decision.decision is Decision.LOW_RISK
    assert decision.rules_version == 3
    assert all(result.passed for result in decision.results)


def test_failed_block_rule_rejects(rules):
    decision = evaluate({"accuracy": 0.7, "demographic_parity_diff": 0.05}, rules)

    assert decision.decision is Decision.REJECTED
    assert [r.name for r in decision.results if not r.passed] == ["min_accuracy"]


def test_failed_review_rule_is_high_risk(rules):
    decision = evaluate({"accuracy": 0.85, "demographic_parity_diff": 0.3}, rules)

    assert decision.decision is Decision.HIGH_RISK


def test_missing_metric_fails_unless_rule_allows_it(rules):
    decision = evaluate({"accuracy": 0.85}, rules)  # no delta (first model), no fairness metric

    by_name = {r.name: r for r in decision.results}
    assert by_name["no_regression"].passed and by_name["no_regression"].actual is None
    assert not by_name["fairness"].passed
    assert decision.decision is Decision.HIGH_RISK


def test_every_non_rejected_decision_needs_a_human(rules):
    low = evaluate({"accuracy": 0.9, "demographic_parity_diff": 0.0}, rules)
    rejected = evaluate({"accuracy": 0.1}, rules)

    assert low.requires_human_approval is True
    assert rejected.requires_human_approval is False


def test_invalid_rules_file_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "rules": [{"name": "x", "metric": "a", "op": "~", "value": 1}]}))

    with pytest.raises(ValueError):
        load_rules(path)


def test_project_rules_file_loads():
    assert load_rules("config/gate_rules.yaml").rules


def test_project_rules_weak_class_is_review_not_block():
    rules = load_rules("config/gate_rules.yaml")
    good = {"accuracy": 0.96, "f1": 0.95, "min_class_recall": 0.9, "expected_calibration_error": 0.03,
            "pytest_failed": 0, "drifted_columns_share": 0.0}
    assert evaluate(good, rules).decision is Decision.LOW_RISK
    assert evaluate({**good, "min_class_recall": 0.6}, rules).decision is Decision.HIGH_RISK
    assert evaluate({**good, "min_class_recall": 0.4}, rules).decision is Decision.REJECTED
    assert evaluate({**good, "accuracy": 0.85}, rules).decision is Decision.REJECTED
