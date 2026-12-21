"""Apply the declarative rules of config/gate_rules.yaml to a QA report's metrics.

Deterministic on purpose: the promotion decision must be reproducible and explainable,
so no LLM takes part in it.
"""

import operator
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ValidationError

from agentops.shared.contracts import Decision, GateDecision, RuleResult

OPERATORS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}


class Rule(BaseModel):
    name: str
    metric: str
    op: Literal[">=", "<=", ">", "<", "=="]
    value: float
    severity: Literal["block", "review"] = "block"
    when_missing: Literal["pass", "fail"] = "fail"


class RuleSet(BaseModel):
    version: int
    rules: list[Rule]


def load_rules(path: str | Path) -> RuleSet:
    try:
        return RuleSet.model_validate(yaml.safe_load(Path(path).read_text()))
    except ValidationError as error:
        raise ValueError(f"invalid gate rules in {path}: {error}") from error


def evaluate(metrics: dict[str, float], rules: RuleSet) -> GateDecision:
    results = []
    for rule in rules.rules:
        actual = metrics.get(rule.metric)
        if actual is None:
            passed = rule.when_missing == "pass"
        else:
            passed = OPERATORS[rule.op](actual, rule.value)
        results.append(RuleResult(name=rule.name, metric=rule.metric, passed=passed, actual=actual,
                                  expected=f"{rule.op} {rule.value:g}", severity=rule.severity))

    failed = [result for result in results if not result.passed]
    if any(result.severity == "block" for result in failed):
        decision = Decision.REJECTED
    elif failed:
        decision = Decision.HIGH_RISK
    else:
        decision = Decision.LOW_RISK
    return GateDecision(decision=decision, results=results, rules_version=rules.version)
