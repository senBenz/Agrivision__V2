from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field


class Decision(str, Enum):
    REJECTED = "rejected"    # a blocking rule failed: the model cannot be promoted
    LOW_RISK = "low_risk"    # every rule passed
    HIGH_RISK = "high_risk"  # only review rules failed: a human must look closely


class RuleResult(BaseModel):
    name: str
    metric: str
    passed: bool
    actual: float | None
    expected: str
    severity: str


class GateDecision(BaseModel):
    """Output of the quality gate. Never a deployment order: Release also needs a human approval."""

    decision: Decision
    results: list[RuleResult]
    rules_version: int
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def requires_human_approval(self) -> bool:
        return self.decision is not Decision.REJECTED
