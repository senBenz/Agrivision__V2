import math
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from agentops.shared.contracts.dataset_ref import DatasetRef
from agentops.shared.contracts.model_ref import ModelRef


class CheckResult(BaseModel):
    """Outcome of one QA check (metrics, regression, fairness, drift, model tests)."""

    name: str
    passed: bool
    skipped: bool = False  # True when the check could not run (e.g. no sensitive columns); reason goes in details
    details: dict[str, Any] = {}


class QAReport(BaseModel):
    """Output of the QA agent, input of the Quality Gate.

    `metrics` is a flat dict whose keys match the metric names in gate_rules.yaml.
    """

    model: ModelRef
    dataset: DatasetRef
    metrics: dict[str, float]
    checks: list[CheckResult] = []
    summary: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("metrics")
    @classmethod
    def _metrics_are_finite(cls, metrics: dict[str, float]) -> dict[str, float]:
        bad = [name for name, value in metrics.items() if not math.isfinite(value)]
        if bad:
            raise ValueError(f"non-finite metric values: {bad}")
        return metrics

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)
