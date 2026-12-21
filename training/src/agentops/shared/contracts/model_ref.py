from enum import Enum

from pydantic import BaseModel


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class ModelRef(BaseModel):
    """Points to a trained model in the registry. Produced by Training, consumed by QA and Release."""

    model_uri: str  # e.g. "models:/churn/3" or "runs:/<run_id>/model"
    task_type: TaskType
    run_id: str | None = None
    version: str | None = None
