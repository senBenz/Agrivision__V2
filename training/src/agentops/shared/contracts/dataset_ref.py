from pydantic import BaseModel, model_validator


class DatasetRef(BaseModel):
    """Points to a dataset in object storage (MinIO). Produced by the Data agent."""

    bucket: str
    key: str  # test split, e.g. "plantvillage/<version>/test.tar"
    target_column: str
    sensitive_columns: list[str] = []  # columns used for fairness checks (gender, age, ...)
    reference_key: str | None = None  # training split in the same bucket, used as drift reference
    validation_key: str | None = None  # validation split (early stopping, tuning), never used by QA
    version: str | None = None

    @model_validator(mode="after")
    def _target_is_not_sensitive(self) -> "DatasetRef":
        if self.target_column in self.sensitive_columns:
            raise ValueError(f"target column '{self.target_column}' cannot be a sensitive column")
        return self
