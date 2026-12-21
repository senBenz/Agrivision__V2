"""Model registry stored in MinIO (bucket `registry`).

    registry/<model>/v<N>/model.joblib     the fitted scikit-learn pipeline
    registry/<model>/v<N>/metadata.json    dataset, code version, metrics, author, ...
    registry/<model>/production.json       which version is live (written by the release agent only)
"""

import io
import re
from datetime import UTC, datetime
from typing import Any

import joblib

from agentops.shared.storage import REGISTRY, ObjectNotFound


class ModelRegistry:
    def __init__(self, storage, model_name: str):
        self.storage = storage
        self.model_name = model_name

    def _key(self, *parts: str) -> str:
        return "/".join((self.model_name, *parts))

    def list_versions(self) -> list[int]:
        versions = {
            int(match.group(1))
            for key in self.storage.list_keys(REGISTRY, self.model_name + "/")
            if (match := re.search(r"/v(\d+)/metadata\.json$", key))
        }
        return sorted(versions)

    def register(self, model: Any, metadata: dict) -> int:
        version = (self.list_versions() or [0])[-1] + 1
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        self.storage.put_bytes(REGISTRY, self._key(f"v{version}", "model.joblib"), buffer.getvalue())
        record = {
            **metadata,
            "model_name": self.model_name,
            "version": version,
            "registered_at": datetime.now(UTC).isoformat(),
        }
        # metadata last: a version only "exists" once its metadata is written
        self.storage.put_json(REGISTRY, self._key(f"v{version}", "metadata.json"), record)
        return version

    def metadata(self, version: int) -> dict:
        return self.storage.get_json(REGISTRY, self._key(f"v{version}", "metadata.json"))

    def model_bytes(self, version: int) -> bytes:
        return self.storage.get_bytes(REGISTRY, self._key(f"v{version}", "model.joblib"))

    def load_model(self, version: int) -> Any:
        return joblib.load(io.BytesIO(self.model_bytes(version)))

    def production(self) -> dict | None:
        try:
            return self.storage.get_json(REGISTRY, self._key("production.json"))
        except ObjectNotFound:
            return None

    def set_production(self, version: int, info: dict) -> None:
        record = {**info, "version": version, "promoted_at": datetime.now(UTC).isoformat()}
        self.storage.put_json(REGISTRY, self._key("production.json"), record)
