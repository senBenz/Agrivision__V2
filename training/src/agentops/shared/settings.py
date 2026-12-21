"""Configuration, read from environment variables (prefix AGENTOPS_) or a .env file.

Defaults run everything locally with no external service: storage in ./var/storage,
MLflow files in ./mlruns, LLM optional. docker-compose / CI override them.
"""

import getpass
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic_settings import BaseSettings, SettingsConfigDict

AGENTS = ("data", "training", "qa", "gate", "release", "ui")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTOPS_", env_file=".env", extra="ignore")

    # where runtime files live (run database, local storage, LangGraph checkpoints)
    state_dir: Path = Path("var")

    # object storage: "local" folder for tests/CI, "s3" for MinIO
    storage_backend: Literal["local", "s3"] = "local"
    s3_endpoint_url: str = "http://localhost:9000"
    s3_region: str = "us-east-1"

    # experiment tracking (None = local ./mlruns folder)
    mlflow_tracking_uri: str | None = None

    # LLM used by the agents for their decisions; pipeline falls back to rules without it
    llm_enabled: bool = True
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    llm_timeout_seconds: float = 120.0

    model_name: str = "crop-disease"
    # PlantVillage split (scripts/split_plantvillage.py): keep it outside iCloud-synced folders
    data_dir: Path = Path.home() / "datasets" / "plantvillage"
    author: str = os.environ.get("GIT_AUTHOR_NAME") or getpass.getuser()
    notify_webhook_url: str | None = None

    # Kubernetes: only the release agent reads these
    kube_context: str = "minikube"
    kube_namespace: str = "agentops"
    kube_cluster: Literal["minikube", "kind"] = "minikube"
    image_registry: str = "localhost:5000"

    @property
    def local_storage_dir(self) -> Path:
        return self.state_dir / "storage"

    def credentials_for(self, agent: str) -> tuple[str, str]:
        """Each agent has its own MinIO user: AGENTOPS_<AGENT>_ACCESS_KEY / _SECRET_KEY."""
        if agent not in AGENTS:
            raise ValueError(f"unknown agent '{agent}'")
        prefix = f"AGENTOPS_{agent.upper()}_"
        env_file = self.model_config.get("env_file")
        file_values = dotenv_values(env_file) if env_file and Path(env_file).is_file() else {}

        def lookup(name: str) -> str | None:  # environment first, then .env, like the other settings
            return os.environ.get(name) or file_values.get(name)

        access, secret = lookup(prefix + "ACCESS_KEY"), lookup(prefix + "SECRET_KEY")
        if not access or not secret:
            raise RuntimeError(f"missing {prefix}ACCESS_KEY / {prefix}SECRET_KEY for the {agent} agent")
        return access, secret


@lru_cache
def get_settings() -> Settings:
    return Settings()
