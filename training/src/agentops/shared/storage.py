"""Object storage behind one small interface.

S3Storage talks to MinIO (any S3 API) with the calling agent's own credentials,
so MinIO policies decide what each agent may read or write. LocalStorage keeps
the same layout in a folder, for tests and CI.

Buckets:
    raw       new datasets dropped by users           (data agent reads)
    datasets  cleaned, versioned datasets              (data writes, training/qa read)
    registry  models + metadata + production pointer   (training writes, qa reads, release updates pointer)
    reports   QA reports, gate decisions, release reports
"""

import io
import json
import shutil
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

RAW, DATASETS, REGISTRY, REPORTS = "raw", "datasets", "registry", "reports"
BUCKETS = (RAW, DATASETS, REGISTRY, REPORTS)


class ObjectNotFound(KeyError):
    pass


class Storage(Protocol):
    def put_bytes(self, bucket: str, key: str, data: bytes) -> None: ...
    def get_bytes(self, bucket: str, key: str) -> bytes: ...
    def exists(self, bucket: str, key: str) -> bool: ...
    def list_keys(self, bucket: str, prefix: str = "") -> list[str]: ...
    def upload_file(self, bucket: str, key: str, path: Path) -> None: ...
    def download_file(self, bucket: str, key: str, path: Path) -> None: ...


class _Helpers:
    """JSON and CSV helpers on top of put_bytes / get_bytes."""

    def put_json(self, bucket: str, key: str, value: Any) -> None:
        self.put_bytes(bucket, key, json.dumps(value, indent=2, default=str).encode())

    def get_json(self, bucket: str, key: str) -> Any:
        return json.loads(self.get_bytes(bucket, key))

    def put_frame(self, bucket: str, key: str, frame: pd.DataFrame) -> None:
        self.put_bytes(bucket, key, frame.to_csv(index=False).encode())

    def get_frame(self, bucket: str, key: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.get_bytes(bucket, key)))


class LocalStorage(_Helpers):
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _path(self, bucket: str, key: str) -> Path:
        path = (self.root / bucket / key).resolve()
        if not path.is_relative_to(self.root / bucket):
            raise ValueError(f"key escapes bucket: {key}")
        return path

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        path = self._path(bucket, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        path = self._path(bucket, key)
        if not path.is_file():
            raise ObjectNotFound(f"{bucket}/{key}")
        return path.read_bytes()

    def exists(self, bucket: str, key: str) -> bool:
        return self._path(bucket, key).is_file()

    def list_keys(self, bucket: str, prefix: str = "") -> list[str]:
        base = self.root / bucket
        if not base.exists():
            return []
        keys = (p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))

    def upload_file(self, bucket: str, key: str, path: Path) -> None:
        target = self._path(bucket, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def download_file(self, bucket: str, key: str, path: Path) -> None:
        source = self._path(bucket, key)
        if not source.is_file():
            raise ObjectNotFound(f"{bucket}/{key}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)


class S3Storage(_Helpers):
    def __init__(self, endpoint_url: str, access_key: str, secret_key: str, region: str = "us-east-1"):
        import boto3  # imported here so tests and CI do not need it configured

        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=bucket, Key=key, Body=data)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        try:
            return self._client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except self._client.exceptions.NoSuchKey as error:
            raise ObjectNotFound(f"{bucket}/{key}") from error

    def exists(self, bucket: str, key: str) -> bool:
        try:
            self._client.head_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False

    def list_keys(self, bucket: str, prefix: str = "") -> list[str]:
        keys: list[str] = []
        for page in self._client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)

    def upload_file(self, bucket: str, key: str, path: Path) -> None:
        self._client.upload_file(str(path), bucket, key)  # multipart, streamed from disk

    def download_file(self, bucket: str, key: str, path: Path) -> None:
        if not self.exists(bucket, key):
            raise ObjectNotFound(f"{bucket}/{key}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(bucket, key, str(path))


def storage_for(agent: str):
    """Storage handle for one agent, using that agent's own MinIO credentials."""
    from agentops.shared.settings import get_settings

    settings = get_settings()
    if settings.storage_backend == "local":
        return LocalStorage(settings.local_storage_dir)
    access, secret = settings.credentials_for(agent)
    return S3Storage(settings.s3_endpoint_url, access, secret, settings.s3_region)
