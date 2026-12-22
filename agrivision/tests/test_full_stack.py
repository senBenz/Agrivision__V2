"""The whole platform on the running compose stack, with real leaf photos and the real model.

    cd agrivision/backend && uv run pytest ../tests -q
"""

import subprocess
import sys
import time
import uuid
from pathlib import Path

import boto3
import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from demo_photos import SETS, build  # noqa: E402

API, MAIL = "http://localhost:3000/api", "http://localhost:8025/api/v1"  # through the web server, like a browser


@pytest.fixture(scope="module")
def photos(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("demo")
    build(folder)
    return folder


@pytest.fixture(scope="module")
def bucket():
    env = dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines()
               if "=" in line and not line.startswith("#"))
    s3 = boto3.resource("s3", endpoint_url="http://localhost:9000", region_name="us-east-1",
                        aws_access_key_id=env["MINIO_USER"], aws_secret_access_key=env["MINIO_PASSWORD"])
    return s3.Bucket("bucket-agrivision")


def analyse(folder: Path) -> tuple[str, dict]:
    """Returns the farmer's address and the finished report."""
    email = f"{uuid.uuid4().hex}@example.com"
    with httpx.Client(base_url=API, timeout=30) as http:
        token = http.post("/analyses", json={"email": email}).raise_for_status().json()["token"]
        for path in sorted(folder.iterdir()):
            http.post(f"/analyses/{token}/images", files={"image": (path.name, path.read_bytes())}).raise_for_status()
        http.post(f"/analyses/{token}/start").raise_for_status()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            view = http.get(f"/analyses/{token}").json()
            if view["state"] in ("done", "failed"):
                assert view["state"] == "done", view["error"]
                return email, view
            time.sleep(0.5)
    raise AssertionError(f"not finished in time: {view['state']}")


def emails(address: str) -> list[dict]:
    return httpx.get(f"{MAIL}/search", params={"query": f"to:{address}"}).json()["messages"]


@pytest.mark.parametrize("name,risk", [("healthy", "low"), ("outbreak", "high"), ("severe", "high"), ("mixed", None)])
def test_demo_set(photos, bucket, name, risk):
    before = {o.key for o in bucket.objects.all()}  # may include someone's unfinished upload
    address, view = analyse(photos / name)
    summary = view["summary"]
    assert summary["total"] == sum(SETS[name].values())
    assert summary["healthy"] + summary["diseased"] + summary["uncertain"] + summary["refused"] == summary["total"]
    if risk:
        assert view["risk"] == risk
    assert view["model_version"] == 2

    new = {o.key for o in bucket.objects.all()} - before
    kept = {key for key in new if key.startswith("high-risk/")}
    shown = [p for p in view["photos"] if p["image"]]
    assert len(kept) == len(shown)
    assert new == kept  # nothing of this analysis is left in tmp/

    if view["risk"] == "high":
        alerts = {(a["crop"], a["disease"]) for a in summary["alerts"]}
        assert {(p["crop"], p["disease"]) for p in shown} == alerts
        [message] = emails(address)
        full = httpx.get(f"{MAIL}/message/{message['ID']}").json()
        assert len(full["Inline"]) == min(len(shown), 5)
    else:
        assert not shown and emails(address) == []


def test_report_without_the_llm(photos):
    compose = ["docker", "compose", "up", "-d", "--no-deps", "worker"]
    subprocess.run(["env", "OLLAMA_URL=http://127.0.0.1:1", *compose], cwd=ROOT, check=True, capture_output=True)
    try:
        _, view = analyse(photos / "severe")
        assert view["risk"] == "high" and view["report"]["written_by"] == "template"
        assert "late blight" in view["report"]["explanation"]
    finally:
        subprocess.run(compose, cwd=ROOT, check=True, capture_output=True)
