"""Command line: agentops <command>.

    seed                          upload the PlantVillage pipeline batch and platform fingerprints (raw bucket)
    run <raw key> [--mode M] [--training-config JSON]
                                  run the pipeline until the quality gate / human approval
    decide <run id> --approve|--reject --by NAME [--comment TEXT]
    status <run id>               print a run's status and events
    ui [--port 8501]              start the web interface
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from agentops.agents.data.schema import PLATFORM_FINGERPRINTS_KEY
from agentops.shared.storage import RAW, storage_for

ROOT = Path(__file__).resolve().parents[2]
BATCH_KEY = "plantvillage/batch_1.tar"


def seed(storage, data_dir: Path) -> list[str]:
    """Upload <data_dir>/pipeline as one tar batch, and the platform fingerprints. The platform
    images themselves are never uploaded: the pipeline must not see them."""
    from agentops.agents.data.images import ArchiveWriter

    pipeline = Path(data_dir) / "pipeline"
    if not pipeline.is_dir():
        raise SystemExit(f"{pipeline} not found: run `uv run --group data python scripts/split_plantvillage.py` first")
    with tempfile.TemporaryDirectory(prefix="agentops-seed-") as tmp:
        batch = Path(tmp) / "batch.tar"
        with ArchiveWriter(batch) as archive:
            for path in sorted(pipeline.glob("*/*")):
                if path.is_file():
                    archive.add(f"{path.parent.name}/{path.name}", path.read_bytes())
        storage.upload_file(RAW, BATCH_KEY, batch)
    uploaded = [f"{RAW}/{BATCH_KEY}"]
    fingerprints = Path(data_dir) / "platform_fingerprints.txt"
    if fingerprints.is_file():
        storage.upload_file(RAW, PLATFORM_FINGERPRINTS_KEY, fingerprints)
        uploaded.append(f"{RAW}/{PLATFORM_FINGERPRINTS_KEY}")
    return uploaded


def parse_training_config(text: str):
    """--training-config: a JSON object of ModelConfig fields; the others come from DEFAULT_CONFIG."""
    import json

    from pydantic import ValidationError

    from agentops.agents.training.pipeline import DEFAULT_CONFIG, ModelConfig

    try:
        fields = json.loads(text)
    except json.JSONDecodeError as error:
        raise SystemExit(f"--training-config is not valid JSON: {error}") from None
    try:
        return ModelConfig(**(DEFAULT_CONFIG.model_dump() | fields))
    except (ValidationError, TypeError) as error:
        raise SystemExit(f"--training-config: {error}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentops")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("seed")
    run = commands.add_parser("run")
    run.add_argument("raw_key")
    run.add_argument("--mode", choices=["agentic", "classic"], default="agentic")
    run.add_argument("--training-config", help='JSON of training settings, e.g. \'{"fine_tune_layers": 30}\'')
    decide = commands.add_parser("decide")
    decide.add_argument("run_id")
    choice = decide.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    decide.add_argument("--by", required=True)
    decide.add_argument("--comment", default="")
    status = commands.add_parser("status")
    status.add_argument("run_id")
    ui = commands.add_parser("ui")
    ui.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)

    if args.command == "seed":
        from agentops.shared.settings import get_settings

        for key in seed(storage_for("ui"), get_settings().data_dir):
            print(f"uploaded {key}")
        return 0

    if args.command == "ui":
        import uvicorn
        uvicorn.run("agentops.ui.app:app", host="127.0.0.1", port=args.port)
        return 0

    from agentops.wiring import build_pipeline
    pipeline = build_pipeline()

    if args.command == "run":
        if args.training_config:
            pipeline.deps.training_config = parse_training_config(args.training_config)
        run_id = pipeline.start(args.raw_key, mode=args.mode)
        record = pipeline.deps.runstore.get(run_id)
        _print(record)
        return 0 if record["status"] in ("waiting_approval", "deployed") else 1

    if args.command == "decide":
        pipeline.decide(args.run_id, approved=args.approve, by=args.by, comment=args.comment)
        record = pipeline.deps.runstore.get(args.run_id)
        _print(record)
        return 0 if record["status"] in ("deployed", "rejected") else 1

    record = pipeline.deps.runstore.get(args.run_id)
    if record is None:
        print(f"unknown run {args.run_id}", file=sys.stderr)
        return 1
    _print(record)
    return 0


def _print(record: dict) -> None:
    print(f"run {record['run_id']} [{record['mode']}] {record['status']}")
    for event in record["state"].get("events", []):
        print(f"  {event['agent']:<9} {event['level']:<5} {event['seconds']:>6.1f}s  {event['message']}")
    gate = record["state"].get("gate")
    if gate:
        failed = [r["name"] for r in gate["results"] if not r["passed"]]
        print(f"  gate decision: {gate['decision']}" + (f" (failed: {', '.join(failed)})" if failed else ""))
    if record["state"].get("error"):
        print(f"  error: {record['state']['error']}")
    if record["state"].get("stats"):
        print("  stats: " + json.dumps(record["state"]["stats"]))


if __name__ == "__main__":
    sys.exit(main())
