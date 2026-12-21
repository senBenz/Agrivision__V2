"""Run records (SQLite) read by the UI: status and the full state of each pipeline run."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

STATUSES = ("running", "waiting_approval", "rejected", "deployed", "rolled_back", "failed", "completed")


class RunStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, mode TEXT, dataset_key TEXT, status TEXT,
                    created_at TEXT, updated_at TEXT, state TEXT)"""
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def create(self, run_id: str, mode: str, dataset_key: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, 'running', ?, ?, '{}')",
                (run_id, mode, dataset_key, now, now),
            )

    def update(self, run_id: str, status: str | None = None, state: dict | None = None) -> None:
        if status is not None and status not in STATUSES:
            raise ValueError(f"unknown status '{status}'")
        with self._connect() as db:
            if status is not None:
                db.execute("UPDATE runs SET status = ? WHERE run_id = ?", (status, run_id))
            if state is not None:
                db.execute("UPDATE runs SET state = ? WHERE run_id = ?", (json.dumps(state, default=str), run_id))
            db.execute("UPDATE runs SET updated_at = ? WHERE run_id = ?", (datetime.now(UTC).isoformat(), run_id))

    def get(self, run_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, limit: int = 50) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(row) for row in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        record = dict(row)
        record["state"] = json.loads(record["state"] or "{}")
        return record
