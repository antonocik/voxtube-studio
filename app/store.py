"""SQLite-backed job store (safe across the worker threads and the API threads)."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_LOG_LINES = 400

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    status      TEXT NOT NULL,
    stage       TEXT,
    progress    REAL NOT NULL DEFAULT 0,
    version     INTEGER NOT NULL DEFAULT 0,
    spec        TEXT NOT NULL,
    result      TEXT,
    error       TEXT,
    logs        TEXT NOT NULL DEFAULT '[]',
    pid         INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_created_idx ON jobs(created_at DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError):
        return True
    return True


@dataclass
class JobRecord:
    id: str
    status: str
    stage: str | None
    progress: float
    version: int
    created_at: str
    updated_at: str
    spec: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None
    logs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "spec": self.spec,
            "result": self.result,
            "error": self.error,
            "logs": self.logs,
        }


class JobStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as conn:
            conn.executescript(SCHEMA)
            try:
                conn.execute("ALTER TABLE jobs ADD COLUMN pid INTEGER")
            except sqlite3.OperationalError:
                pass

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            self._local.conn = conn
        return conn

    # --- writes ----------------------------------------------------------
    def create(self, spec: dict[str, Any]) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        now = _now()
        self._conn().execute(
            "INSERT INTO jobs (id, created_at, updated_at, status, stage, progress, version, spec, logs)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (job_id, now, now, "queued", "queued", 0.0, 0, json.dumps(spec), "[]"),
        )
        return self.get(job_id)

    def update(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "stage", "progress", "result", "error"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        sets, values = [], []
        for key, value in updates.items():
            sets.append(f"{key} = ?")
            values.append(json.dumps(value) if key in {"result"} else value)
        sets.append("updated_at = ?")
        values.append(_now())
        values.append(job_id)
        self._conn().execute(
            f"UPDATE jobs SET {', '.join(sets)}, version = version + 1 WHERE id = ?", values
        )

    def append_log(self, job_id: str, message: str, level: str = "info") -> None:
        entry = {"t": _now(), "level": level, "message": message}
        conn = self._conn()
        row = conn.execute("SELECT logs FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return
        logs = json.loads(row["logs"] or "[]")
        logs.append(entry)
        if len(logs) > MAX_LOG_LINES:
            logs = logs[-MAX_LOG_LINES:]
        conn.execute(
            "UPDATE jobs SET logs = ?, updated_at = ?, version = version + 1 WHERE id = ?",
            (json.dumps(logs), _now(), job_id),
        )

    def delete(self, job_id: str) -> None:
        self._conn().execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    # --- reads -----------------------------------------------------------
    def get(self, job_id: str) -> JobRecord | None:
        row = self._conn().execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def list(self, limit: int = 50) -> list[JobRecord]:
        rows = self._conn().execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count_active(self) -> int:
        row = self._conn().execute(
            "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')"
        ).fetchone()
        return int(row["n"])

    def claim(self, job_id: str) -> None:
        """Mark a job as running and record the owning process."""
        self._conn().execute(
            "UPDATE jobs SET status='running', pid=?, updated_at=?, version=version+1 WHERE id=?",
            (os.getpid(), _now(), job_id),
        )

    def mark_orphans_failed(self) -> int:
        """Fail jobs whose owning process is gone (server restart, crash, kill -9)."""
        rows = self._conn().execute(
            "SELECT id, pid FROM jobs WHERE status IN ('queued','running')"
        ).fetchall()
        orphans = [row["id"] for row in rows if not _pid_alive(row["pid"])]
        if not orphans:
            return 0
        placeholders = ",".join("?" for _ in orphans)
        self._conn().execute(
            f"UPDATE jobs SET status='failed', stage='interrupted',"
            f" error=COALESCE(error, 'the process running this job is gone'),"
            f" updated_at=?, version=version+1 WHERE id IN ({placeholders})",
            (_now(), *orphans),
        )
        return len(orphans)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            id=row["id"],
            status=row["status"],
            stage=row["stage"],
            progress=row["progress"],
            version=row["version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            spec=json.loads(row["spec"]),
            result=json.loads(row["result"]) if row["result"] else None,
            error=row["error"],
            logs=json.loads(row["logs"] or "[]"),
        )
