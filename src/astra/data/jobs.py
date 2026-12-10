"""DuckDB-backed persistence for API optimization jobs.

Jobs are stored next to trajectories in the same database, so job status and
results survive server restarts. A job that was still ``queued`` or ``running``
when the server stopped can never finish (its background task died with the
process); :meth:`JobStore.recover_interrupted` marks such jobs ``failed`` at
startup so clients polling them get a definitive answer.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import duckdb

ACTIVE_STATUSES: tuple[str, ...] = ("queued", "running")
INTERRUPTED_ERROR = "Interrupted: the server stopped before this job finished. Resubmit it."

# Columns stored as JSON text and decoded on read.
_JSON_FIELDS = ("result",)
_COLUMNS = (
    "job_id",
    "status",
    "mission_yaml",
    "mission_id",
    "result",
    "best_trajectory_id",
    "run_id",
    "error",
)


class JobStore:
    """Persist optimization job state in DuckDB.

    Thread-safe: every operation runs on its own cursor under a lock, because
    background optimization tasks update jobs from worker threads while request
    handlers read them.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS jobs (
        job_id VARCHAR PRIMARY KEY,
        status VARCHAR NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        mission_yaml VARCHAR,
        mission_id VARCHAR,
        result VARCHAR,
        best_trajectory_id VARCHAR,
        run_id VARCHAR,
        error VARCHAR
    );
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self._conn = conn
        self._lock = threading.Lock()
        with self._lock:
            self._conn.cursor().execute(self.SCHEMA)

    def create(self, job_id: str, mission_yaml: str, status: str = "queued") -> dict[str, Any]:
        """Insert a new job and return it."""
        with self._lock:
            self._conn.cursor().execute(
                "INSERT INTO jobs (job_id, status, mission_yaml) VALUES (?, ?, ?)",
                [job_id, status, mission_yaml],
            )
        job = self.get(job_id)
        assert job is not None
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Return the job as a dict (``None`` fields omitted), or ``None`` if unknown."""
        with self._lock:
            row = (
                self._conn.cursor()
                .execute(f"SELECT {', '.join(_COLUMNS)} FROM jobs WHERE job_id = ?", [job_id])
                .fetchone()
            )
        if row is None:
            return None
        job: dict[str, Any] = {}
        for key, value in zip(_COLUMNS, row):
            if value is None:
                continue
            job[key] = json.loads(value) if key in _JSON_FIELDS else value
        return job

    def update(self, job_id: str, /, **fields: object) -> None:
        """Update stored fields of a job. Unknown field names raise ``ValueError``."""
        unknown = set(fields) - set(_COLUMNS[1:])
        if unknown:
            raise ValueError(f"Unknown job fields: {sorted(unknown)}")
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [
            json.dumps(v, default=str) if k in _JSON_FIELDS and v is not None else v
            for k, v in fields.items()
        ]
        with self._lock:
            self._conn.cursor().execute(
                f"UPDATE jobs SET {assignments}, updated_at = CURRENT_TIMESTAMP WHERE job_id = ?",
                [*values, job_id],
            )

    def count_active(self) -> int:
        """Number of jobs that are queued or running."""
        with self._lock:
            row = (
                self._conn.cursor()
                .execute("SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)", list(ACTIVE_STATUSES))
                .fetchone()
            )
        return int(row[0]) if row else 0

    def recover_interrupted(self) -> int:
        """Mark jobs left queued/running by a previous server process as failed.

        Call once at startup, before accepting requests. Returns the number of
        jobs marked failed.
        """
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN (?, ?)", list(ACTIVE_STATUSES)
            ).fetchone()
            n = int(row[0]) if row else 0
            if n:
                cur.execute(
                    """UPDATE jobs SET status = 'failed', error = ?,
                       updated_at = CURRENT_TIMESTAMP WHERE status IN (?, ?)""",
                    [INTERRUPTED_ERROR, *ACTIVE_STATUSES],
                )
        return n
