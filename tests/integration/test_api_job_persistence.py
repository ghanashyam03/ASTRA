"""Jobs must survive an API server restart, and unfinished jobs must not hang forever."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from astra.data.jobs import INTERRUPTED_ERROR


def test_jobs_persist_across_restart(tmp_path: Path) -> None:
    from astra.api import dependencies as deps
    from astra.api.app import app

    db_path = str(tmp_path / "astra.duckdb")
    original = getattr(app.state, "db_path", None)
    app.state.db_path = db_path
    try:
        # First server process: one finished job and one that never finished.
        with TestClient(app):
            jobs = deps.get_job_store()
            jobs.create("finished", "mission: x")
            jobs.update("finished", status="complete", result={"n_evaluations": 3})
            jobs.create("unfinished", "mission: y")
            jobs.update("unfinished", status="running")

        # Second server process on the same database.
        with TestClient(app) as client:
            done = client.get("/v1/missions/finished/status")
            assert done.status_code == 200
            assert done.json()["status"] == "complete"

            result = client.get("/v1/missions/finished/result")
            assert result.status_code == 200
            assert result.json()["result"] == {"n_evaluations": 3}

            interrupted = client.get("/v1/missions/unfinished/status")
            assert interrupted.status_code == 200
            assert interrupted.json()["status"] == "failed"
            job = deps.get_job_store().get("unfinished")
            assert job is not None
            assert job["error"] == INTERRUPTED_ERROR
    finally:
        if original is None:
            del app.state.db_path
        else:
            app.state.db_path = original
