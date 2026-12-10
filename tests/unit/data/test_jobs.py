"""Unit tests for the DuckDB-backed API job store."""

from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import pytest

from astra.data.jobs import INTERRUPTED_ERROR, JobStore


@pytest.fixture
def store() -> JobStore:
    return JobStore(duckdb.connect(":memory:"))


def test_create_and_get(store: JobStore) -> None:
    job = store.create("j1", "mission: x")
    assert job == {"job_id": "j1", "status": "queued", "mission_yaml": "mission: x"}
    assert store.get("missing") is None


def test_update_round_trips_json_result(store: JobStore) -> None:
    store.create("j1", "mission: x")
    result = {"n_evaluations": 10, "pareto_front": [{"dv": 6.27}], "converged": True}
    store.update("j1", status="complete", result=result, mission_id="m", run_id="r")

    job = store.get("j1")
    assert job is not None
    assert job["status"] == "complete"
    assert job["result"] == result
    assert job["mission_id"] == "m"
    assert job["run_id"] == "r"


def test_update_rejects_unknown_fields(store: JobStore) -> None:
    store.create("j1", "mission: x")
    with pytest.raises(ValueError, match="Unknown job fields"):
        store.update("j1", job_id="other")
    with pytest.raises(ValueError, match="Unknown job fields"):
        store.update("j1", colour="red")


def test_count_active_and_recover_interrupted(store: JobStore) -> None:
    store.create("queued", "y")
    store.create("running", "y")
    store.update("running", status="running")
    store.create("done", "y")
    store.update("done", status="complete")
    assert store.count_active() == 2

    assert store.recover_interrupted() == 2
    assert store.count_active() == 0
    for jid in ("queued", "running"):
        job = store.get(jid)
        assert job is not None
        assert job["status"] == "failed"
        assert job["error"] == INTERRUPTED_ERROR
    done = store.get("done")
    assert done is not None
    assert done["status"] == "complete"
    assert "error" not in done
    assert store.recover_interrupted() == 0


def test_jobs_survive_reopening_the_database(tmp_path: Path) -> None:
    db = tmp_path / "astra.duckdb"
    conn = duckdb.connect(str(db))
    first = JobStore(conn)
    first.create("j1", "mission: x")
    first.update("j1", status="complete", result={"best": 1.5})
    conn.close()

    conn2 = duckdb.connect(str(db))
    try:
        job = JobStore(conn2).get("j1")
        assert job is not None
        assert job["status"] == "complete"
        assert job["result"] == {"best": 1.5}
    finally:
        conn2.close()


def test_concurrent_updates_are_safe(store: JobStore) -> None:
    for i in range(20):
        store.create(f"j{i}", "y")

    def worker(i: int) -> None:
        for _ in range(10):
            store.update(f"j{i}", status="running")
            store.get(f"j{i}")
        store.update(f"j{i}", status="complete")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert store.count_active() == 0
    assert all((store.get(f"j{i}") or {}).get("status") == "complete" for i in range(20))
