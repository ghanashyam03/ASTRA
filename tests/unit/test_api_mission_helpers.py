"""Unit tests for mission-route helpers and replay manifest round-tripping."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from astra.api.routes.missions import _is_same_transfer, _trajectory_from_stored
from astra.data.replay import ReplayManifest
from astra.state.orbital_state import CelestialBody, OrbitalState
from astra.state.trajectory import Maneuver, Trajectory


def _make_trajectory(dep: float, tof_days: float, dv: float) -> Trajectory:
    arr = dep + tof_days * 86400.0
    states = [
        OrbitalState(
            epoch=e, position=np.zeros(3), velocity=np.zeros(3), central_body=CelestialBody.SUN
        )
        for e in (dep, arr)
    ]
    maneuvers = [
        Maneuver(epoch=dep, delta_v=np.array([dv, 0.0, 0.0]), label="TMI"),
        Maneuver(epoch=arr, delta_v=np.array([0.0, 1.0, 0.0]), label="MOI"),
    ]
    return Trajectory(states=states, maneuvers=maneuvers, metadata={"branch": "low"})


def test_trajectory_round_trips_through_stored_json() -> None:
    original = _make_trajectory(1.0e9, 210.0, 3.5)
    rebuilt = _trajectory_from_stored(original.to_dict())

    assert rebuilt.departure_epoch == original.departure_epoch
    assert rebuilt.arrival_epoch == original.arrival_epoch
    assert [m.label for m in rebuilt.maneuvers] == ["TMI", "MOI"]
    assert np.isclose(rebuilt.delta_v_total, original.delta_v_total)
    assert rebuilt.metadata == {"branch": "low"}


def test_same_transfer_detects_duplicates_only() -> None:
    best = _make_trajectory(1.0e9, 210.0, 3.5)

    assert _is_same_transfer(best, _make_trajectory(1.0e9, 210.0, 3.5))
    assert not _is_same_transfer(best, _make_trajectory(1.0e9 + 86400.0, 210.0, 3.5))
    assert not _is_same_transfer(best, _make_trajectory(1.0e9, 220.0, 3.5))
    assert not _is_same_transfer(best, _make_trajectory(1.0e9, 210.0, 3.6))


def test_replay_manifest_preserves_strategy(tmp_path: Path) -> None:
    manifest = ReplayManifest(
        mission_id="m1",
        mission_yaml="mission: test",
        seed=7,
        n_trials=50,
        time_limit_seconds=10.0,
    )
    manifest.extra.update({"strategy": "hybrid", "pretrain": 123})
    path = tmp_path / "manifest.json"
    manifest.save(path)

    loaded = ReplayManifest.load(path)
    assert loaded.extra["strategy"] == "hybrid"
    assert loaded.extra["pretrain"] == 123
    assert loaded.seed == 7
