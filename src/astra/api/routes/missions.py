"""Missions routes for the ASTRA API.

Contains:
- POST /v1/missions/optimize: Submit a mission optimization job.
- GET /v1/missions/{job_id}/status: Check optimization job status.
- GET /v1/missions/{job_id}/result: Get completed optimization job results.
- GET /v1/missions/{job_id}/sensitivity: Run sensitivity analysis on optimized trajectory.
- GET /v1/missions/{job_id}/pareto-metrics: Get Pareto front metrics for optimization run.
- GET /v1/missions/{job_id}/summary: Get a high-level mission summary for a completed job.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException

from astra.api.dependencies import _jobs, get_kernel, get_store
from astra.api.schemas.requests import OptimizeRequest
from astra.api.schemas.responses import (
    JobStatusResponse,
    JobSubmittedResponse,
    MissionSummaryResponse,
)
from astra.dsl.compiler import CompiledMission, compile_mission
from astra.dsl.parser import parse_mission_string
from astra.explainability.engine import explain
from astra.optimization.engine import OptimizationResult, optimize_mission_bayesian
from astra.physics.kernel import PhysicsKernel
from astra.state.mission import mission_summary_from_result
from astra.state.orbital_state import CelestialBody, OrbitalState
from astra.state.trajectory import Maneuver, Trajectory
from astra.visualization.sensitivity import analyze_sensitivity

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["missions"])

# Maximum number of Pareto-front trajectories persisted per optimization job.
_MAX_PARETO_SAVED = 20


def _compile_from_yaml(mission_yaml: str, kernel: PhysicsKernel) -> CompiledMission:
    """Parse and compile a mission YAML string against the loaded kernel (if any)."""
    dsl = parse_mission_string(mission_yaml)
    return compile_mission(dsl, kernel.ephemeris if kernel._kernels_loaded else None)


def _is_same_transfer(a: Trajectory, b: Trajectory) -> bool:
    """True if two trajectories describe the same transfer (same epochs and Δv)."""
    return bool(
        np.isclose(a.departure_epoch, b.departure_epoch, rtol=0.0, atol=1.0)
        and np.isclose(a.duration_days, b.duration_days, rtol=0.0, atol=1e-6)
        and np.isclose(a.delta_v_total, b.delta_v_total, rtol=0.0, atol=1e-9)
    )


def _trajectory_from_stored(td: dict[str, Any]) -> Trajectory:
    """Rebuild a minimal Trajectory (epochs + maneuvers + metadata) from stored JSON."""
    maneuvers = [
        Maneuver(epoch=m["epoch"], delta_v=np.array(m["dv_km_s"]), label=m["label"])
        for m in td["maneuvers"]
    ]
    states = [
        OrbitalState(
            epoch=epoch,
            position=np.zeros(3),
            velocity=np.zeros(3),
            central_body=CelestialBody.SUN,
        )
        for epoch in (td["departure_epoch_j2000"], td["arrival_epoch_j2000"])
    ]
    return Trajectory(states=states, maneuvers=maneuvers, metadata=td.get("metadata", {}))


def _get_job(job_id: str, require_complete: bool = False) -> dict[str, Any]:
    """Look up a job, raising 404 if unknown and 409 if completion is required."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if require_complete and job["status"] != "complete":
        raise HTTPException(status_code=409, detail=f"Job not complete. Status: {job['status']}")
    return job


def _run_optimization(job_id: str, mission_yaml: str) -> None:
    """Background task: parse, compile, optimize, save."""
    store = get_store()
    kernel = get_kernel()
    try:
        _jobs[job_id]["status"] = "running"
        mission = _compile_from_yaml(mission_yaml, kernel)
        result = optimize_mission_bayesian(
            mission,
            kernel,
            n_trials=mission.max_evaluations,
            time_limit=300.0,
            seed=mission.seed,
        )
        result_dict = result.to_dict()

        best_tid = None
        best = result.best_trajectory
        if best is not None:
            trace = explain(
                best,
                mission,
                pareto_front=result.pareto_front,
                ephemeris=kernel.ephemeris if kernel._kernels_loaded else None,
            )
            best_tid = store.save_trajectory(
                best,
                mission.mission_id,
                explanation=trace.to_dict(),
            )
            # Persist the rest of the Pareto front, skipping the best transfer that
            # was already saved so it is not double-counted in Pareto metrics.
            others = [t for t in result.pareto_front if not _is_same_transfer(t, best)]
            for traj in others[: _MAX_PARETO_SAVED - 1]:
                store.save_trajectory(traj, mission.mission_id, feasible=True)

        run_id = store.save_optimization_run(mission.mission_id, result_dict, best_tid)
        _jobs[job_id].update(
            {
                "status": "complete",
                "result": result_dict,
                "best_trajectory_id": best_tid,
                "run_id": run_id,
                "mission_id": mission.mission_id,
                "mission_yaml": mission_yaml,
            }
        )
    except Exception as e:
        logger.exception(f"Optimization job {job_id} failed")
        _jobs[job_id].update({"status": "failed", "error": str(e)})


@router.post("/v1/missions/optimize", status_code=202, response_model=JobSubmittedResponse)
async def optimize_mission(
    request: OptimizeRequest,
    background_tasks: BackgroundTasks,
) -> JobSubmittedResponse:
    """Submit a mission optimization job to run in the background."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "queued", "job_id": job_id, "mission_yaml": request.mission_yaml}
    background_tasks.add_task(_run_optimization, job_id, request.mission_yaml)
    return JobSubmittedResponse(
        job_id=job_id, status="queued", poll_url=f"/v1/missions/{job_id}/status"
    )


@router.get("/v1/missions/{job_id}/status", response_model=JobStatusResponse)
async def mission_status(job_id: str) -> JobStatusResponse:
    """Check the status of a background mission optimization job."""
    job = _get_job(job_id)
    return JobStatusResponse(job_id=job_id, status=job["status"])


@router.get("/v1/missions/{job_id}/result")
async def mission_result(job_id: str) -> dict[str, Any]:
    """Retrieve the output of a completed optimization job."""
    return _get_job(job_id, require_complete=True)


@router.get("/v1/missions/{job_id}/sensitivity")
async def mission_sensitivity(job_id: str) -> dict[str, Any]:
    """Compute departure epoch and TOF sensitivity for the best trajectory of a job."""
    job = _get_job(job_id, require_complete=True)
    best_tid = job.get("best_trajectory_id")
    if not best_tid:
        raise HTTPException(status_code=404, detail="No trajectory stored for this job")

    kernel = get_kernel()
    row = get_store().get_trajectory(best_tid)
    if row is None:
        raise HTTPException(status_code=404, detail="Trajectory not found in store")
    traj = _trajectory_from_stored(row["trajectory"])

    mission_yaml = job.get("mission_yaml", "")
    if not mission_yaml:
        raise HTTPException(status_code=422, detail="Mission YAML not stored with job")
    mission = _compile_from_yaml(mission_yaml, kernel)

    result = analyze_sensitivity(traj, mission, kernel)
    return result.to_dict()


@router.get("/v1/missions/{job_id}/pareto-metrics")
async def pareto_metrics(job_id: str) -> dict[str, Any]:
    """Return Pareto quality metrics for all stored trajectories from a job."""
    job = _get_job(job_id, require_complete=True)
    mission_id = job.get("mission_id")
    if not mission_id:
        raise HTTPException(status_code=422, detail="No mission_id in job")
    store = get_store()
    metrics = store.get_pareto_metrics(mission_id)

    rows = store.conn.execute(
        """SELECT delta_v_total_km_s, duration_days FROM trajectories
           WHERE mission_id = ? AND feasible = true
           ORDER BY delta_v_total_km_s ASC""",
        [mission_id],
    ).fetchall()
    out: dict[str, Any] = {
        **metrics,
        "dv_km_s": [round(float(r[0]), 4) for r in rows],
        "tof_days": [round(float(r[1]), 2) for r in rows],
    }
    if "error" in metrics:
        out["hypervolume_indicator"] = 0.0
    return out


@router.get("/v1/missions/{job_id}/summary", response_model=MissionSummaryResponse)
async def mission_summary(job_id: str) -> dict[str, Any]:
    """Return a high-level MissionSummary for a completed job."""
    job = _get_job(job_id, require_complete=True)
    mission_yaml = job.get("mission_yaml", "")
    if not mission_yaml:
        raise HTTPException(status_code=422, detail="Mission YAML not available")

    mission = _compile_from_yaml(mission_yaml, get_kernel())

    # Reconstruct a minimal OptimizationResult for the summary.
    result_dict = job.get("result", {})
    res_obj = OptimizationResult(
        best_trajectory=None,
        n_evaluations=result_dict.get("n_evaluations", 0),
        n_feasible=result_dict.get("n_feasible", 0),
        wall_time_s=result_dict.get("wall_time_s", 0.0),
    )

    best_tid = job.get("best_trajectory_id")
    if best_tid:
        row = get_store().get_trajectory(best_tid)
        if row:
            res_obj.best_trajectory = _trajectory_from_stored(row["trajectory"])

    summary = mission_summary_from_result(res_obj, mission)
    return summary.to_dict()
