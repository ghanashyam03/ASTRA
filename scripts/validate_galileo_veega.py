"""Reproduce Galileo's VEEGA tour with the MGA-1DSM solver and compare it with history.

The optimizer sees only the mission specification: launch window, broad per-leg
time-of-flight windows, flyby altitude limits and the capture orbit. Historical
dates and altitudes are used only for the comparison printed at the end.

Two dynamical models are reported:

1. **patched**: zero-radius patched conics, used for the global search
   (differential evolution + monotonic basin hopping).
2. **three_body**: the patched optimum re-evaluated, then locally re-optimized,
   with every half-leg between a periapsis and a DSM integrated under Sun + planet
   gravity (no sphere-of-influence cut-off).

Usage::

    uv run python scripts/validate_galileo_veega.py \
        --out docs/validation/galileo_veega_mga1dsm.json
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import astra
from astra.dsl.compiler import compile_mission
from astra.dsl.parser import parse_mission_file
from astra.optimization.mga_dsm import (
    MGA1DSMEvaluator,
    MGA1DSMTrajectory,
    optimize_mga_1dsm,
    problem_from_mission,
    refine_three_body,
)
from astra.physics.kernel import PhysicsKernel

MISSION = "data/benchmarks/galileo_veega_1989.yaml"
# J2000 epoch (2000-01-01 12:00 TDB) expressed in UTC; the ~64 s TDB-UTC offset is
# irrelevant at the day-level resolution of this comparison.
J2000 = datetime(2000, 1, 1, 11, 58, 55, 816000, tzinfo=UTC)

# NASA PDS Galileo mission catalog (go-j-nims-4-mosaic-v1.0, catalog/mission.cat).
HISTORICAL: dict[str, tuple[str, float | None]] = {
    "launch": ("1989-10-18", None),
    "VENUS": ("1990-02-10", 16123.0),
    "EARTH_1": ("1990-12-08", 960.0),
    "EARTH_2": ("1992-12-08", 304.0),
    "JUPITER": ("1995-12-07", None),
}


def to_date(epoch_j2000: float) -> str:
    return (J2000 + timedelta(seconds=epoch_j2000)).strftime("%Y-%m-%d")


def days_between(epoch_j2000: float, iso_date: str) -> float:
    hist = datetime.fromisoformat(iso_date).replace(tzinfo=UTC)
    return ((J2000 + timedelta(seconds=epoch_j2000)) - hist).total_seconds() / 86400.0


def compare(traj: MGA1DSMTrajectory) -> list[dict[str, Any]]:
    nodes = [
        ("launch", traj.launch_epoch_j2000, None),
        *(
            (key, fb.epoch_j2000, fb.altitude_km)
            for key, fb in zip(("VENUS", "EARTH_1", "EARTH_2"), traj.flybys, strict=True)
        ),
        ("JUPITER", traj.arrival_epoch_j2000, None),
    ]
    rows = []
    for key, epoch, alt in nodes:
        hist_date, hist_alt = HISTORICAL[key]
        rows.append(
            {
                "event": key,
                "astra_date": to_date(epoch),
                "historical_date": hist_date,
                "delta_days": round(days_between(epoch, hist_date), 2),
                "astra_altitude_km": round(alt, 1) if alt is not None else None,
                "historical_altitude_km": hist_alt,
            }
        )
    return rows


def report(title: str, traj: MGA1DSMTrajectory) -> None:
    print(f"\n=== {title} ({traj.flyby_model}) ===")
    print("Event      ASTRA date   Historical   Δdays   ASTRA alt (km)  Historical alt (km)")
    for row in compare(traj):
        alt = row["astra_altitude_km"]
        hist = row["historical_altitude_km"]
        alt_s = f"{alt:14.0f}" if alt is not None else " " * 14
        hist_s = f"{hist:19.0f}" if hist is not None else ""
        print(
            f"{row['event']:10s} {row['astra_date']}   {row['historical_date']}"
            f"   {row['delta_days']:+6.1f}  {alt_s}  {hist_s}"
        )
    print(
        f"Total {traj.total_delta_v_km_s * 1000:.1f} m/s"
        f" | launch C3 {traj.launch_c3_km2_s2:.2f} km²/s²"
        f" | DSM total {traj.total_dsm_km_s * 1000:.1f} m/s"
        f" | Jupiter v_inf {traj.arrival_vinf_km_s:.3f} km/s"
        f" | JOI {traj.arrival_delta_v_km_s * 1000:.0f} m/s"
    )
    for leg in traj.legs:
        res = f"  resonance {leg.resonance_period_ratio:.4f}" if leg.resonance_period_ratio else ""
        print(
            f"  {leg.origin:7s}->{leg.destination:7s} {leg.tof_days:7.1f} d"
            f"  DSM {leg.dsm_delta_v_km_s * 1000:7.1f} m/s{res}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--popsize", type=int, default=15)
    parser.add_argument("--mbh-no-improve", type=int, default=40)
    parser.add_argument("--three-body-maxiter", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    kernel = PhysicsKernel().load()
    mission = compile_mission(parse_mission_file(MISSION), kernel.ephemeris)
    problem = problem_from_mission(mission)

    patched = optimize_mga_1dsm(
        problem,
        kernel,
        seed=args.seed,
        n_restarts=args.restarts,
        maxiter=args.maxiter,
        popsize=args.popsize,
        mbh_max_no_improve=args.mbh_no_improve,
    )
    if patched.best is None or patched.best_x is None:
        raise SystemExit("No trajectory found.")
    report("Patched-conic optimum", patched.best)

    start = time.perf_counter()
    reevaluated = MGA1DSMEvaluator(problem, kernel, flyby_model="three_body").evaluate(
        patched.best_x
    )
    report("Patched optimum re-evaluated with Sun + planet half-legs", reevaluated)
    refined = refine_three_body(
        problem, kernel, patched.best_x, local_maxiter=args.three_body_maxiter
    )
    if refined.best is None:
        raise SystemExit("Three-body refinement failed.")
    report("Re-optimized with Sun + planet half-legs", refined.best)
    print(f"\nThree-body stage: {time.perf_counter() - start:.0f} s")

    out = {
        "astra_version": astra.__version__,
        "python": platform.python_version(),
        "mission_file": MISSION,
        "settings": vars(args) | {"out": str(args.out)},
        "historical_source": "NASA PDS Galileo mission catalog (go-j-nims-4-mosaic-v1.0)",
        "patched": patched.to_dict(),
        "patched_comparison": compare(patched.best),
        "three_body_reevaluation": reevaluated.to_dict(),
        "three_body_refined": refined.to_dict(),
        "three_body_comparison": compare(refined.best),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
