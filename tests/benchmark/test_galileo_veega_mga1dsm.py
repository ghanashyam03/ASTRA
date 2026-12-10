"""Galileo VEEGA with the MGA-1DSM solver: the tour must converge to the historical family.

The gated Lambert chain (test_galileo_veega.py) cannot solve the resonant
Earth-Earth leg. MGA-1DSM treats it as an ordinary leg. This test checks that a
single seeded search, given only the mission specification, finds a trajectory
with Galileo's structure: a 2:1 Earth resonance, encounters close to the
historical dates, and a low total Δv. Full results and the historical comparison
are in docs/validation/galileo_veega_report.md.
"""

from pathlib import Path

import pytest

SPICE = (Path("data/spice_kernels") / "de440.bsp").exists()

# NASA PDS Galileo mission catalog. Only the flyby dates are asserted: a minimum-Δv
# search has no reason to reproduce the Jupiter arrival date (the final leg's time of
# flight is free within 700-1300 days and the cost is nearly flat across it), so the
# arrival offset is reported but not checked.
HISTORICAL_FLYBY_DATES = {
    "VENUS": "1990-02-10T06:00:00",
    "EARTH_1": "1990-12-08T20:30:00",
    "EARTH_2": "1992-12-08T15:00:00",
}
HISTORICAL_ARRIVAL = "1995-12-07T22:00:00"


@pytest.mark.skipif(not SPICE, reason="SPICE kernels required")
@pytest.mark.slow
def test_galileo_veega_converges_to_historical_family() -> None:
    from astra.dsl.compiler import compile_mission
    from astra.dsl.parser import parse_mission_file
    from astra.optimization.mga_dsm import optimize_mga_1dsm, problem_from_mission
    from astra.physics.kernel import PhysicsKernel

    kernel = PhysicsKernel().load()
    mission = compile_mission(
        parse_mission_file("data/benchmarks/galileo_veega_1989.yaml"), kernel.ephemeris
    )
    problem = problem_from_mission(mission)
    result = optimize_mga_1dsm(problem, kernel, seed=1, n_restarts=1)

    assert result.converged and result.best is not None
    best = result.best

    def days_from(epoch: float, date: str) -> float:
        return (epoch - kernel.ephemeris.epoch_from_date(date)) / 86400.0

    offsets = {
        event: days_from(fb.epoch_j2000, date)
        for (event, date), fb in zip(HISTORICAL_FLYBY_DATES.items(), best.flybys, strict=True)
    }
    print(
        f"\nGalileo MGA-1DSM: {best.total_delta_v_km_s * 1000:.1f} m/s, "
        f"C3 {best.launch_c3_km2_s2:.2f} km2/s2, "
        f"E-E resonance {best.legs[2].resonance_period_ratio}, "
        f"altitudes {[round(fb.altitude_km) for fb in best.flybys]} km, "
        f"flyby offsets { ({k: round(v, 1) for k, v in offsets.items()}) } d, "
        f"arrival offset {days_from(best.arrival_epoch_j2000, HISTORICAL_ARRIVAL):.1f} d"
    )

    # Patched conics with Galileo's 4 R_J, ~200-day capture orbit gives ~0.85 km/s
    # (about 0.75 km/s of it the capture burn); see the validation report.
    assert best.total_delta_v_km_s < 1.0
    assert best.launch_c3_km2_s2 < 20.0

    earth_earth = best.legs[2]
    assert earth_earth.origin == earth_earth.destination == "EARTH"
    assert earth_earth.resonance_period_ratio == pytest.approx(2.0, abs=0.02)

    for event, days_off in offsets.items():
        assert abs(days_off) < 45.0, f"{event} is {days_off:.1f} days from the historical date"

    # The second Earth flyby was the deep one (~300 km historically).
    assert best.flybys[2].altitude_km < 1000.0


@pytest.mark.skipif(not SPICE, reason="SPICE kernels required")
@pytest.mark.slow
@pytest.mark.parametrize("method", ["neural", "linear"])
def test_three_body_multifidelity_refinement_improves_patched_optimum(method: str) -> None:
    """refine_three_body's multi-fidelity methods must stay within their budget of
    three-body evaluations and lower the three-body cost of the validated optimum."""
    import json

    import numpy as np

    from astra.dsl.compiler import compile_mission
    from astra.dsl.parser import parse_mission_file
    from astra.optimization.mga_dsm import problem_from_mission, refine_three_body
    from astra.physics.kernel import PhysicsKernel

    kernel = PhysicsKernel().load()
    mission = compile_mission(
        parse_mission_file("data/benchmarks/galileo_veega_1989.yaml"), kernel.ephemeris
    )
    problem = problem_from_mission(mission)
    x0 = np.array(
        json.loads(Path("docs/validation/galileo_veega_mga1dsm.json").read_text())["patched"][
            "best_x"
        ]
    )
    result = refine_three_body(problem, kernel, x0, method=method, budget=40, seed=0)
    start_cost, end_cost = result.restart_costs
    assert result.best is not None and result.best.flyby_model == "three_body"
    assert result.n_evaluations <= 1 + 40 + 1  # re-evaluation, budget, final report
    assert end_cost < start_cost - 0.02
    assert result.best.total_delta_v_km_s == pytest.approx(end_cost, abs=1e-6)
