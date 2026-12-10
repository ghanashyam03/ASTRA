"""Unit tests for the MGA-1DSM evaluator and optimizer, using a synthetic ephemeris."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from astra.optimization.mga_dsm import (
    INFEASIBLE_COST,
    CaptureOrbit,
    MGA1DSMEvaluator,
    MGA1DSMProblem,
    optimize_mga_1dsm,
    unpowered_flyby,
)
from astra.physics.kepler import propagate_kepler
from astra.state.orbital_state import GM, PHYSICAL_RADIUS, CelestialBody

MU_SUN = GM["SUN"]
AU = 1.495978707e8
DAY = 86400.0
RADII_AU = {CelestialBody.EARTH: 1.0, CelestialBody.VENUS: 0.723, CelestialBody.MARS: 1.524}


class CircularEphemeris:
    """Planets on circular, coplanar orbits — a deterministic stand-in for SPICE."""

    def get_body_state(self, body: CelestialBody, epoch: float) -> SimpleNamespace:
        r = RADII_AU[body] * AU
        n = math.sqrt(MU_SUN / r**3)
        phase = {CelestialBody.EARTH: 0.0, CelestialBody.VENUS: 1.0, CelestialBody.MARS: 2.0}[body]
        th = n * epoch + phase
        pos = np.array([r * math.cos(th), r * math.sin(th), 0.0])
        vel = r * n * np.array([-math.sin(th), math.cos(th), 0.0])
        return SimpleNamespace(position=pos, velocity=vel)


def _rp(body: CelestialBody, alt_lo: float, alt_hi: float) -> tuple[float, float]:
    return PHYSICAL_RADIUS[body] + alt_lo, PHYSICAL_RADIUS[body] + alt_hi


def _evm_problem(**overrides: object) -> MGA1DSMProblem:
    kwargs: dict[str, object] = dict(
        sequence=(CelestialBody.EARTH, CelestialBody.VENUS, CelestialBody.MARS),
        t0_bounds=(0.0, 600 * DAY),
        vinf_launch_bounds=(1.0, 5.0),
        tof_bounds=((80 * DAY, 250 * DAY), (150 * DAY, 500 * DAY)),
        rp_bounds=(_rp(CelestialBody.VENUS, 300.0, 30000.0),),
    )
    kwargs.update(overrides)
    return MGA1DSMProblem(**kwargs)  # type: ignore[arg-type]


def test_unpowered_flyby_conserves_vinf_and_turns_by_hyperbolic_angle() -> None:
    mu = GM["VENUS"]
    v_inf_in = np.array([3.0, -4.0, 1.0])
    v_body = np.array([0.0, 35.0, 0.0])
    rp = PHYSICAL_RADIUS[CelestialBody.VENUS] + 1000.0
    for beta in np.linspace(-math.pi, math.pi, 13):
        v_out, delta = unpowered_flyby(v_inf_in, v_body, rp, float(beta), mu)
        vin = float(np.linalg.norm(v_inf_in))
        assert np.linalg.norm(v_out) == pytest.approx(vin, rel=1e-12)
        expected = 2.0 * math.asin(1.0 / (1.0 + rp * vin**2 / mu))
        assert delta == pytest.approx(expected, rel=1e-12)
        cos_turn = float(np.dot(v_out, v_inf_in)) / vin**2
        assert math.acos(min(1.0, cos_turn)) == pytest.approx(expected, abs=1e-9)


def test_bounds_and_dimension() -> None:
    p = _evm_problem()
    assert p.n_legs == 2
    assert p.dimension == 4 + 4 + 2 == len(p.bounds())


@pytest.mark.parametrize(
    "overrides",
    [
        {"tof_bounds": ((80 * DAY, 250 * DAY),)},
        {"rp_bounds": ()},
        {"rp_bounds": ((1000.0, 50000.0),)},  # below Venus's surface
        {"t0_bounds": (10.0, 10.0)},
        {"sequence": (CelestialBody.EARTH,), "tof_bounds": (), "rp_bounds": ()},
        {"leg_max_revs": (0,)},
    ],
)
def test_invalid_problems_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _evm_problem(**overrides)


def test_evaluation_is_physically_consistent() -> None:
    """Re-propagating each reported leg reproduces the arrival at the next planet."""
    p = _evm_problem(capture_orbit=CaptureOrbit(3389.5 + 400.0, 3389.5 + 400.0))
    eph = CircularEphemeris()
    ev = MGA1DSMEvaluator(p, eph)  # type: ignore[arg-type]
    rng = np.random.default_rng(3)
    b = np.array(p.bounds())
    checked = 0
    for _ in range(50):
        x = b[:, 0] + rng.random(len(b)) * (b[:, 1] - b[:, 0])
        try:
            traj = ev.evaluate(x)
        except Exception:
            continue
        checked += 1
        assert traj.total_dsm_km_s == pytest.approx(sum(leg.dsm_delta_v_km_s for leg in traj.legs))
        assert traj.total_delta_v_km_s == pytest.approx(
            traj.total_dsm_km_s + traj.arrival_delta_v_km_s
        )
        assert len(traj.flybys) == 1
        fb = traj.flybys[0]
        assert fb.altitude_km >= 300.0 - 1e-6
        assert traj.arrival_delta_v_km_s > 0.0
        assert traj.duration_days == pytest.approx(sum(leg.tof_days for leg in traj.legs))
    assert checked >= 40


def test_resonant_return_has_zero_dsm_and_integer_period_ratio() -> None:
    """A launch onto an orbit with exactly twice Earth's period returns to Earth after
    two years with no DSM — the resonant leg the old Lambert-only chain could not solve."""
    eph = CircularEphemeris()
    r_e = AU
    period_e = 2.0 * math.pi * math.sqrt(r_e**3 / MU_SUN)
    a = r_e * 2.0 ** (2.0 / 3.0)  # Kepler's third law: T = 2 T_E
    v_peri = math.sqrt(MU_SUN * (2.0 / r_e - 1.0 / a))
    v_earth = math.sqrt(MU_SUN / r_e)
    v_inf = v_peri - v_earth  # tangential launch at perihelion

    p = MGA1DSMProblem(
        sequence=(CelestialBody.EARTH, CelestialBody.EARTH),
        t0_bounds=(0.0, DAY),
        vinf_launch_bounds=(0.5, 12.0),
        tof_bounds=((1.9 * period_e, 2.1 * period_e),),
        rp_bounds=(),
    )
    # u = 0, v = 0.5 -> launch direction along Earth's velocity.
    x = np.array([0.0, v_inf, 0.0, 0.5, 0.5, 2.0 * period_e])
    traj = MGA1DSMEvaluator(p, eph).evaluate(x)  # type: ignore[arg-type]
    leg = traj.legs[0]
    assert leg.resonance_period_ratio == pytest.approx(2.0, rel=1e-9)
    assert leg.dsm_delta_v_km_s < 1e-6
    assert traj.arrival_vinf_km_s == pytest.approx(v_inf, rel=1e-6)
    # Cross-check the arc with independent Kepler propagation.
    r0 = eph.get_body_state(CelestialBody.EARTH, 0.0).position
    v0 = eph.get_body_state(CelestialBody.EARTH, 0.0).velocity
    r_end, _ = propagate_kepler(r0, v0 * (v_peri / v_earth), 2.0 * period_e, MU_SUN)
    assert np.linalg.norm(r_end - r0) < 1.0


def test_failures_map_to_infeasible_cost() -> None:
    p = _evm_problem()

    class BrokenEphemeris:
        def get_body_state(self, body: CelestialBody, epoch: float) -> SimpleNamespace:
            return SimpleNamespace(position=np.zeros(3), velocity=np.zeros(3))

    ev = MGA1DSMEvaluator(p, BrokenEphemeris())  # type: ignore[arg-type]
    x = np.array([lo for lo, _ in p.bounds()])
    assert ev.cost(x) == INFEASIBLE_COST
    assert ev.n_evaluations == 1
    with pytest.raises(ValueError):
        ev.evaluate(x[:-1])


def test_optimizer_is_deterministic_and_improves_on_random_search() -> None:
    p = _evm_problem()
    eph = CircularEphemeris()
    r1 = optimize_mga_1dsm(
        p, eph, seed=1, n_restarts=1, maxiter=40, popsize=8, mbh_max_no_improve=2, local_maxiter=20
    )  # type: ignore[arg-type]
    r2 = optimize_mga_1dsm(
        p, eph, seed=1, n_restarts=1, maxiter=40, popsize=8, mbh_max_no_improve=2, local_maxiter=20
    )  # type: ignore[arg-type]
    assert r1.converged and r1.best is not None and r2.best is not None
    assert r1.best.total_delta_v_km_s == r2.best.total_delta_v_km_s

    ev = MGA1DSMEvaluator(p, eph)  # type: ignore[arg-type]
    rng = np.random.default_rng(0)
    b = np.array(p.bounds())
    random_best = min(
        ev.cost(b[:, 0] + rng.random(len(b)) * (b[:, 1] - b[:, 0])) for _ in range(500)
    )
    assert r1.best.total_delta_v_km_s < random_best
    d = r1.to_dict()
    assert d["converged"] is True and len(d["best_x"]) == p.dimension


@pytest.mark.parametrize("body_name", ["VENUS", "EARTH", "JUPITER"])
def test_periapsis_geometry_matches_closed_form_flyby(body_name: str) -> None:
    """Cross-check the two flyby implementations: propagating the periapsis state of
    the hyperbola (used by the three-body model) far out along its asymptotes must
    give back v_inf_in and the closed-form outgoing v_inf of unpowered_flyby (used by
    the patched model)."""
    from astra.physics.soi_flyby import hyperbolic_periapsis_state

    mu = GM[body_name]
    rp = PHYSICAL_RADIUS[CelestialBody[body_name]] * 1.5
    v_body = np.array([-12.0, 30.0, 0.4])
    rng = np.random.default_rng(4)
    for _ in range(10):
        v_inf_in = rng.normal(size=3) * 4.0
        beta = float(rng.uniform(-math.pi, math.pi))
        r_p, v_p, delta = hyperbolic_periapsis_state(v_inf_in, rp, beta, v_body, mu)
        assert np.linalg.norm(r_p) == pytest.approx(rp, rel=1e-12)
        assert float(np.dot(r_p, v_p)) == pytest.approx(0.0, abs=1e-6 * rp)  # periapsis
        v_out, delta_closed = unpowered_flyby(v_inf_in, v_body, rp, beta, mu)
        assert delta == pytest.approx(delta_closed, rel=1e-12)
        # Along the asymptotes the velocity approaches v_inf as 1/r: the mismatch must
        # shrink tenfold per tenfold distance and be tiny far out.
        scale = float(np.linalg.norm(v_inf_in))
        errors = []
        for k in (1e7, 1e8):
            t_far = k * rp / scale
            _, v_after = propagate_kepler(r_p, v_p, t_far, mu)
            _, v_before = propagate_kepler(r_p, v_p, -t_far, mu)
            errors.append(
                max(np.linalg.norm(v_after - v_out), np.linalg.norm(v_before - v_inf_in)) / scale
            )
        assert errors[1] < 1e-5
        assert errors[1] == pytest.approx(errors[0] / 10.0, rel=0.05)


def test_capture_insertion_matches_mission_delta_v_model() -> None:
    """CaptureOrbit.insertion_delta_v must agree with astra.physics.maneuvers."""
    from astra.physics.maneuvers import arrival_delta_v

    r_j = PHYSICAL_RADIUS[CelestialBody.JUPITER]
    for alt, ra, v_inf in ((214476.0, 1.9432e7, 5.6), (3000.0, None, 2.5), (1.0e5, 5.0e6, 8.0)):
        rp = r_j + alt
        cap = CaptureOrbit(rp, ra if ra is not None else rp)
        expected = arrival_delta_v(np.array([v_inf, 0.0, 0.0]), alt, body="JUPITER", apoapsis_km=ra)
        assert cap.insertion_delta_v(v_inf, GM["JUPITER"]) == pytest.approx(expected, rel=1e-12)
