"""Three-body (Sun + planet) flyby model inside the sphere of influence.

These tests check the SOI integration against an independent heliocentric
integration, and check that the MGA-1DSM three-body flyby model converges and
stays close to (but measurably different from) zero-radius patched conics.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.integrate import solve_ivp

if TYPE_CHECKING:
    from astra.physics.kernel import PhysicsKernel

SPICE = (Path("data/spice_kernels") / "de440.bsp").exists()
pytestmark = pytest.mark.skipif(not SPICE, reason="SPICE kernels required")

DAY = 86400.0


@pytest.fixture(scope="module")
def kernel() -> PhysicsKernel:
    from astra.physics.kernel import PhysicsKernel

    return PhysicsKernel().load()


@pytest.fixture(scope="module")
def epoch(kernel: PhysicsKernel) -> float:
    return float(kernel.ephemeris.epoch_from_date("1990-12-08T20:34:35"))


def test_planet_track_matches_spice(kernel: PhysicsKernel, epoch: float) -> None:
    from astra.physics.soi_flyby import PlanetTrack
    from astra.state.orbital_state import CelestialBody

    for body, span in ((CelestialBody.EARTH, 6 * DAY), (CelestialBody.JUPITER, 200 * DAY)):
        track = PlanetTrack(kernel, body, epoch - span, epoch + span)
        for t in np.linspace(epoch - span, epoch + span, 37)[1:-1] + 1234.5:
            ref = kernel.get_body_state(body, float(t)).position
            assert np.linalg.norm(track(float(t)) - ref) < 1e-3  # km


@pytest.mark.parametrize(
    ("body_name", "v_inf", "alt_km"),
    [("EARTH", 8.9, 960.0), ("VENUS", 6.2, 16123.0), ("JUPITER", 5.6, 20 * 71492.0)],
)
def test_soi_passage_matches_independent_heliocentric_integration(
    kernel: PhysicsKernel, epoch: float, body_name: str, v_inf: float, alt_km: float
) -> None:
    """Integrating the heliocentric equations of motion (Sun + planet with its
    indirect term, planet queried from SPICE at every step) outward from periapsis
    must reproduce the SOI entry and exit states. Each half is checked from
    periapsis: integrating from entry *through* periapsis would amplify metre-level
    differences into kilometres."""
    from astra.physics.soi_flyby import hyperbolic_periapsis_state, soi_passage
    from astra.state.orbital_state import GM, PHYSICAL_RADIUS, CelestialBody

    body = CelestialBody[body_name]
    mu_p, mu_s = GM[body_name], GM["SUN"]
    rng = np.random.default_rng(7)
    d = rng.normal(size=3)
    v_inf_in = v_inf * d / np.linalg.norm(d)
    rp = PHYSICAL_RADIUS[body] + alt_km
    passage = soi_passage(kernel, body, epoch, v_inf_in, rp, beta=0.7)
    assert passage.exit_epoch - passage.periapsis_epoch == pytest.approx(
        passage.periapsis_epoch - passage.entry_epoch
    )
    assert passage.min_radius_km == pytest.approx(rp, rel=1e-6)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        r_pl = kernel.get_body_state(body, t).position
        d_p = r - r_pl
        a = (
            -mu_s * r / np.linalg.norm(r) ** 3
            - mu_p * d_p / np.linalg.norm(d_p) ** 3
            - mu_p * r_pl / np.linalg.norm(r_pl) ** 3  # indirect term
        )
        return np.concatenate([y[3:], a])

    planet = kernel.get_body_state(body, epoch)
    r_p, v_p, _ = hyperbolic_periapsis_state(v_inf_in, rp, 0.7, planet.velocity, mu_p)
    y0 = np.concatenate([planet.position + r_p, planet.velocity + v_p])
    for t_end, pos, vel in (
        (passage.exit_epoch, passage.exit_position, passage.exit_velocity),
        (passage.entry_epoch, passage.entry_position, passage.entry_velocity),
    ):
        sol = solve_ivp(rhs, (epoch, t_end), y0, method="DOP853", rtol=1e-13, atol=1e-7)
        assert sol.success
        assert np.linalg.norm(sol.y[:3, -1] - pos) < 0.05  # km
        assert np.linalg.norm(sol.y[3:, -1] - vel) < 1e-7  # km/s


def test_sun_effect_is_largest_at_jupiter(kernel: PhysicsKernel, epoch: float) -> None:
    """Solar perturbation inside the SOI, measured against the planet-only hyperbola."""
    from astra.physics.soi_flyby import patched_passage, soi_passage
    from astra.state.orbital_state import PHYSICAL_RADIUS, CelestialBody

    v_inf_in = np.array([3.0, -4.0, 0.5])
    diffs = {}
    for body in (CelestialBody.VENUS, CelestialBody.EARTH, CelestialBody.JUPITER):
        rp = PHYSICAL_RADIUS[body] * 4.0
        hi = soi_passage(kernel, body, epoch, v_inf_in, rp, 0.3)
        lo = patched_passage(kernel, body, epoch, v_inf_in, rp, 0.3)
        diffs[body] = float(np.linalg.norm(hi.exit_velocity - lo.exit_velocity))
        assert diffs[body] > 0.0
    assert diffs[CelestialBody.JUPITER] > 3 * max(
        diffs[CelestialBody.EARTH], diffs[CelestialBody.VENUS]
    )


def test_three_body_mga_model_converges_and_stays_close_to_patched(kernel: PhysicsKernel) -> None:
    """On an optimized Earth-Venus-Earth trajectory the three-body model converges and
    changes the cost by metres per second, not kilometres per second."""
    from astra.optimization.mga_dsm import MGA1DSMEvaluator, MGA1DSMProblem, optimize_mga_1dsm
    from astra.state.orbital_state import PHYSICAL_RADIUS, CelestialBody

    t0 = float(kernel.ephemeris.epoch_from_date("1989-10-18T00:00:00"))
    venus = PHYSICAL_RADIUS[CelestialBody.VENUS]
    problem = MGA1DSMProblem(
        sequence=(CelestialBody.EARTH, CelestialBody.VENUS, CelestialBody.EARTH),
        t0_bounds=(t0 - 10 * DAY, t0 + 10 * DAY),
        vinf_launch_bounds=(2.5, 5.0),
        tof_bounds=((100 * DAY, 130 * DAY), (280 * DAY, 320 * DAY)),
        rp_bounds=((venus + 5000.0, venus + 30000.0),),
    )
    result = optimize_mga_1dsm(problem, kernel, seed=3, n_restarts=1, maxiter=60, popsize=10)
    assert result.best is not None and result.best_x is not None
    three_body = MGA1DSMEvaluator(problem, kernel, flyby_model="three_body")
    lo = result.best
    hi = three_body.evaluate(result.best_x)
    assert hi.flyby_model == "three_body" and lo.flyby_model == "patched"
    diff = abs(hi.total_delta_v_km_s - lo.total_delta_v_km_s)
    assert 0.0 < diff < 0.05  # km/s
    assert hi.flybys[0].epoch_j2000 == lo.flybys[0].epoch_j2000


def test_invalid_flyby_model_rejected(kernel: PhysicsKernel) -> None:
    from astra.optimization.mga_dsm import MGA1DSMEvaluator, MGA1DSMProblem
    from astra.state.orbital_state import CelestialBody

    problem = MGA1DSMProblem(
        sequence=(CelestialBody.EARTH, CelestialBody.MARS),
        t0_bounds=(0.0, 10 * DAY),
        vinf_launch_bounds=(1.0, 5.0),
        tof_bounds=((100 * DAY, 300 * DAY),),
        rp_bounds=(),
    )
    with pytest.raises(ValueError):
        MGA1DSMEvaluator(problem, kernel, flyby_model="n_body")


def test_planet_track_fast_path_matches_spline(kernel: PhysicsKernel, epoch: float) -> None:
    from astra.physics.soi_flyby import PlanetTrack
    from astra.state.orbital_state import CelestialBody

    track = PlanetTrack(kernel, CelestialBody.JUPITER, epoch - 90 * DAY, epoch + 90 * DAY)
    for t in np.linspace(epoch - 90 * DAY, epoch + 90 * DAY, 101):
        np.testing.assert_allclose(track.position_xyz(float(t)), track(float(t)), rtol=0, atol=1e-6)


def test_long_periapsis_arcs_are_numerically_converged(kernel: PhysicsKernel, epoch: float) -> None:
    """A 300-day backward arc through a 300 km Earth periapsis (as on Galileo's
    resonant leg) must not change materially when the integration is tightened."""
    from astra.physics.soi_flyby import PlanetTrack, propagate_from_periapsis
    from astra.state.orbital_state import PHYSICAL_RADIUS, CelestialBody

    body = CelestialBody.EARTH
    v_inf = np.array([-5.94, -6.0, -0.58])
    rp = PHYSICAL_RADIUS[body] + 300.0
    t_end = epoch - 300 * DAY
    track = PlanetTrack(kernel, body, t_end - DAY, epoch + DAY)
    r1, v1 = propagate_from_periapsis(kernel, body, epoch, v_inf, rp, 0.4, t_end, track=track)
    r2, v2 = propagate_from_periapsis(
        kernel, body, epoch, v_inf, rp, 0.4, t_end, track=track, rtol=1e-13, atol=1e-8
    )
    # 300 days at ~30 km/s is ~8e8 km of path; agreement to a few km is a relative
    # accuracy of ~1e-8 and an equivalent velocity error below 1e-7 km/s.
    assert np.linalg.norm(r1 - r2) < 5.0
    assert np.linalg.norm(v1 - v2) < 1e-6
