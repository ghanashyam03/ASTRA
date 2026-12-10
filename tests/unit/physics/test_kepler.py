"""Tests for analytic universal-variable Kepler propagation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from astra.physics.kepler import propagate_kepler, stumpff_c, stumpff_s
from astra.physics.propagator import propagate_two_body
from astra.state.orbital_state import GM, CelestialBody, OrbitalState

MU_SUN = GM["SUN"]
MU_EARTH = GM["EARTH"]
AU = 1.495978707e8


def _energy(r: np.ndarray, v: np.ndarray, mu: float) -> float:
    return float(np.dot(v, v) / 2.0 - mu / np.linalg.norm(r))


@pytest.mark.parametrize("z", [-50.0, -1e-3, -1e-9, 0.0, 1e-9, 1e-3, 5.0, 30.0])
def test_stumpff_series_matches_closed_form_near_zero(z: float) -> None:
    eps = 1e-7
    assert stumpff_c(z) == pytest.approx(stumpff_c(z + eps), rel=1e-5, abs=1e-6)
    assert stumpff_s(z) == pytest.approx(stumpff_s(z + eps), rel=1e-5, abs=1e-6)
    assert stumpff_c(0.0) == 0.5
    assert stumpff_s(0.0) == pytest.approx(1.0 / 6.0)


def test_curtis_example_3_7() -> None:
    """Curtis Example 3.7: Earth orbit propagated 60 minutes."""
    r0 = np.array([7000.0, -12124.0, 0.0])
    v0 = np.array([2.6679, 4.6210, 0.0])
    r, v = propagate_kepler(r0, v0, 3600.0, MU_EARTH)
    assert r == pytest.approx([-3297.8, 7413.4, 0.0], abs=1.0)
    assert v == pytest.approx([-8.2977, -0.96309, 0.0], abs=1e-3)


@pytest.mark.parametrize(
    ("v_scale", "dt_days"),
    [
        (1.0, 100.0),  # circular-ish heliocentric orbit
        (1.25, 400.0),  # elliptic transfer orbit
        (1.45, 300.0),  # strongly hyperbolic (escape)
        (0.8, 200.0),  # sub-circular ellipse
    ],
)
def test_matches_numerical_integration(v_scale: float, dt_days: float) -> None:
    r0 = np.array([AU, 0.0, 0.0])
    v_circ = math.sqrt(MU_SUN / AU)
    v0 = np.array([0.1, v_scale * v_circ, 2.0])
    dt = dt_days * 86400.0

    r_k, v_k = propagate_kepler(r0, v0, dt, MU_SUN)
    num = propagate_two_body(
        OrbitalState(epoch=0.0, position=r0, velocity=v0, central_body=CelestialBody.SUN),
        dt,
        rtol=1e-12,
        atol=1e-9,
    )
    assert np.linalg.norm(r_k - num.position) < 1.0  # km over hundreds of days
    assert np.linalg.norm(v_k - num.velocity) < 1e-6  # km/s


def test_conserves_energy_and_angular_momentum() -> None:
    r0 = np.array([0.7 * AU, 0.2 * AU, 0.01 * AU])
    v0 = np.array([-5.0, 38.0, 1.0])
    r, v = propagate_kepler(r0, v0, 3.0 * 365.25 * 86400.0, MU_SUN)
    assert _energy(r, v, MU_SUN) == pytest.approx(_energy(r0, v0, MU_SUN), rel=1e-10)
    assert np.cross(r, v) == pytest.approx(np.cross(r0, v0), rel=1e-10)


def test_forward_then_backward_returns_to_start() -> None:
    r0 = np.array([AU, 0.0, 0.0])
    v0 = np.array([0.0, 41.0, 3.0])  # hyperbolic
    r1, v1 = propagate_kepler(r0, v0, 250.0 * 86400.0, MU_SUN)
    r2, v2 = propagate_kepler(r1, v1, -250.0 * 86400.0, MU_SUN)
    assert np.linalg.norm(r2 - r0) < 1e-3
    assert np.linalg.norm(v2 - v0) < 1e-9


def test_full_period_returns_to_start() -> None:
    r0 = np.array([AU, 0.0, 0.0])
    v0 = np.array([0.0, 33.0, 0.0])
    a = 1.0 / (2.0 / AU - 33.0**2 / MU_SUN)
    period = 2.0 * math.pi * math.sqrt(a**3 / MU_SUN)
    r, v = propagate_kepler(r0, v0, period, MU_SUN)
    assert np.linalg.norm(r - r0) < 1e-2
    assert np.linalg.norm(v - v0) < 1e-9


def test_zero_dt_is_identity() -> None:
    r0, v0 = np.array([AU, 1.0, 2.0]), np.array([3.0, 30.0, 0.5])
    r, v = propagate_kepler(r0, v0, 0.0, MU_SUN)
    assert np.array_equal(r, r0)
    assert np.array_equal(v, v0)


def test_extreme_conics_converge_and_conserve_invariants() -> None:
    """Regression: plain Newton overshot into cosh overflow on strongly hyperbolic,
    long arcs (seen inside the MGA-1DSM optimizer). The safeguarded solver must
    converge for every conic and conserve energy and angular momentum."""
    mu = 1.32712440018e11
    rng = np.random.default_rng(42)
    for _ in range(3000):
        r0 = rng.normal(size=3) * 10 ** rng.uniform(7, 9.5)
        v0 = rng.normal(size=3) * 10 ** rng.uniform(-1, 2.2)  # up to ~160 km/s: hyperbolic
        dt = float(rng.choice([-1.0, 1.0]) * 10 ** rng.uniform(1, 9))
        r, v = propagate_kepler(r0, v0, dt, mu)
        e0 = float(v0 @ v0) / 2 - mu / np.linalg.norm(r0)
        e1 = float(v @ v) / 2 - mu / np.linalg.norm(r)
        assert np.all(np.isfinite(r)) and np.all(np.isfinite(v))
        assert abs(e1 - e0) <= 1e-8 * max(abs(e0), mu / np.linalg.norm(r0))
        h0, h1 = np.cross(r0, v0), np.cross(r, v)
        assert np.linalg.norm(h1 - h0) <= 1e-8 * np.linalg.norm(h0)
