"""Three-body (Sun + planet) flyby model inside a planet's sphere of influence.

The patched-conic flyby treats the encounter as instantaneous at the planet's
centre: the Sun is ignored inside the sphere of influence (SOI) and the planet
is ignored outside it. This module replaces the inside-SOI part with numerical
integration of the restricted three-body problem using the planet's real,
moving ephemeris:

* The encounter is anchored at periapsis, defined (as in the patched model) by
  the incoming excess velocity, the periapsis radius and the B-plane angle.
* From that periapsis state the trajectory is integrated **backwards** to SOI
  entry and **forwards** to SOI exit.
* The resulting heliocentric entry and exit states replace the zero-radius
  patch point, so the heliocentric legs are joined at the real SOI boundary.

Dynamical model: in heliocentric ecliptic coordinates (the same frame as the
Keplerian legs outside the SOI, with the Sun fixed at the origin) the
spacecraft is attracted by the Sun and by the planet, and the planet follows
its real ephemeris. The equations are integrated relative to the planet, where
the state near periapsis is small and well conditioned::

    r'' = -mu_p r / |r|^3 - mu_sun (R + r) / |R + r|^3 - R''

with ``R`` the planet's heliocentric position and ``R''`` its acceleration, both
taken from a spline fitted to the ephemeris. (Using ``R''`` from the ephemeris
rather than the Sun's pull alone matters for Earth, whose centre is also pulled
around by the Moon.) The integrator is the explicit Runge-Kutta 8(5,3) (DOP853).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from astra.physics.exceptions import PropagationError
from astra.physics.kepler import propagate_kepler
from astra.physics.soi import compute_soi_radius
from astra.physics.vector import cross3
from astra.state.orbital_state import GM, CelestialBody

if TYPE_CHECKING:
    from astra.physics.kernel import PhysicsKernel

MU_SUN = GM["SUN"]


@dataclass(frozen=True)
class SOIPassage:
    """Heliocentric states where a flyby trajectory crosses the planet's SOI."""

    body: CelestialBody
    periapsis_epoch: float
    entry_epoch: float
    entry_position: np.ndarray  # heliocentric, km
    entry_velocity: np.ndarray  # heliocentric, km/s
    exit_epoch: float
    exit_position: np.ndarray
    exit_velocity: np.ndarray
    min_radius_km: float  # closest approach found by the integration (planet-centred)


def hyperbolic_periapsis_state(
    v_inf_in: np.ndarray, rp: float, beta: float, v_body: np.ndarray, mu: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Planet-centred periapsis position/velocity of the patched hyperbola, and its turn angle.

    Uses the same conventions as :func:`astra.optimization.mga_dsm.unpowered_flyby`:
    the deflection plane contains the incoming asymptote ``i`` and the direction
    ``cos(beta) j + sin(beta) k`` (``j = i x v_body``, ``k = i x j``). Periapsis lies
    on the bisector between the incoming and outgoing asymptotes.
    """
    vin = float(np.linalg.norm(v_inf_in))
    i_hat = v_inf_in / vin
    j_hat = cross3(i_hat, v_body)
    j_hat /= np.linalg.norm(j_hat)
    k_hat = cross3(i_hat, j_hat)
    n_hat = math.cos(beta) * j_hat + math.sin(beta) * k_hat  # deflection direction
    e = 1.0 + rp * vin * vin / mu
    delta = 2.0 * math.asin(1.0 / e)
    # Periapsis velocity bisects the asymptotes; periapsis position points away from
    # the deflection direction (the spacecraft is pulled around the planet toward n_hat).
    v_hat = math.cos(delta / 2.0) * i_hat + math.sin(delta / 2.0) * n_hat
    r_hat = math.sin(delta / 2.0) * i_hat - math.cos(delta / 2.0) * n_hat
    v_peri = math.sqrt(vin * vin + 2.0 * mu / rp)
    return rp * r_hat, v_peri * v_hat, delta


def _time_to_radius(r: float, rp: float, v_inf: float, mu: float) -> float:
    """Time from periapsis to radius ``r`` on a hyperbola (hyperbolic Kepler equation)."""
    a = mu / (v_inf * v_inf)  # |semi-major axis|
    e = 1.0 + rp / a
    cosh_f = (r / a + 1.0) / e
    f = math.acosh(max(cosh_f, 1.0))
    return math.sqrt(a**3 / mu) * (e * math.sinh(f) - f)


class PlanetTrack:
    """Cubic-spline interpolant of a planet's heliocentric position over a time window.

    Querying SPICE at every integrator stage would dominate run time. Planets move
    smoothly over an SOI crossing, so a spline with nodes every 6 hours is accurate to
    well below a metre (verified against SPICE in the unit tests). Build one track per
    encounter and reuse it across iterations.
    """

    def __init__(self, kernel: PhysicsKernel, body: CelestialBody, t0: float, t1: float) -> None:
        from scipy.interpolate import CubicSpline

        self.body = body
        self.t0, self.t1 = t0, t1
        n = int(max(24, math.ceil((t1 - t0) / (6.0 * 3600.0)) + 1))
        ts = np.linspace(t0, t1, n)
        pos = np.array([kernel.get_body_state(body, float(t)).position for t in ts])
        self._spline = CubicSpline(ts, pos, axis=0)
        self._accel = self._spline.derivative(2)

    def covers(self, t0: float, t1: float) -> bool:
        return self.t0 <= min(t0, t1) and max(t0, t1) <= self.t1

    def __call__(self, t: float) -> np.ndarray:
        """Heliocentric position (km)."""
        return np.asarray(self._spline(t), dtype=np.float64)

    def acceleration(self, t: float) -> np.ndarray:
        """Heliocentric acceleration (km/s^2)."""
        return np.asarray(self._accel(t), dtype=np.float64)


def soi_crossing_time(
    body: CelestialBody, rp: float, v_inf: float, soi_radius_km: float | None = None
) -> float:
    """Two-body time from periapsis to the SOI boundary (s)."""
    r_soi = soi_radius_km if soi_radius_km is not None else compute_soi_radius(body.value)
    return _time_to_radius(r_soi, rp, v_inf, GM[body.value])


def _integrate(
    r0: np.ndarray,
    v0: np.ndarray,
    t0: float,
    t1: float,
    mu_p: float,
    planet_pos: PlanetTrack,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate planet-centred motion with solar tides from t0 to t1.

    Returns the final position, velocity and the minimum radius reached.
    """

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        r_helio = planet_pos(t) + r
        rn = math.sqrt(float(r @ r))
        hn = math.sqrt(float(r_helio @ r_helio))
        a = -mu_p * r / rn**3 - MU_SUN * r_helio / hn**3 - planet_pos.acceleration(t)
        return np.concatenate([y[3:], a])

    sol = solve_ivp(
        rhs,
        (t0, t1),
        np.concatenate([r0, v0]),
        method="DOP853",
        rtol=rtol,
        atol=atol,
        dense_output=False,
    )
    if not sol.success:
        raise PropagationError(f"SOI integration failed: {sol.message}")
    radii = np.linalg.norm(sol.y[:3], axis=0)
    return sol.y[:3, -1], sol.y[3:, -1], float(radii.min())


def soi_passage(
    kernel: PhysicsKernel,
    body: CelestialBody,
    periapsis_epoch: float,
    v_inf_in: np.ndarray,
    rp: float,
    beta: float,
    rtol: float = 1e-11,
    atol: float = 1e-6,
    soi_radius_km: float | None = None,
    track: PlanetTrack | None = None,
    directions: tuple[bool, bool] = (True, True),
) -> SOIPassage:
    """Integrate a flyby through the SOI with Sun + planet gravity.

    Parameters
    ----------
    v_inf_in
        Incoming heliocentric excess velocity (relative to the planet), km/s.
    rp, beta
        Periapsis radius (km, from the planet centre) and B-plane angle (rad).
    soi_radius_km
        Boundary radius; defaults to the planet's Laplace SOI radius.
    track
        Precomputed planet ephemeris track covering the crossing (built if omitted or
        too short).
    directions
        Whether to integrate the (inbound, outbound) halves. A skipped half is reported
        with the two-body hyperbola state, e.g. the outbound half of a capture.
    """
    mu = GM[body.value]
    r_soi = soi_radius_km if soi_radius_km is not None else compute_soi_radius(body.value)
    if rp >= r_soi:
        raise PropagationError("Periapsis lies outside the sphere of influence.")
    v_body = kernel.get_body_state(body, periapsis_epoch).velocity
    r_p, v_p, _ = hyperbolic_periapsis_state(v_inf_in, rp, beta, v_body, mu)

    vin = float(np.linalg.norm(v_inf_in))
    # The boundary is crossed at the two-body crossing time; the solar tide moves the
    # actual radius at that epoch by a small fraction of r_soi, which does not matter
    # because the heliocentric arcs are joined at whatever state the integration reaches.
    dt = _time_to_radius(r_soi, rp, vin, mu)
    t_in, t_out = periapsis_epoch - dt, periapsis_epoch + dt
    if track is None or not track.covers(t_in, t_out):
        track = PlanetTrack(kernel, body, t_in - 0.05 * dt, t_out + 0.05 * dt)

    rmin_in = rmin_out = rp
    if directions[0]:
        r_in, v_in, rmin_in = _integrate(r_p, v_p, periapsis_epoch, t_in, mu, track, rtol, atol)
    else:
        r_in, v_in = propagate_kepler(r_p, v_p, -dt, mu)
    if directions[1]:
        r_out, v_out, rmin_out = _integrate(r_p, v_p, periapsis_epoch, t_out, mu, track, rtol, atol)
    else:
        r_out, v_out = propagate_kepler(r_p, v_p, dt, mu)

    def heliocentric(r: np.ndarray, v: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        s = kernel.get_body_state(body, t)
        return s.position + r, s.velocity + v

    entry_pos, entry_vel = heliocentric(r_in, v_in, t_in)
    exit_pos, exit_vel = heliocentric(r_out, v_out, t_out)
    return SOIPassage(
        body=body,
        periapsis_epoch=periapsis_epoch,
        entry_epoch=t_in,
        entry_position=entry_pos,
        entry_velocity=entry_vel,
        exit_epoch=t_out,
        exit_position=exit_pos,
        exit_velocity=exit_vel,
        min_radius_km=min(rmin_in, rmin_out, rp),
    )


def patched_passage(
    kernel: PhysicsKernel,
    body: CelestialBody,
    periapsis_epoch: float,
    v_inf_in: np.ndarray,
    rp: float,
    beta: float,
    soi_radius_km: float | None = None,
) -> SOIPassage:
    """The same SOI boundary states computed with a two-body (planet-only) hyperbola.

    Useful as the like-for-like baseline: the difference between this and
    :func:`soi_passage` is exactly the effect of the Sun inside the SOI.
    """
    mu = GM[body.value]
    r_soi = soi_radius_km if soi_radius_km is not None else compute_soi_radius(body.value)
    state = kernel.get_body_state(body, periapsis_epoch)
    r_p, v_p, _ = hyperbolic_periapsis_state(v_inf_in, rp, beta, state.velocity, mu)
    vin = float(np.linalg.norm(v_inf_in))
    dt = _time_to_radius(r_soi, rp, vin, mu)
    r_in, v_in = propagate_kepler(r_p, v_p, -dt, mu)
    r_out, v_out = propagate_kepler(r_p, v_p, dt, mu)
    s_in = kernel.get_body_state(body, periapsis_epoch - dt)
    s_out = kernel.get_body_state(body, periapsis_epoch + dt)
    return SOIPassage(
        body=body,
        periapsis_epoch=periapsis_epoch,
        entry_epoch=periapsis_epoch - dt,
        entry_position=s_in.position + r_in,
        entry_velocity=s_in.velocity + v_in,
        exit_epoch=periapsis_epoch + dt,
        exit_position=s_out.position + r_out,
        exit_velocity=s_out.velocity + v_out,
        min_radius_km=rp,
    )


__all__ = [
    "PlanetTrack",
    "SOIPassage",
    "hyperbolic_periapsis_state",
    "patched_passage",
    "soi_crossing_time",
    "soi_passage",
]
