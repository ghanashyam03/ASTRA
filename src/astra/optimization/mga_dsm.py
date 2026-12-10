"""Multiple gravity assist trajectories with one deep-space manoeuvre per leg (MGA-1DSM).

Why this formulation
--------------------
The gated chain solver (:mod:`astra.optimization.chain_solver`) joins consecutive
bodies with Lambert arcs and then asks whether each flyby can bridge the two
arcs. That breaks down for *resonant* legs that leave and return to the same
planet (Galileo's Earth-Earth leg, Cassini's Venus-Venus leg): the two endpoints
nearly coincide, so the Lambert geometry is singular and almost every candidate
is rejected as impossible.

MGA-1DSM (Vasile & De Pascale, 2006; the model behind ESA's GTOP benchmark
problems) inverts the logic:

1. Launch with a chosen hyperbolic excess velocity (magnitude and direction).
2. Each flyby is an *exact unpowered hyperbola*: |v_inf| is conserved and the
   outgoing direction follows from the periapsis radius ``r_p`` and the B-plane
   angle ``beta``.
3. Each leg coasts on a Kepler arc for a fraction ``eta`` of its time of flight,
   performs one impulsive deep-space manoeuvre (DSM), then follows a Lambert arc
   to the next body.

Every decision vector is therefore physically realisable; the price of an
awkward geometry is paid in DSM Δv instead of an outright rejection. Resonant
returns are ordinary legs because the Lambert arc now starts at the DSM point,
away from the planet.

Decision vector (``n`` legs, ``n - 1`` flybys)::

    [t0, v_inf, u, v,  eta_1, T_1, ..., eta_n, T_n,  r_p1, beta_1, ..., r_p(n-1), beta_(n-1)]

with ``t0`` in J2000 seconds, ``v_inf`` in km/s, ``u, v`` in [0, 1] encoding the
launch direction uniformly on the sphere, ``T_i`` in seconds, ``r_p`` in km
(from the body centre) and ``beta`` in radians.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize

from astra.physics.exceptions import PhysicsError
from astra.physics.kepler import propagate_kepler
from astra.physics.lambert import lambert_izzo, lambert_izzo_multirev
from astra.physics.soi_flyby import PlanetTrack, propagate_from_periapsis
from astra.physics.vector import cross3
from astra.state.orbital_state import GM, PHYSICAL_RADIUS, CelestialBody

if TYPE_CHECKING:
    from astra.dsl.compiler import CompiledMission
    from astra.physics.kernel import PhysicsKernel

logger = logging.getLogger(__name__)

MU_SUN = GM["SUN"]
DAY = 86400.0
# Cost assigned to decision vectors whose Lambert/Kepler sub-problems fail.
INFEASIBLE_COST = 1.0e3
FLYBY_MODELS = ("patched", "three_body")
# Iteration on the incoming excess velocity in the three-body model.
_THREE_BODY_MAX_ITER = 30
# The backward half-leg must reach the DSM point to within max(50 m, 1e-7 km/s x arc
# duration): a gap dr after time dt is equivalent to a velocity error dr/dt, so this
# caps the equivalent error at 0.1 mm/s while staying above the integration noise
# (metres for short arcs, up to ~1 km for year-long arcs through low periapses).
_THREE_BODY_TOL_KM = 5.0e-2
_THREE_BODY_TOL_KM_S = 1.0e-7
_MAX_TRACKS = 8  # planet ephemeris tracks cached per evaluator
# Finite-difference step for three-body local searches on the unit cube. The
# three-body cost carries ~2e-6 km/s of integration noise, so steps must be larger
# than for the (noise-free) patched model, whose default is 1e-7 of each range.
_FD_STEP_THREE_BODY = 1.0e-5


@dataclass(frozen=True)
class CaptureOrbit:
    """Target orbit at the final body: periapsis and apoapsis radii from its centre (km)."""

    periapsis_radius_km: float
    apoapsis_radius_km: float

    def insertion_delta_v(self, v_inf: float, mu: float) -> float:
        """Impulsive periapsis burn from a hyperbola with excess speed ``v_inf`` into this orbit."""
        rp, ra = self.periapsis_radius_km, self.apoapsis_radius_km
        v_hyp = math.sqrt(v_inf * v_inf + 2.0 * mu / rp)
        v_orbit = math.sqrt(mu * (2.0 / rp - 2.0 / (rp + ra)))
        return v_hyp - v_orbit


@dataclass(frozen=True)
class MGA1DSMProblem:
    """A multiple-gravity-assist problem with one DSM per leg.

    Parameters
    ----------
    sequence
        Bodies visited, from launch body to destination (at least two).
    t0_bounds
        Launch epoch bounds, J2000 seconds.
    vinf_launch_bounds
        Launch hyperbolic excess speed bounds (km/s); set by the launch vehicle.
    tof_bounds
        Per-leg time-of-flight bounds in seconds (``len(sequence) - 1`` entries).
    rp_bounds
        Per-flyby periapsis radius bounds in km from the body centre
        (``len(sequence) - 2`` entries).
    eta_bounds
        Bounds on the DSM position as a fraction of each leg's time of flight.
    leg_max_revs
        Maximum Lambert revolutions considered after each DSM (0 = single-revolution).
    capture_orbit
        Orbit to insert into at the destination. ``None`` means the arrival
        excess speed itself is counted as the arrival cost (rendezvous-free flyby).
    count_launch_vinf
        Whether the launch excess speed is part of the objective. ``False`` (the
        default) treats it as provided by the launch vehicle, within its bounds.
    """

    sequence: tuple[CelestialBody, ...]
    t0_bounds: tuple[float, float]
    vinf_launch_bounds: tuple[float, float]
    tof_bounds: tuple[tuple[float, float], ...]
    rp_bounds: tuple[tuple[float, float], ...]
    eta_bounds: tuple[float, float] = (0.05, 0.95)
    leg_max_revs: tuple[int, ...] = ()
    capture_orbit: CaptureOrbit | None = None
    count_launch_vinf: bool = False

    def __post_init__(self) -> None:
        n_legs = len(self.sequence) - 1
        if n_legs < 1:
            raise ValueError("An MGA-1DSM sequence needs at least two bodies.")
        if len(self.tof_bounds) != n_legs:
            raise ValueError(f"Expected {n_legs} TOF bounds, got {len(self.tof_bounds)}.")
        if len(self.rp_bounds) != n_legs - 1:
            raise ValueError(f"Expected {n_legs - 1} periapsis bounds, got {len(self.rp_bounds)}.")
        if self.leg_max_revs and len(self.leg_max_revs) != n_legs:
            raise ValueError(
                f"Expected {n_legs} leg_max_revs entries, got {len(self.leg_max_revs)}."
            )
        for body, (lo, _hi) in zip(self.sequence[1:-1], self.rp_bounds):
            if lo < PHYSICAL_RADIUS[body]:
                raise ValueError(f"Periapsis lower bound for {body.value} is below its surface.")
        for lo, hi in (
            self.t0_bounds,
            self.vinf_launch_bounds,
            self.eta_bounds,
            *self.tof_bounds,
            *self.rp_bounds,
        ):
            if not hi > lo:
                raise ValueError(f"Invalid bounds ({lo}, {hi}).")

    @property
    def n_legs(self) -> int:
        return len(self.sequence) - 1

    @property
    def dimension(self) -> int:
        return 4 + 2 * self.n_legs + 2 * (self.n_legs - 1)

    def bounds(self) -> list[tuple[float, float]]:
        """Box bounds of the decision vector, in decision-vector order."""
        b: list[tuple[float, float]] = [
            self.t0_bounds,
            self.vinf_launch_bounds,
            (0.0, 1.0),
            (0.0, 1.0),
        ]
        for tof in self.tof_bounds:
            b.extend([self.eta_bounds, tof])
        for rp in self.rp_bounds:
            b.extend([rp, (-math.pi, math.pi)])
        return b


@dataclass
class FlybyReport:
    body: str
    epoch_j2000: float
    v_inf_km_s: float
    periapsis_radius_km: float
    altitude_km: float
    turn_angle_deg: float
    bplane_angle_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class LegReport:
    origin: str
    destination: str
    departure_epoch_j2000: float
    tof_days: float
    dsm_epoch_j2000: float
    dsm_delta_v_km_s: float
    lambert_revs: int
    # For legs that leave and return to the same body: spacecraft orbital period after the
    # departure (before the DSM) divided by the body's orbital period. Near-integer ratios
    # (e.g. 2.0 for Galileo's Earth-Earth leg) identify resonant returns.
    resonance_period_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class MGA1DSMTrajectory:
    """A fully evaluated MGA-1DSM trajectory."""

    total_delta_v_km_s: float  # objective: DSMs + arrival cost (+ launch v_inf if counted)
    launch_epoch_j2000: float
    launch_vinf_km_s: float
    launch_c3_km2_s2: float
    total_dsm_km_s: float
    arrival_epoch_j2000: float
    arrival_vinf_km_s: float
    arrival_delta_v_km_s: float
    legs: list[LegReport]
    flybys: list[FlybyReport]
    sequence: list[str]
    flyby_model: str = "patched"

    @property
    def duration_days(self) -> float:
        return (self.arrival_epoch_j2000 - self.launch_epoch_j2000) / DAY

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "flyby_model": self.flyby_model,
            "total_delta_v_km_s": round(self.total_delta_v_km_s, 6),
            "launch_epoch_j2000": self.launch_epoch_j2000,
            "launch_vinf_km_s": round(self.launch_vinf_km_s, 6),
            "launch_c3_km2_s2": round(self.launch_c3_km2_s2, 6),
            "total_dsm_km_s": round(self.total_dsm_km_s, 6),
            "arrival_epoch_j2000": self.arrival_epoch_j2000,
            "arrival_vinf_km_s": round(self.arrival_vinf_km_s, 6),
            "arrival_delta_v_km_s": round(self.arrival_delta_v_km_s, 6),
            "duration_days": round(self.duration_days, 3),
            "legs": [leg.to_dict() for leg in self.legs],
            "flybys": [fb.to_dict() for fb in self.flybys],
        }


def _unit(vec: np.ndarray, what: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not norm > 1e-12:
        raise PhysicsError(f"Degenerate geometry: {what} has zero length.")
    return vec / norm


def _launch_direction(u: float, v: float, r: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Unit vector from (u, v) in [0,1]^2, uniform on the sphere, in the body's velocity frame."""
    theta = 2.0 * math.pi * u
    phi = math.acos(min(1.0, max(-1.0, 2.0 * v - 1.0))) - math.pi / 2.0
    i_hat = _unit(vel, "launch body velocity")
    k_hat = _unit(cross3(r, vel), "launch body orbit normal")
    j_hat = cross3(k_hat, i_hat)
    return (
        math.cos(phi) * math.cos(theta) * i_hat
        + math.cos(phi) * math.sin(theta) * j_hat
        + math.sin(phi) * k_hat
    )


def unpowered_flyby(
    v_inf_in: np.ndarray, v_body: np.ndarray, rp: float, beta: float, mu: float
) -> tuple[np.ndarray, float]:
    """Outgoing excess velocity of an unpowered hyperbolic flyby, and the turn angle (rad).

    The turn is ``delta = 2 asin(1 / e)`` with ``e = 1 + rp |v_inf|^2 / mu``; ``beta``
    orients the deflection about the incoming asymptote, measured from the
    direction normal to the plane containing ``v_inf_in`` and the body velocity.
    """
    i_hat = _unit(v_inf_in, "incoming excess velocity")
    vin = float(np.linalg.norm(v_inf_in))
    e = 1.0 + rp * vin * vin / mu
    delta = 2.0 * math.asin(1.0 / e)
    j_hat = _unit(cross3(i_hat, v_body), "flyby reference normal")
    k_hat = cross3(i_hat, j_hat)
    v_out = vin * (
        math.cos(delta) * i_hat
        + math.sin(delta) * math.cos(beta) * j_hat
        + math.sin(delta) * math.sin(beta) * k_hat
    )
    return v_out, delta


def _lambert(
    r1: np.ndarray, r2: np.ndarray, tof: float, revs: int, branch: str
) -> tuple[np.ndarray, np.ndarray]:
    """Lambert arc with a fixed number of revolutions and branch."""
    if revs == 0:
        v1, v2, ok = lambert_izzo(r1, r2, tof, MU_SUN)
    else:
        v1, v2, ok = lambert_izzo_multirev(r1, r2, tof, MU_SUN, revs, branch)
    if not ok:
        raise PhysicsError("Lambert solver did not converge.")
    return v1, v2


def _best_lambert(
    r1: np.ndarray, r2: np.ndarray, tof: float, v_ref: np.ndarray, max_revs: int
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Lambert arc minimising the departure impulse relative to ``v_ref`` over 0..max_revs.

    Returns the departure and arrival velocities, the revolution count and the branch.
    """
    best: tuple[np.ndarray, np.ndarray, int, str] | None = None
    best_dv = math.inf
    candidates = [(0, "low")] + [(n, b) for n in range(1, max_revs + 1) for b in ("low", "high")]
    for revs, branch in candidates:
        try:
            v1, v2 = _lambert(r1, r2, tof, revs, branch)
        except PhysicsError:
            continue
        dv = float(np.linalg.norm(v1 - v_ref))
        if dv < best_dv:
            best, best_dv = (v1, v2, revs, branch), dv
    if best is None:
        raise PhysicsError("No Lambert solution for this leg.")
    return best


def _orbital_period(r: np.ndarray, v: np.ndarray, mu: float) -> float:
    alpha = 2.0 / float(np.linalg.norm(r)) - float(np.dot(v, v)) / mu
    if alpha <= 0.0:
        return math.inf
    return 2.0 * math.pi * math.sqrt((1.0 / alpha) ** 3 / mu)


class MGA1DSMEvaluator:
    """Evaluates decision vectors of an :class:`MGA1DSMProblem` against the ephemeris.

    ``flyby_model`` selects how planetary encounters are joined to the heliocentric arcs:

    ``"patched"``
        Zero-radius patched conics: the encounter is instantaneous at the planet
        centre and the Sun is ignored inside the sphere of influence. Fast; used for
        global search.
    ``"three_body"``
        No sphere-of-influence cut-off. Each leg is split at its DSM: the half-leg
        after a flyby is integrated forwards from that flyby's periapsis, and the
        half-leg before an encounter backwards from its periapsis, each under the Sun
        and that planet's gravity (planet on its ephemeris;
        :func:`astra.physics.soi_flyby.propagate_from_periapsis`). The incoming
        excess velocity of each encounter is solved (Broyden iteration) so that the
        backward half-leg reaches the DSM point. The periapsis radius and B-plane angle
        keep their meaning from the decision vector. The capture periapsis is
        approached with B-plane angle 0. Launch is still patched at the launch
        planet's centre (Sun-only arc from launch to the first DSM).
    """

    def __init__(
        self, problem: MGA1DSMProblem, kernel: PhysicsKernel, flyby_model: str = "patched"
    ) -> None:
        if flyby_model not in FLYBY_MODELS:
            raise ValueError(f"flyby_model must be one of {FLYBY_MODELS}, got {flyby_model!r}.")
        self.problem = problem
        self.kernel = kernel
        self.flyby_model = flyby_model
        self.three_body = flyby_model == "three_body"
        self.n_evaluations = 0
        self._tracks: dict[tuple[CelestialBody, float], PlanetTrack] = {}
        self._last_v_inf = np.zeros(3)

    def _state(self, body: CelestialBody, epoch: float) -> tuple[np.ndarray, np.ndarray]:
        s = self.kernel.get_body_state(body, epoch)
        return s.position, s.velocity

    def cost(self, x: np.ndarray) -> float:
        """Objective value for the optimizer (km/s); failures map to ``INFEASIBLE_COST``."""
        self.n_evaluations += 1
        try:
            return self.evaluate(x).total_delta_v_km_s
        except (PhysicsError, ValueError, ZeroDivisionError, FloatingPointError, OverflowError):
            return INFEASIBLE_COST

    def evaluate(self, x: np.ndarray) -> MGA1DSMTrajectory:
        """Fully evaluate a decision vector. Raises :class:`PhysicsError` on failure."""
        p = self.problem
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (p.dimension,):
            raise ValueError(f"Decision vector must have {p.dimension} entries, got {x.shape}.")
        n = p.n_legs
        t0, vinf_launch, u, v = x[0], x[1], x[2], x[3]
        etas = x[4 : 4 + 2 * n : 2]
        tofs = x[5 : 5 + 2 * n : 2]
        rps = x[4 + 2 * n :: 2]
        betas = x[5 + 2 * n :: 2]

        # Encounter epochs: launch, then periapsis epochs of each flyby, then arrival.
        epochs = t0 + np.concatenate([[0.0], np.cumsum(tofs)])
        states = [self._state(body, float(ep)) for body, ep in zip(p.sequence, epochs)]

        r_body, v_body = states[0]
        # Start of the current heliocentric arc: the planet centre (launch, and every
        # flyby in the patched model) or, in the three-body model, the periapsis of
        # the previous flyby, from which the arc is integrated under Sun + planet.
        from_periapsis: tuple[CelestialBody, float, np.ndarray, float, float] | None = None
        t_start = float(t0)
        r_start = r_body
        v_start = v_body + vinf_launch * _launch_direction(u, v, r_body, v_body)

        legs: list[LegReport] = []
        flybys: list[FlybyReport] = []
        total_dsm = 0.0
        v_inf_arr = 0.0
        for i in range(n):
            resonance = None
            if p.sequence[i] == p.sequence[i + 1]:
                r_b, v_b = states[i]
                v_dep = v_start if i == 0 or not self.three_body else self._last_v_inf + v_b
                resonance = _orbital_period(r_b, v_dep, MU_SUN) / _orbital_period(r_b, v_b, MU_SUN)

            # The DSM epoch is a fraction of the encounter-to-encounter time of flight in
            # both models, so a decision vector means the same thing in each.
            t_dsm = float(epochs[i] + etas[i] * tofs[i])
            if from_periapsis is not None:
                fb_body, fb_epoch, fb_vinf, fb_rp, fb_beta = from_periapsis
                r_dsm, v_before = propagate_from_periapsis(
                    self.kernel,
                    fb_body,
                    fb_epoch,
                    fb_vinf,
                    fb_rp,
                    fb_beta,
                    t_dsm,
                    track=self._track(fb_body, fb_epoch, t_dsm),
                )
            else:
                r_dsm, v_before = propagate_kepler(r_start, v_start, t_dsm - t_start, MU_SUN)
            max_revs = p.leg_max_revs[i] if p.leg_max_revs else 0
            target = p.sequence[i + 1]
            last = i == n - 1
            v_after, v_inf_in, revs = self._arrive(
                target,
                float(epochs[i + 1]),
                states[i + 1],
                r_dsm,
                t_dsm,
                v_before,
                max_revs,
                rp=float(rps[i]) if not last else None,
                beta=float(betas[i]) if not last else 0.0,
            )
            dsm = float(np.linalg.norm(v_after - v_before))
            total_dsm += dsm
            legs.append(
                LegReport(
                    origin=p.sequence[i].value,
                    destination=target.value,
                    departure_epoch_j2000=float(epochs[i]),
                    tof_days=float(tofs[i]) / DAY,
                    dsm_epoch_j2000=t_dsm,
                    dsm_delta_v_km_s=dsm,
                    lambert_revs=revs,
                    resonance_period_ratio=resonance,
                )
            )
            if last:
                v_inf_arr = float(np.linalg.norm(v_inf_in))
                break

            # Flyby at body i + 1.
            body = target
            mu = GM[body.value]
            rp, beta = float(rps[i]), float(betas[i])
            r_b, v_b = states[i + 1]
            v_inf_out, delta = unpowered_flyby(v_inf_in, v_b, rp, beta, mu)
            if self.three_body:
                from_periapsis = (body, float(epochs[i + 1]), v_inf_in, rp, beta)
                self._last_v_inf = v_inf_out
            else:
                t_start, r_start, v_start = float(epochs[i + 1]), r_b, v_b + v_inf_out
            flybys.append(
                FlybyReport(
                    body=body.value,
                    epoch_j2000=float(epochs[i + 1]),
                    v_inf_km_s=float(np.linalg.norm(v_inf_in)),
                    periapsis_radius_km=rp,
                    altitude_km=rp - PHYSICAL_RADIUS[body],
                    turn_angle_deg=math.degrees(delta),
                    bplane_angle_deg=math.degrees(beta),
                )
            )

        dest = p.sequence[-1]
        arrival_dv = (
            p.capture_orbit.insertion_delta_v(v_inf_arr, GM[dest.value])
            if p.capture_orbit is not None
            else v_inf_arr
        )
        total = total_dsm + arrival_dv + (vinf_launch if p.count_launch_vinf else 0.0)
        if not math.isfinite(total):
            raise PhysicsError("Non-finite trajectory cost.")
        return MGA1DSMTrajectory(
            total_delta_v_km_s=total,
            launch_epoch_j2000=float(t0),
            launch_vinf_km_s=float(vinf_launch),
            launch_c3_km2_s2=float(vinf_launch) ** 2,
            total_dsm_km_s=total_dsm,
            arrival_epoch_j2000=float(epochs[-1]),
            arrival_vinf_km_s=v_inf_arr,
            arrival_delta_v_km_s=arrival_dv,
            legs=legs,
            flybys=flybys,
            sequence=[b.value for b in p.sequence],
            flyby_model=self.flyby_model,
        )

    def _track(self, body: CelestialBody, epoch: float, t_other: float) -> PlanetTrack:
        """Ephemeris track of ``body`` covering [epoch, t_other], reused within an evaluation."""
        key = (body, round(epoch, 3))
        track = self._tracks.pop(key, None)
        lo, hi = min(epoch, t_other), max(epoch, t_other)
        if track is None or not track.covers(lo, hi):
            if track is not None:
                lo, hi = min(lo, track.t0), max(hi, track.t1)
            pad = 0.02 * (hi - lo) + 3600.0
            track = PlanetTrack(self.kernel, body, lo - pad, hi + pad)
        self._tracks[key] = track
        while len(self._tracks) > _MAX_TRACKS:
            self._tracks.pop(next(iter(self._tracks)))
        return track

    def _arrive(
        self,
        body: CelestialBody,
        epoch: float,
        body_state: tuple[np.ndarray, np.ndarray],
        r_dsm: np.ndarray,
        t_dsm: float,
        v_before: np.ndarray,
        max_revs: int,
        rp: float | None,
        beta: float,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Post-DSM arc to the next encounter.

        Returns the post-DSM velocity, the incoming excess velocity and the number of
        Lambert revolutions. In the patched model the arc is a Lambert arc to the planet
        centre at the encounter epoch. In the three-body model it is the backward
        integration (Sun + planet) from the encounter's periapsis, and the incoming
        excess velocity is solved so that it passes through the DSM point.
        """
        r_b, v_b = body_state
        tof = epoch - t_dsm
        v_after, v_arr, revs, branch = _best_lambert(r_dsm, r_b, tof, v_before, max_revs)
        v_inf = v_arr - v_b
        if not self.three_body:
            return v_after, v_inf, revs

        if rp is None:  # capture: periapsis of the capture orbit
            if self.problem.capture_orbit is None:
                return v_after, v_inf, revs
            rp = self.problem.capture_orbit.periapsis_radius_km
        track = self._track(body, epoch, t_dsm)
        tol_km = max(_THREE_BODY_TOL_KM, _THREE_BODY_TOL_KM_S * tof)
        # Solve G(v_inf) = 0 with G = L(r_dsm) - L(r_back(v_inf)), where L(r) is the arrival
        # velocity of the Sun-only Lambert arc from r to the planet centre: a well-scaled
        # two-body surrogate whose Jacobian is close to -I, refined by Broyden updates.
        target = v_arr
        jac_inv = -np.eye(3)
        g_prev: np.ndarray | None = None
        step: np.ndarray | None = None
        for _ in range(_THREE_BODY_MAX_ITER):
            r_back, v_back = propagate_from_periapsis(
                self.kernel, body, epoch, v_inf, rp, beta, t_dsm, track=track
            )
            if float(np.linalg.norm(r_back - r_dsm)) < tol_km:
                return v_back, v_inf, revs
            _, s_arr = _lambert(r_back, r_b, tof, revs, branch)
            g = target - s_arr
            if g_prev is not None and step is not None:
                dg = g - g_prev
                denom = float(step @ jac_inv @ dg)
                if abs(denom) > 1e-30:
                    jac_inv = jac_inv + np.outer(step - jac_inv @ dg, step @ jac_inv) / denom
            step = -(jac_inv @ g)
            v_inf = v_inf + step
            g_prev = g
        raise PhysicsError("Three-body half-leg did not reach the DSM point.")


@dataclass
class MGA1DSMResult:
    best: MGA1DSMTrajectory | None
    best_x: np.ndarray | None
    n_evaluations: int
    wall_time_s: float
    restart_costs: list[float] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.best is not None and self.best.total_delta_v_km_s < INFEASIBLE_COST

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "n_evaluations": self.n_evaluations,
            "wall_time_s": round(self.wall_time_s, 3),
            "restart_costs_km_s": [round(c, 6) for c in self.restart_costs],
            "best": self.best.to_dict() if self.best else None,
            "best_x": self.best_x.tolist() if self.best_x is not None else None,
        }


class _UnitCubeObjective:
    """The evaluator's cost on the unit cube [0, 1]^d (decision variables rescaled)."""

    def __init__(self, evaluator: MGA1DSMEvaluator) -> None:
        self.evaluator = evaluator
        b = np.array(evaluator.problem.bounds(), dtype=np.float64)
        self.lo, self.span = b[:, 0], b[:, 1] - b[:, 0]

    def to_x(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(self.lo + np.clip(z, 0.0, 1.0) * self.span, dtype=np.float64)

    def to_z(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, dtype=np.float64) - self.lo) / self.span, 0.0, 1.0)

    def __call__(self, z: np.ndarray) -> float:
        return self.evaluator.cost(self.to_x(z))


def _local_search(
    f: _UnitCubeObjective, z0: np.ndarray, maxiter: int, fd_step: float = 1.0e-7
) -> tuple[np.ndarray, float]:
    """Bounded quasi-Newton refinement (L-BFGS-B, finite-difference gradients)."""
    res = minimize(
        f,
        z0,
        method="L-BFGS-B",
        bounds=[(0.0, 1.0)] * len(z0),
        options={"maxiter": maxiter, "eps": fd_step},
    )
    z, cost = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0), float(res.fun)
    start_cost = f(z0)
    if start_cost <= cost:
        return np.asarray(z0, dtype=np.float64), start_cost
    return z, cost


def _basin_hopping(
    f: _UnitCubeObjective,
    z0: np.ndarray,
    cost0: float,
    rng: np.random.Generator,
    max_no_improve: int,
    radius: float,
    local_maxiter: int,
) -> tuple[np.ndarray, float]:
    """Monotonic basin hopping: perturb the incumbent, re-optimize locally, accept
    only improvements; stop after ``max_no_improve`` consecutive failures."""
    z_best, c_best = _local_search(f, z0, local_maxiter)
    if cost0 < c_best:
        z_best, c_best = np.asarray(z0, dtype=np.float64), cost0
    misses = 0
    while misses < max_no_improve:
        trial = np.clip(z_best + rng.uniform(-radius, radius, size=z_best.size), 0.0, 1.0)
        if f(trial) >= INFEASIBLE_COST:
            misses += 1
            continue
        z, c = _local_search(f, trial, local_maxiter)
        if c < c_best - 1e-9:
            z_best, c_best, misses = z, c, 0
        else:
            misses += 1
    return z_best, c_best


def optimize_mga_1dsm(
    problem: MGA1DSMProblem,
    kernel: PhysicsKernel,
    seed: int = 0,
    n_restarts: int = 4,
    maxiter: int = 400,
    popsize: int = 15,
    tol: float = 1e-8,
    mbh_max_no_improve: int = 40,
    mbh_radius: float = 0.05,
    local_maxiter: int = 200,
) -> MGA1DSMResult:
    """Global search: differential evolution followed by monotonic basin hopping.

    Each of ``n_restarts`` independent runs explores the box with SciPy's
    ``differential_evolution`` (Latin-hypercube start, ``maxiter`` generations of
    ``popsize * d`` members), then refines its best point with monotonic basin
    hopping (MBH; Leary 2000, used for MGA-1DSM by Vasile et al. 2011 and the
    ESA GTOP benchmarks): random perturbations of size ``mbh_radius`` (fraction
    of each variable's range) followed by L-BFGS-B local searches, accepting
    only improvements, until ``mbh_max_no_improve`` consecutive hops fail. All
    searches run on the unit cube so every variable is equally scaled. Results
    are deterministic for a given ``seed``; the best run is returned.
    """
    evaluator = MGA1DSMEvaluator(problem, kernel)
    f = _UnitCubeObjective(evaluator)
    dim = problem.dimension
    start = time.perf_counter()
    best_z: np.ndarray | None = None
    best_cost = math.inf
    restart_costs: list[float] = []
    for k in range(n_restarts):
        res = differential_evolution(
            f,
            [(0.0, 1.0)] * dim,
            seed=seed + k,
            maxiter=maxiter,
            popsize=popsize,
            tol=tol,
            mutation=(0.5, 1.0),
            recombination=0.9,
            init="latinhypercube",
            polish=False,
            updating="immediate",
        )
        de_cost = float(res.fun)
        z, cost = np.asarray(res.x, dtype=np.float64), de_cost
        if de_cost < INFEASIBLE_COST and mbh_max_no_improve > 0:
            rng = np.random.default_rng(seed + 10_000 + k)
            z, cost = _basin_hopping(
                f, z, de_cost, rng, mbh_max_no_improve, mbh_radius, local_maxiter
            )
        restart_costs.append(cost)
        logger.info(
            "MGA-1DSM run %d/%d: DE %.4f km/s -> MBH %.4f km/s", k + 1, n_restarts, de_cost, cost
        )
        if cost < best_cost:
            best_cost, best_z = cost, z

    best_x = f.to_x(best_z) if best_z is not None else None
    best = (
        evaluator.evaluate(best_x) if best_x is not None and best_cost < INFEASIBLE_COST else None
    )
    return MGA1DSMResult(
        best=best,
        best_x=best_x,
        n_evaluations=evaluator.n_evaluations,
        wall_time_s=time.perf_counter() - start,
        restart_costs=restart_costs,
    )


def refine_three_body(
    problem: MGA1DSMProblem,
    kernel: PhysicsKernel,
    x0: np.ndarray,
    local_maxiter: int = 100,
    method: Literal["lbfgs", "neural", "linear"] = "lbfgs",
    budget: int = 300,
    seed: int = 0,
) -> MGA1DSMResult:
    """Re-optimize a patched-conic solution locally under the three-body flyby model.

    The patched optimum is first re-evaluated with every half-leg integrated under
    Sun + planet gravity, then re-optimized to remove the extra DSM Δv that the
    more accurate model requires. ``restart_costs`` holds the three-body cost
    before and after.

    ``method``:

    * ``"lbfgs"``: bounded L-BFGS-B on the three-body cost with finite-difference
      gradients (``local_maxiter`` iterations, d + 1 evaluations per gradient).
    * ``"neural"``: multi-fidelity trust region
      (:func:`astra.optimization.multifidelity.multifidelity_trust_region`). A
      neural-network ensemble learns the difference between the three-body and the
      patched cost from at most ``budget`` three-body evaluations, and the search
      runs on the patched model plus that learned correction.
    * ``"linear"``: the same, with a linear correction (the non-neural ablation).

    On Galileo VEEGA (docs/validation/galileo_neural_multifidelity.md) the neural
    method is ahead for budgets below about 95 three-body evaluations and L-BFGS-B
    beyond that; the linear correction is worse than both at every budget.
    """
    evaluator = MGA1DSMEvaluator(problem, kernel, flyby_model="three_body")
    f = _UnitCubeObjective(evaluator)
    start = time.perf_counter()
    z0 = f.to_z(x0)
    initial = f(z0)
    if method == "lbfgs":
        z, cost = _local_search(f, z0, local_maxiter, fd_step=_FD_STEP_THREE_BODY)
    else:
        from astra.neural.correction import CorrectionModel, LinearCorrection, NeuralCorrection
        from astra.optimization.multifidelity import multifidelity_trust_region

        f_low = _UnitCubeObjective(MGA1DSMEvaluator(problem, kernel, flyby_model="patched"))
        model: CorrectionModel = (
            NeuralCorrection(seed=seed) if method == "neural" else LinearCorrection()
        )
        mf = multifidelity_trust_region(
            f_low, f, z0, model, budget=budget, seed=seed, infeasible=INFEASIBLE_COST
        )
        z, cost = mf.z_best, mf.f_best
    best_x = f.to_x(z)
    best = evaluator.evaluate(best_x) if cost < INFEASIBLE_COST else None
    return MGA1DSMResult(
        best=best,
        best_x=best_x if best is not None else None,
        n_evaluations=evaluator.n_evaluations,
        wall_time_s=time.perf_counter() - start,
        restart_costs=[initial, cost],
    )


def problem_from_mission(
    mission: CompiledMission,
    vinf_launch_bounds: tuple[float, float] = (0.5, 5.0),
    eta_bounds: tuple[float, float] = (0.05, 0.95),
) -> MGA1DSMProblem:
    """Build an :class:`MGA1DSMProblem` from a compiled multi-body mission.

    Uses the mission's launch window, per-leg TOF bounds, per-flyby periapsis
    altitude bounds and per-leg revolution limits. The capture orbit is taken
    from the destination orbit (circular at ``capture_altitude_km`` or elliptical
    up to ``capture_apoapsis_km``).
    """
    if not mission.flyby_sequence:
        raise ValueError("MGA-1DSM needs a mission with a flyby_sequence.")
    sequence = (
        mission.origin_body,
        *(CelestialBody[fb["body"].upper()] for fb in mission.flyby_sequence),
        mission.destination_body,
    )
    rp_bounds = tuple(
        (
            PHYSICAL_RADIUS[body] + float(fb["min_alt_km"]),
            PHYSICAL_RADIUS[body] + float(fb["max_alt_km"]),
        )
        for body, fb in zip(sequence[1:-1], mission.flyby_sequence)
    )
    r_dest = PHYSICAL_RADIUS[mission.destination_body]
    rp_cap = r_dest + mission.capture_altitude_km
    ra_cap = mission.capture_apoapsis_km if mission.capture_apoapsis_km else rp_cap
    return MGA1DSMProblem(
        sequence=sequence,
        t0_bounds=(mission.departure_epoch_start, mission.departure_epoch_end),
        vinf_launch_bounds=vinf_launch_bounds,
        tof_bounds=tuple(mission.leg_tof_bounds),
        rp_bounds=rp_bounds,
        eta_bounds=eta_bounds,
        leg_max_revs=tuple(mission.leg_max_revs) if mission.leg_max_revs else (),
        capture_orbit=CaptureOrbit(rp_cap, ra_cap),
    )
