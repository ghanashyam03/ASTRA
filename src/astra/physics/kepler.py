"""Analytic two-body (Kepler) propagation with universal variables.

Propagates a state on a conic (elliptic, parabolic or hyperbolic) in closed form
using the universal anomaly ``chi`` and Lagrange coefficients, following Curtis,
*Orbital Mechanics for Engineering Students*, Algorithms 3.3 and 3.4. It is
orders of magnitude faster than numerical integration and exact to round-off,
which makes it suitable inside global trajectory optimizers.
"""

from __future__ import annotations

import math

import numpy as np

from astra.physics.exceptions import PropagationError


def stumpff_c(z: float) -> float:
    """Stumpff function C(z)."""
    if z > 1e-8:
        return (1.0 - math.cos(math.sqrt(z))) / z
    if z < -1e-8:
        return (math.cosh(math.sqrt(-z)) - 1.0) / (-z)
    return 0.5 - z / 24.0 + z * z / 720.0


def stumpff_s(z: float) -> float:
    """Stumpff function S(z)."""
    if z > 1e-8:
        sz = math.sqrt(z)
        return (sz - math.sin(sz)) / (sz**3)
    if z < -1e-8:
        sz = math.sqrt(-z)
        return (math.sinh(sz) - sz) / (sz**3)
    return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0


# |z| beyond which cosh/sinh(sqrt(-z)) overflow a double (sqrt(-z) > ~709).
_Z_OVERFLOW = -(700.0**2)


def _kepler_residual(
    chi: float, dt: float, r0: float, vr0: float, alpha: float, sqrt_mu: float
) -> tuple[float, float]:
    """Universal Kepler equation residual F(chi) = sqrt(mu) (t(chi) - dt) and dF/dchi.

    F is strictly increasing in chi (dF/dchi = r > 0). Where the hyperbolic
    Stumpff functions would overflow, F is reported as +/-inf with the sign of chi,
    which is correct for any root-bracketing purpose.
    """
    z = alpha * chi * chi
    if z < _Z_OVERFLOW:
        return math.copysign(math.inf, chi), math.inf
    c, s = stumpff_c(z), stumpff_s(z)
    f = (
        r0 * vr0 / sqrt_mu * chi * chi * c
        + (1.0 - alpha * r0) * chi**3 * s
        + r0 * chi
        - sqrt_mu * dt
    )
    df = r0 * vr0 / sqrt_mu * chi * (1.0 - z * s) + (1.0 - alpha * r0) * chi * chi * c + r0
    return f, df


def _universal_anomaly(
    dt: float, r0: float, vr0: float, alpha: float, mu: float, tol: float, max_iter: int
) -> float:
    """Solve the universal Kepler equation for chi (safeguarded Newton iteration).

    Because F(chi) is strictly increasing with F(0) = -sqrt(mu) dt, the root has the
    sign of ``dt``. The root is bracketed between 0 and an expanding guess, then
    Newton steps are taken, falling back to bisection whenever a step would leave
    the bracket. This converges for every conic, including very hyperbolic arcs
    where plain Newton overshoots into overflow.
    """
    sqrt_mu = math.sqrt(mu)
    if alpha > 1e-12:  # ellipse: classic initial guess
        chi = sqrt_mu * abs(alpha) * dt
    elif alpha < -1e-12:  # hyperbola: Vallado's initial guess
        a = 1.0 / alpha
        sign = 1.0 if dt >= 0.0 else -1.0
        arg = (-2.0 * mu * alpha * dt) / (r0 * vr0 + sign * math.sqrt(-mu * a) * (1.0 - r0 * alpha))
        chi = sign * math.sqrt(-a) * math.log(arg) if arg > 0.0 else sqrt_mu * abs(alpha) * dt
    else:  # near-parabolic
        chi = sqrt_mu * dt / r0
    if not math.isfinite(chi) or chi == 0.0 or (chi > 0.0) != (dt > 0.0):
        chi = sqrt_mu * dt / r0

    # Bracket [lo, hi] with F(lo) < 0 < F(hi).
    lo, hi = (0.0, chi) if dt > 0.0 else (chi, 0.0)
    for _ in range(max_iter):
        f_end, _ = _kepler_residual(hi if dt > 0.0 else lo, dt, r0, vr0, alpha, sqrt_mu)
        if (f_end > 0.0) if dt > 0.0 else (f_end < 0.0):
            break
        if dt > 0.0:
            lo, hi = hi, 2.0 * hi
        else:
            lo, hi = 2.0 * lo, lo
    else:
        raise PropagationError(f"Could not bracket the universal anomaly for dt={dt:.6g} s")

    chi = min(max(chi, lo), hi)
    for _ in range(max_iter):
        f, df = _kepler_residual(chi, dt, r0, vr0, alpha, sqrt_mu)
        if f == 0.0:
            return chi
        if f > 0.0:
            hi = chi
        else:
            lo = chi
        step = f / df if math.isfinite(f) and math.isfinite(df) and df > 0.0 else math.inf
        candidate = chi - step
        if not (lo < candidate < hi):
            candidate = 0.5 * (lo + hi)
        if abs(candidate - chi) <= tol * max(1.0, abs(candidate)) or hi - lo <= tol * max(
            1.0, abs(candidate)
        ):
            return candidate
        chi = candidate
    raise PropagationError(f"Universal Kepler equation did not converge for dt={dt:.6g} s")


def propagate_kepler(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    mu: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate position and velocity by ``dt`` seconds on a two-body conic.

    Parameters
    ----------
    r0, v0 : np.ndarray
        Initial position [km] and velocity [km/s] relative to the central body.
    dt : float
        Propagation time [s]; may be negative (backwards propagation).
    mu : float
        Central body gravitational parameter [km^3/s^2].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Final position [km] and velocity [km/s].

    Raises
    ------
    PropagationError
        If the state is degenerate or the Kepler equation fails to converge.
    """
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    if dt == 0.0:
        return r0.copy(), v0.copy()

    r0_mag = float(np.linalg.norm(r0))
    if r0_mag < 1e-9:
        raise PropagationError("Cannot propagate from the central body's centre (|r0| = 0).")
    v0_mag2 = float(np.dot(v0, v0))
    vr0 = float(np.dot(r0, v0)) / r0_mag
    alpha = 2.0 / r0_mag - v0_mag2 / mu  # reciprocal semi-major axis

    chi = _universal_anomaly(dt, r0_mag, vr0, alpha, mu, tol, max_iter)
    z = alpha * chi * chi
    c, s = stumpff_c(z), stumpff_s(z)
    sqrt_mu = math.sqrt(mu)

    f = 1.0 - chi * chi / r0_mag * c
    g = dt - chi**3 / sqrt_mu * s
    r = f * r0 + g * v0
    r_mag = float(np.linalg.norm(r))
    fdot = sqrt_mu / (r_mag * r0_mag) * (z * s - 1.0) * chi
    gdot = 1.0 - chi * chi / r_mag * c
    v = fdot * r0 + gdot * v0
    return r, v
