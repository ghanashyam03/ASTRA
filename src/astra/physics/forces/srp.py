"""Solar Radiation Pressure force model with a conical (umbra/penumbra) shadow model."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from astra.physics.forces.gravity import ForceModel
from astra.state.orbital_state import PHYSICAL_RADIUS, CelestialBody

if TYPE_CHECKING:
    from astra.physics.kernel import PhysicsKernel

SUN_RADIUS_KM: float = PHYSICAL_RADIUS[CelestialBody.SUN]


def shadow_fraction(
    r_sc: np.ndarray,
    r_occulter: np.ndarray,
    occulter_radius_km: float,
    sun_radius_km: float = SUN_RADIUS_KM,
) -> float:
    """Fraction of the solar disk visible from the spacecraft (1 = full sun, 0 = umbra).

    Implements the conical shadow model of Montenbruck & Gill, *Satellite Orbits*
    (2000), §3.4.2: the Sun and the occulting body are treated as disks with
    apparent angular radii ``a`` and ``b`` separated by angle ``c`` as seen from the
    spacecraft. The visible fraction is ``1 - A / (pi a^2)`` where ``A`` is the
    area of the overlapping disk segment, covering umbra, penumbra and annular
    eclipses.

    Parameters
    ----------
    r_sc : np.ndarray
        Spacecraft position relative to the Sun's centre (km).
    r_occulter : np.ndarray
        Occulting body's position relative to the Sun's centre (km).
    occulter_radius_km : float
        Occulting body's radius (km).
    sun_radius_km : float, optional
        Solar radius (km).

    Returns
    -------
    float
        Visible solar fraction in ``[0, 1]``.
    """
    to_sun = -np.asarray(r_sc, dtype=np.float64)
    to_occ = np.asarray(r_occulter, dtype=np.float64) - np.asarray(r_sc, dtype=np.float64)
    d_sun = float(np.linalg.norm(to_sun))
    d_occ = float(np.linalg.norm(to_occ))

    if d_sun <= sun_radius_km:
        return 1.0  # inside the Sun: shadowing is meaningless
    if d_occ <= occulter_radius_km:
        return 0.0  # at or below the occulter's surface: fully blocked

    a = math.asin(sun_radius_km / d_sun)
    b = math.asin(occulter_radius_km / d_occ)
    cos_c = float(np.dot(to_sun, to_occ)) / (d_sun * d_occ)
    c = math.acos(min(1.0, max(-1.0, cos_c)))

    if c >= a + b:
        return 1.0  # disks do not overlap: full sunlight
    if c <= b - a:
        return 0.0  # occulter covers the whole solar disk: umbra
    if c <= a - b:
        return 1.0 - (b * b) / (a * a)  # occulter fully inside solar disk: annular

    # Partial overlap (penumbra): area of the lens formed by two intersecting circles.
    x = (c * c + a * a - b * b) / (2.0 * c)
    y = math.sqrt(max(a * a - x * x, 0.0))
    overlap = (
        a * a * math.acos(min(1.0, max(-1.0, x / a)))
        + b * b * math.acos(min(1.0, max(-1.0, (c - x) / b)))
        - c * y
    )
    return min(1.0, max(0.0, 1.0 - overlap / (math.pi * a * a)))


@dataclass(frozen=True)
class Occulter:
    """A body that can cast a shadow on the spacecraft.

    ``position_fn(t)`` returns the body's heliocentric position (km) at the
    propagator's local time ``t`` (seconds).
    """

    radius_km: float
    position_fn: Callable[[float], np.ndarray]

    @classmethod
    def fixed(cls, position_km: np.ndarray, radius_km: float) -> Occulter:
        """An occulter at a fixed heliocentric position (useful for short arcs and tests)."""
        pos = np.asarray(position_km, dtype=np.float64).copy()
        return cls(radius_km=float(radius_km), position_fn=lambda _t: pos)

    @classmethod
    def from_ephemeris(
        cls, kernel: PhysicsKernel, body: str, reference_epoch_j2000: float
    ) -> Occulter:
        """An occulter whose position is read from the kernel ephemeris.

        Mirrors :class:`EphemerisThirdBodyPerturbation`: local time ``t`` maps to
        the real epoch ``reference_epoch_j2000 + t``.
        """
        cb = CelestialBody[body.upper()]

        def position(t: float) -> np.ndarray:
            return kernel.get_body_state(cb, reference_epoch_j2000 + t).position

        return cls(radius_km=PHYSICAL_RADIUS[cb], position_fn=position)


class SolarRadiationPressure(ForceModel):
    """Solar Radiation Pressure (SRP) force model.

    The spacecraft is modelled with a constant Sun-facing cross-section
    ("cannonball" model); the acceleration points directly away from the Sun.
    When ``occulters`` are supplied, the acceleration is scaled by the visible
    solar fraction from :func:`shadow_fraction`, so it drops to zero in umbra and
    varies smoothly through penumbra. With no occulters the spacecraft is assumed
    to be in full sunlight.
    """

    def __init__(
        self,
        area_m2: float,
        mass_kg: float,
        Cr: float = 1.8,  # noqa: N803
        AU: float = 1.496e8,  # noqa: N803
        P_solar: float = 4.56e-6,  # noqa: N803
        occulters: Sequence[Occulter] = (),
        sun_radius_km: float = SUN_RADIUS_KM,
    ) -> None:
        """Initialize SolarRadiationPressure model.

        Parameters
        ----------
        area_m2 : float
            Spacecraft cross-sectional area in m^2.
        mass_kg : float
            Spacecraft mass in kg.
        Cr : float, optional
            Reflectivity coefficient (1.0 = absorb, 2.0 = reflect), by default 1.8.
        AU : float, optional
            Astronomical Unit distance in km, by default 1.496e8.
        P_solar : float, optional
            Solar pressure at 1 AU in N/m^2, by default 4.56e-6.
        occulters : Sequence[Occulter], optional
            Bodies that may shadow the spacecraft. Empty (default) means always sunlit.
        sun_radius_km : float, optional
            Solar radius used by the shadow model, in km.
        """
        self.area_m2 = float(area_m2)
        self.mass_kg = float(mass_kg)
        self.Cr = float(Cr)
        self.AU = float(AU)
        self.P_solar = float(P_solar)
        self.occulters = tuple(occulters)
        self.sun_radius_km = float(sun_radius_km)

    def illumination(self, r_sc: np.ndarray, t: float) -> float:
        """Visible solar fraction at heliocentric position ``r_sc`` and local time ``t``.

        With several occulters the smallest visible fraction is used. This is exact
        whenever at most one body shadows the spacecraft at a time, which holds for
        all realistic interplanetary geometries.
        """
        nu = 1.0
        for occ in self.occulters:
            nu = min(
                nu, shadow_fraction(r_sc, occ.position_fn(t), occ.radius_km, self.sun_radius_km)
            )
            if nu == 0.0:
                break
        return nu

    def acceleration(self, state_vec: np.ndarray, t: float) -> np.ndarray:
        """Compute SRP acceleration.

        Parameters
        ----------
        state_vec : np.ndarray
            6-element state vector [x, y, z, vx, vy, vz] in km and km/s.
            Position components represent the displacement relative to the Sun.
        t : float
            Current time in seconds.

        Returns
        -------
        np.ndarray
            3-element acceleration vector [ax, ay, az] in km/s^2.
        """
        r_sc = state_vec[:3]
        r_mag = float(np.linalg.norm(r_sc))
        if r_mag < 1e-6:
            return np.zeros(3, dtype=np.float64)

        nu = self.illumination(r_sc, t) if self.occulters else 1.0
        if nu == 0.0:
            return np.zeros(3, dtype=np.float64)

        # Radiation pressure pushes the spacecraft directly away from the Sun.
        anti_sun_direction = r_sc / r_mag
        pressure = self.P_solar * ((self.AU / r_mag) ** 2)
        a_srp = nu * (self.Cr * self.area_m2 * pressure / self.mass_kg) * anti_sun_direction * 1e-3
        return a_srp.astype(np.float64)
