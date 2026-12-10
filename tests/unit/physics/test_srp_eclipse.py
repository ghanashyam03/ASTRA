"""Tests for the conical (umbra/penumbra) shadow model used by SolarRadiationPressure."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from astra.physics.forces.srp import (
    SUN_RADIUS_KM,
    Occulter,
    SolarRadiationPressure,
    shadow_fraction,
)
from astra.state.orbital_state import PHYSICAL_RADIUS, CelestialBody

AU = 1.496e8
R_EARTH = PHYSICAL_RADIUS[CelestialBody.EARTH]
EARTH = np.array([AU, 0.0, 0.0])


def _geometry(
    a_target: float, b_target: float, c_target: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Spacecraft/occulter positions producing given apparent radii a, b and separation c."""
    d_sun = SUN_RADIUS_KM / math.sin(a_target)
    r_sc = np.array([d_sun, 0.0, 0.0])  # Sun direction from the spacecraft is -x
    d_occ = 1.0e6
    radius = d_occ * math.sin(b_target)
    direction = np.array([-math.cos(c_target), math.sin(c_target), 0.0])
    return r_sc, r_sc + d_occ * direction, radius


def _grid_visible_fraction(a: float, b: float, c: float, n: int = 1201) -> float:
    """Independent estimate: share of solar disk (radius a) not covered by disk b at offset c."""
    xs = np.linspace(-a, a, n)
    x, y = np.meshgrid(xs, xs)
    on_sun = x**2 + y**2 <= a**2
    covered = (x - c) ** 2 + y**2 <= b**2
    return float(np.sum(on_sun & ~covered) / np.sum(on_sun))


def test_full_sun_on_day_side() -> None:
    r_sc = EARTH - np.array([R_EARTH + 500.0, 0.0, 0.0])  # between the Sun and Earth
    assert shadow_fraction(r_sc, EARTH, R_EARTH) == 1.0


def test_umbra_directly_behind_earth() -> None:
    r_sc = EARTH + np.array([R_EARTH + 500.0, 0.0, 0.0])  # LEO, anti-sun side
    assert shadow_fraction(r_sc, EARTH, R_EARTH) == 0.0


def test_far_beyond_umbra_tip_is_annular() -> None:
    """Earth's umbra ends ~1.38e6 km behind it; beyond that only an annular eclipse remains."""
    r_sc = EARTH + np.array([3.0e6, 0.0, 0.0])
    nu = shadow_fraction(r_sc, EARTH, R_EARTH)
    a = math.asin(SUN_RADIUS_KM / np.linalg.norm(r_sc))
    b = math.asin(R_EARTH / 3.0e6)
    assert nu == pytest.approx(1.0 - (b / a) ** 2, rel=1e-12)
    assert 0.0 < nu < 1.0


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [
        (4.6e-3, 0.80e-3, 4.2e-3),  # small occulter on the limb
        (4.6e-3, 6.00e-3, 8.0e-3),  # large occulter, shallow penumbra
        (4.6e-3, 6.00e-3, 2.0e-3),  # large occulter, deep penumbra
        (4.6e-3, 4.60e-3, 4.6e-3),  # equal disks, half offset
    ],
)
def test_penumbra_matches_independent_area_integration(a: float, b: float, c: float) -> None:
    r_sc, r_occ, radius = _geometry(a, b, c)
    nu = shadow_fraction(r_sc, r_occ, radius)
    assert nu == pytest.approx(_grid_visible_fraction(a, b, c), abs=2e-3)


def test_fraction_is_continuous_and_monotonic_across_shadow_edge() -> None:
    """Moving the spacecraft out of Earth's shadow, illumination rises from 0 to 1 without jumps."""
    offsets = np.linspace(R_EARTH - 200.0, R_EARTH + 200.0, 801)
    nus = [shadow_fraction(EARTH + np.array([20000.0, 0.0, z]), EARTH, R_EARTH) for z in offsets]
    assert nus[0] == 0.0
    assert nus[-1] == 1.0
    assert all(n2 >= n1 - 1e-12 for n1, n2 in zip(nus, nus[1:]))
    assert max(abs(n2 - n1) for n1, n2 in zip(nus, nus[1:])) < 0.05
    assert any(0.0 < n < 1.0 for n in nus)


def test_inside_occulter_is_dark() -> None:
    assert shadow_fraction(EARTH + np.array([100.0, 0.0, 0.0]), EARTH, R_EARTH) == 0.0


def test_srp_acceleration_scales_with_illumination() -> None:
    srp_open = SolarRadiationPressure(area_m2=10.0, mass_kg=1000.0)
    srp_shadowed = SolarRadiationPressure(
        area_m2=10.0, mass_kg=1000.0, occulters=[Occulter.fixed(EARTH, R_EARTH)]
    )

    day = np.concatenate([EARTH - np.array([R_EARTH + 500.0, 0.0, 0.0]), np.zeros(3)])
    night = np.concatenate([EARTH + np.array([R_EARTH + 500.0, 0.0, 0.0]), np.zeros(3)])

    assert np.allclose(srp_shadowed.acceleration(day, 0.0), srp_open.acceleration(day, 0.0))
    assert np.array_equal(srp_shadowed.acceleration(night, 0.0), np.zeros(3))
    # Without occulters the legacy always-sunlit behaviour is preserved.
    assert np.linalg.norm(srp_open.acceleration(night, 0.0)) > 0.0
    # Radiation pressure points away from the Sun.
    assert srp_open.acceleration(day, 0.0)[0] > 0.0


def test_occulter_from_ephemeris_uses_reference_epoch() -> None:
    queried: list[float] = []

    def get_body_state(body: CelestialBody, epoch: float) -> SimpleNamespace:
        queried.append(epoch)
        assert body is CelestialBody.EARTH
        return SimpleNamespace(position=EARTH)

    kernel = SimpleNamespace(get_body_state=get_body_state)
    occ = Occulter.from_ephemeris(kernel, "earth", reference_epoch_j2000=1000.0)  # type: ignore[arg-type]

    assert occ.radius_km == R_EARTH
    assert np.array_equal(occ.position_fn(50.0), EARTH)
    assert queried == [1050.0]
