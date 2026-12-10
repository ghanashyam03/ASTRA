"""Unit tests for the learned model corrections and the multi-fidelity trust region."""

import numpy as np
import pytest

from astra.neural.correction import LinearCorrection, NeuralCorrection
from astra.optimization.multifidelity import multifidelity_trust_region


def test_linear_correction_recovers_affine_function() -> None:
    rng = np.random.default_rng(0)
    z = rng.random((30, 5))
    coef = np.array([0.3, -1.2, 0.0, 2.5, 0.7])
    y = 0.4 + z @ coef
    model = LinearCorrection()
    model.fit(z, y)
    z_test = rng.random((10, 5))
    mean, std = model.predict(z_test)
    np.testing.assert_allclose(mean, 0.4 + z_test @ coef, atol=1e-6)
    assert np.all(std == 0.0)


def test_neural_correction_learns_smooth_nonlinear_function() -> None:
    rng = np.random.default_rng(1)
    z = rng.random((80, 3))

    def target(zz: np.ndarray) -> np.ndarray:
        return np.sin(3.0 * zz[:, 0]) + zz[:, 1] ** 2 - 0.5 * zz[:, 2]

    model = NeuralCorrection(n_members=3, seed=0, epochs=400)
    model.fit(z, target(z))
    z_test = rng.random((40, 3))
    mean, std = model.predict(z_test)
    rmse = float(np.sqrt(np.mean((mean - target(z_test)) ** 2)))
    assert rmse < 0.05 * float(np.std(target(z_test)) + 1.0)
    assert np.all(std >= 0.0)
    # A single point gives the same answer as the batched prediction.
    m0, s0 = model.predict(z_test[0])
    assert m0[0] == pytest.approx(mean[0], rel=1e-12)
    assert s0[0] == pytest.approx(std[0], rel=1e-12, abs=1e-15)


def test_neural_correction_is_reproducible_for_a_seed() -> None:
    rng = np.random.default_rng(2)
    z, y = rng.random((20, 4)), rng.random(20)
    a, b = NeuralCorrection(seed=7, epochs=50), NeuralCorrection(seed=7, epochs=50)
    a.fit(z, y)
    b.fit(z, y)
    np.testing.assert_array_equal(a.predict(z)[0], b.predict(z)[0])


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        NeuralCorrection().predict(np.zeros(3))
    with pytest.raises(RuntimeError):
        LinearCorrection().predict(np.zeros(3))


def _biased_pair(d: int) -> tuple:
    """A quadratic 'expensive' model and a cheap model whose optimum is shifted by a
    linear discrepancy (as patched conics are, relative to three-body costs)."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(d, d))
    h = a @ a.T / d + 0.5 * np.eye(d)
    z_star = np.full(d, 0.5)
    g = rng.normal(size=d)

    def f_high(z: np.ndarray) -> float:
        e = np.asarray(z) - z_star
        return float(10.0 * e @ h @ e)

    def f_low(z: np.ndarray) -> float:
        return f_high(z) - float(g @ (np.asarray(z) - z_star))

    return f_low, f_high, z_star


def test_trust_region_respects_budget_and_improves() -> None:
    d = 6
    f_low, f_high, z_star = _biased_pair(d)
    calls = [0]

    def counted(z: np.ndarray) -> float:
        calls[0] += 1
        return f_high(z)

    z0 = z_star + 0.04
    res = multifidelity_trust_region(
        f_low, counted, z0, LinearCorrection(), budget=40, seed=0, radius=0.05
    )
    assert calls[0] == res.n_high <= 40
    best = [f for _, f in res.history]
    assert best == sorted(best, reverse=True)  # best-so-far never increases
    assert res.f_best == pytest.approx(f_high(res.z_best))
    assert res.f_best < 0.01 * f_high(z0)
    assert np.all((res.z_best >= 0.0) & (res.z_best <= 1.0))


def test_trust_region_skips_infeasible_points_in_training() -> None:
    d = 4
    f_low, f_high, z_star = _biased_pair(d)

    def f_high_holey(z: np.ndarray) -> float:  # fails on part of the domain
        return 1.0e3 if z[0] > z_star[0] + 0.03 else f_high(z)

    res = multifidelity_trust_region(
        f_low, f_high_holey, z_star + 0.02, LinearCorrection(), budget=30, seed=1, radius=0.05
    )
    assert res.f_best < 1.0e3
    assert res.z_best[0] <= z_star[0] + 0.03
