"""Multi-fidelity trust-region optimization with a learned model correction.

Minimizes an expensive objective ``f_high`` on the unit cube, starting from a good
point ``z0``, using a cheap approximation ``f_low`` of the same quantity and a
:class:`~astra.neural.correction.CorrectionModel` of their difference. Each
iteration:

1. fits the correction model to ``f_high - f_low`` at every expensive point so far;
2. minimizes the surrogate ``f_low + mean - kappa * std`` inside a box (the trust
   region) around the incumbent, from several starts (cheap: no ``f_high`` calls);
3. evaluates ``f_high`` at the few best distinct candidates;
4. moves to the best point found and grows the box after an improvement, or
   shrinks it after repeated failures.

The budget is a count of ``f_high`` evaluations, the quantity that matters when
each one is expensive. Points where either model fails (cost >= ``infeasible``)
are counted against the budget but excluded from training.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from astra.neural.correction import CorrectionModel


@dataclass
class MultiFidelityResult:
    z_best: np.ndarray
    f_best: float
    n_high: int
    n_low: int
    wall_time_s: float
    history: list[tuple[int, float]] = field(default_factory=list)
    """(expensive evaluations so far, best expensive cost so far) after each evaluation."""


def multifidelity_trust_region(
    f_low: Callable[[np.ndarray], float],
    f_high: Callable[[np.ndarray], float],
    z0: np.ndarray,
    model: CorrectionModel,
    budget: int,
    seed: int = 0,
    radius: float = 0.01,
    min_radius: float = 1.0e-5,
    max_radius: float = 0.2,
    n_initial: int | None = None,
    batch: int = 4,
    kappa: float = 1.0,
    n_starts: int = 4,
    infeasible: float = 1.0e3,
) -> MultiFidelityResult:
    """Minimize ``f_high`` over [0, 1]^d with at most ``budget`` calls to it.

    ``radius`` is the initial half-width of the trust region (unit-cube units).
    ``n_initial`` expensive points (default d + 1, Latin hypercube in the initial
    box) are evaluated before the first model fit, in addition to ``z0``.
    """
    rng = np.random.default_rng(seed)
    z0 = np.clip(np.asarray(z0, dtype=np.float64), 0.0, 1.0)
    d = len(z0)
    start = time.perf_counter()
    n_low = 0
    zs: list[np.ndarray] = []
    lows: list[float] = []
    highs: list[float] = []
    history: list[tuple[int, float]] = []
    best_z, best_f = z0, np.inf

    def low(z: np.ndarray) -> float:
        nonlocal n_low
        n_low += 1
        return float(f_low(z))

    def observe(z: np.ndarray) -> float:
        nonlocal best_z, best_f
        fh = float(f_high(z))
        zs.append(z)
        highs.append(fh)
        lows.append(low(z))
        if fh < best_f:
            best_z, best_f = z, fh
        history.append((len(highs), best_f))
        return fh

    def box(center: np.ndarray, r: float) -> list[tuple[float, float]]:
        return [(max(0.0, c - r), min(1.0, c + r)) for c in center]

    observe(z0)
    n_init = d + 1 if n_initial is None else n_initial
    bounds = np.array(box(z0, radius))
    sample = qmc.LatinHypercube(d=d, seed=rng).random(n_init)
    for u in sample:
        if len(highs) >= budget:
            break
        observe(bounds[:, 0] + u * (bounds[:, 1] - bounds[:, 0]))

    failures = 0
    while len(highs) < budget and radius >= min_radius:
        ok = [i for i in range(len(highs)) if highs[i] < infeasible and lows[i] < infeasible]
        if len(ok) < 2:
            break
        model.fit(np.array([zs[i] for i in ok]), np.array([highs[i] - lows[i] for i in ok]))

        def surrogate(z: np.ndarray, k: float) -> float:
            fl = low(z)
            if fl >= infeasible:
                return fl
            mean, std = model.predict(z)
            return fl + float(mean[0]) - k * float(std[0])

        bnds = box(best_z, radius)
        lo = np.array([b[0] for b in bnds])
        hi = np.array([b[1] for b in bnds])
        starts = [best_z] + [lo + rng.random(d) * (hi - lo) for _ in range(n_starts - 1)]
        candidates: list[tuple[float, np.ndarray]] = []
        for i, s in enumerate(starts):
            k = 0.0 if i == 0 else kappa
            res = minimize(
                surrogate,
                s,
                args=(k,),
                method="L-BFGS-B",
                bounds=bnds,
                options={"maxiter": 30, "eps": 1.0e-3 * radius},
            )
            candidates.append((float(res.fun), np.clip(np.asarray(res.x), lo, hi)))
        candidates.sort(key=lambda c: c[0])

        chosen: list[np.ndarray] = []
        for _, z in candidates:
            near = [np.max(np.abs(z - c)) < 1.0e-3 * radius for c in chosen + zs]
            if not any(near):
                chosen.append(z)
            if len(chosen) == batch:
                break
        if not chosen:  # every candidate already evaluated: refine more locally
            radius *= 0.5
            continue

        previous = best_f
        for z in chosen:
            if len(highs) >= budget:
                break
            observe(z)
        if best_f < previous - 1.0e-6 * abs(previous):
            failures = 0
            radius = min(max_radius, radius * 1.5)
        else:
            failures += 1
            if failures >= 2:
                radius *= 0.5
                failures = 0

    return MultiFidelityResult(
        z_best=best_z,
        f_best=best_f,
        n_high=len(highs),
        n_low=n_low,
        wall_time_s=time.perf_counter() - start,
        history=history,
    )
