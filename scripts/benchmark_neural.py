"""Fair benchmark of the neural acceleration strategies against plain Bayesian search.

Every strategy gets the same Optuna trial budget, and costs are counted honestly:

* ``physics_calls`` counts every call to ``evaluate_transfer`` (one Lambert solve
  plus patched-conic Δv), including the calls spent generating neural training data.
* ``wall_time_s`` is end-to-end, including dataset generation and network training.
* ``gap_pct`` is the best feasible Δv found, relative to the best Δv any run found
  for that mission (the reference optimum).

Usage::

    uv run python scripts/benchmark_neural.py --seeds 5 --budgets 1000 2000 \
        --out docs/validation/neural_speedup_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import astra
from astra.dsl.compiler import CompiledMission, compile_mission
from astra.dsl.parser import parse_mission_file
from astra.neural.training import pipeline
from astra.optimization import engine
from astra.optimization.engine import OptimizationResult
from astra.physics.kernel import PhysicsKernel

DEFAULT_MISSIONS = [
    "data/benchmarks/earth_mars_2031.yaml",
    "data/benchmarks/mars_odyssey_2001.yaml",
    "data/benchmarks/mro_2005.yaml",
]
TRAINING_SAMPLES = 500  # dataset size for both neural strategies (their defaults)


class PhysicsCallCounter:
    """Counts calls to evaluate_transfer from the optimizers and the training pipeline."""

    def __init__(self) -> None:
        self.count = 0
        self._original = engine.evaluate_transfer

    def __enter__(self) -> PhysicsCallCounter:
        original = self._original

        def counted(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            self.count += 1
            return original(*args, **kwargs)

        engine.evaluate_transfer = counted  # type: ignore[assignment]
        pipeline.evaluate_transfer = counted  # type: ignore[assignment]
        return self

    def __exit__(self, *_exc: object) -> None:
        engine.evaluate_transfer = self._original  # type: ignore[assignment]
        pipeline.evaluate_transfer = self._original  # type: ignore[assignment]


Strategy = Callable[[CompiledMission, PhysicsKernel, int, int], OptimizationResult]

STRATEGIES: dict[str, Strategy] = {
    "bayesian": lambda m, k, n, s: engine.optimize_mission_bayesian(
        m, k, n_trials=n, time_limit=1e9, seed=s
    ),
    "neural_prefilter": lambda m, k, n, s: engine.optimize_mission_neural_accelerated(
        m, k, n_trials=n, time_limit=1e9, seed=s, pretrain_samples=TRAINING_SAMPLES
    ),
    "pinn_warm_start": lambda m, k, n, s: engine.optimize_mission_pinn_accelerated(
        m, k, n_trials=n, time_limit=1e9, seed=s, pinn_train_samples=TRAINING_SAMPLES
    ),
}


def run_once(
    strategy: str, mission: CompiledMission, kernel: PhysicsKernel, budget: int, seed: int
) -> dict[str, Any]:
    with PhysicsCallCounter() as counter:
        t0 = time.perf_counter()
        result = STRATEGIES[strategy](mission, kernel, budget, seed)
        wall = time.perf_counter() - t0
    best = result.best_trajectory
    return {
        "strategy": strategy,
        "budget": budget,
        "seed": seed,
        "wall_time_s": wall,
        "physics_calls": counter.count,
        "best_dv_km_s": best.delta_v_total if best is not None else None,
        "converged": result.converged,
    }


def summarise(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median statistics per (mission, strategy, budget), with gaps to the reference optimum."""
    reference: dict[str, float] = {}
    for r in runs:
        if r["best_dv_km_s"] is not None:
            reference[r["mission"]] = min(
                reference.get(r["mission"], float("inf")), r["best_dv_km_s"]
            )
    for r in runs:
        ref = reference.get(r["mission"])
        r["gap_pct"] = (
            100.0 * (r["best_dv_km_s"] - ref) / ref
            if r["best_dv_km_s"] is not None and ref
            else None
        )

    keys = sorted({(r["mission"], r["strategy"], r["budget"]) for r in runs})
    rows = []
    for mission, strategy, budget in keys:
        group = [
            r
            for r in runs
            if (r["mission"], r["strategy"], r["budget"]) == (mission, strategy, budget)
        ]
        gaps = [r["gap_pct"] for r in group if r["gap_pct"] is not None]
        rows.append(
            {
                "mission": mission,
                "strategy": strategy,
                "budget": budget,
                "n_runs": len(group),
                "reference_dv_km_s": reference.get(mission),
                "median_wall_time_s": statistics.median(r["wall_time_s"] for r in group),
                "median_physics_calls": statistics.median(r["physics_calls"] for r in group),
                "median_gap_pct": statistics.median(gaps) if gaps else None,
                "worst_gap_pct": max(gaps) if gaps else None,
                "within_1pct": sum(g <= 1.0 for g in gaps),
                "converged": sum(bool(r["converged"]) for r in group),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--missions", nargs="+", default=DEFAULT_MISSIONS)
    parser.add_argument("--budgets", nargs="+", type=int, default=[1000, 2000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES)
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("optuna").setLevel(logging.WARNING)
    kernel = PhysicsKernel().load()

    runs: list[dict[str, Any]] = []
    for path in args.missions:
        mission = compile_mission(parse_mission_file(path), kernel.ephemeris)
        for budget in args.budgets:
            for seed in range(args.seeds):
                for strategy in args.strategies:
                    r = run_once(strategy, mission, kernel, budget, seed)
                    r["mission"] = mission.mission_id
                    runs.append(r)
                    print(
                        f"{mission.mission_id:32s} {strategy:17s} n={budget:5d} seed={seed} "
                        f"t={r['wall_time_s']:7.2f}s calls={r['physics_calls']:5d} "
                        f"dv={r['best_dv_km_s']}",
                        flush=True,
                    )

    report = {
        "astra_version": astra.__version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "training_samples": TRAINING_SAMPLES,
        "seeds": args.seeds,
        "budgets": args.budgets,
        "summary": summarise(runs),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
