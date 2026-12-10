"""Equal-budget benchmark: neural multi-fidelity refinement vs finite-difference L-BFGS-B.

Task: re-optimize the patched-conic Galileo VEEGA optimum under the Sun + planet
three-body model (one evaluation ~1-2 s). Every method starts from the same point
and is stopped after the same number of three-body evaluations.

Methods:

* ``lbfgs-fd1e-5`` / ``lbfgs-fd1e-4``: L-BFGS-B on the three-body cost with
  finite-difference gradients (step in unit-cube units); deterministic.
* ``neural``: multi-fidelity trust region with a neural-network ensemble learning
  three-body minus patched cost (``refine_three_body(method="neural")``).
* ``linear``: the same trust region with a linear correction (ablation: is the
  neural network what helps, or the multi-fidelity structure?).

Every three-body call is counted, including failed ones; wall time is end to end
(including network training and the cheap inner searches).

Usage::

    uv run python scripts/benchmark_galileo_multifidelity.py \
        --start docs/validation/galileo_veega_mga1dsm.json --budget 300 --seeds 3 \
        --out docs/validation/galileo_neural_multifidelity.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

MISSION = "data/benchmarks/galileo_veega_1989.yaml"


class _BudgetExhaustedError(Exception):
    pass


def _run(method: str, seed: int, x0: list[float], budget: int) -> dict[str, Any]:
    from scipy.optimize import minimize

    from astra.dsl.compiler import compile_mission
    from astra.dsl.parser import parse_mission_file
    from astra.neural.correction import CorrectionModel, LinearCorrection, NeuralCorrection
    from astra.optimization.mga_dsm import (
        INFEASIBLE_COST,
        MGA1DSMEvaluator,
        _UnitCubeObjective,
        problem_from_mission,
    )
    from astra.optimization.multifidelity import multifidelity_trust_region
    from astra.physics.kernel import PhysicsKernel

    kernel = PhysicsKernel().load()
    problem = problem_from_mission(compile_mission(parse_mission_file(MISSION), kernel.ephemeris))
    f_high = _UnitCubeObjective(MGA1DSMEvaluator(problem, kernel, flyby_model="three_body"))
    f_low = _UnitCubeObjective(MGA1DSMEvaluator(problem, kernel, flyby_model="patched"))
    z0 = f_high.to_z(np.asarray(x0))

    history: list[float] = []  # best three-body cost after each evaluation
    times: list[float] = []
    best = [np.inf]
    start = time.perf_counter()

    def counted(z: np.ndarray) -> float:
        if len(history) >= budget:
            raise _BudgetExhaustedError
        value = f_high(z)
        best[0] = min(best[0], value)
        history.append(best[0])
        times.append(time.perf_counter() - start)
        return value

    if method.startswith("lbfgs"):
        eps = float(method.split("fd")[1])
        try:
            minimize(
                counted,
                z0,
                method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * len(z0),
                options={"maxiter": 10_000, "maxfun": 10**6, "eps": eps},
            )
        except _BudgetExhaustedError:
            pass
    else:
        model: CorrectionModel = (
            NeuralCorrection(seed=seed) if method == "neural" else LinearCorrection()
        )
        multifidelity_trust_region(
            f_low, counted, z0, model, budget=budget, seed=seed, infeasible=INFEASIBLE_COST
        )
    return {
        "method": method,
        "seed": seed,
        "n_three_body": len(history),
        "best_km_s": best[0],
        "wall_time_s": time.perf_counter() - start,
        "history_km_s": history,
        "time_s": times,
    }


def _at(run: dict[str, Any], n: int) -> float:
    h = run["history_km_s"]
    return float(h[min(n, len(h)) - 1])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--start", type=Path, required=True, help="validate_galileo_veega output")
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    x0 = json.loads(args.start.read_text(encoding="utf-8"))["patched"]["best_x"]
    jobs = [("lbfgs-fd1e-5", 0), ("lbfgs-fd1e-4", 0)]
    jobs += [(m, s) for m in ("neural", "linear") for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run, m, s, x0, args.budget) for m, s in jobs]
        runs = [f.result() for f in futures]

    checkpoints = [n for n in (25, 50, 100, 150, 200, 300, 400, 500, 600) if n <= args.budget]
    summary: dict[str, Any] = {}
    for method in dict.fromkeys(m for m, _ in jobs):
        rs = [r for r in runs if r["method"] == method]
        summary[method] = {
            "seeds": len(rs),
            "best_km_s_at": {
                str(n): {
                    "mean": statistics.fmean(_at(r, n) for r in rs),
                    "min": min(_at(r, n) for r in rs),
                    "max": max(_at(r, n) for r in rs),
                }
                for n in checkpoints
            },
            "mean_wall_time_s": statistics.fmean(r["wall_time_s"] for r in rs),
        }
        print(
            f"{method:14s} "
            + "  ".join(
                f"{n}:{summary[method]['best_km_s_at'][str(n)]['mean']:.4f}" for n in checkpoints
            )
            + f"  wall {summary[method]['mean_wall_time_s']:.0f} s"
        )

    import astra

    out = {
        "astra_version": astra.__version__,
        "python": platform.python_version(),
        "mission_file": MISSION,
        "start_file": str(args.start),
        "start_x": x0,
        "budget_three_body_evaluations": args.budget,
        "summary": summary,
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
