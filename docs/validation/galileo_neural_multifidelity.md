# Neural Multi-Fidelity Refinement on Galileo VEEGA: Equal-Budget Benchmark

**Question.** The earlier benchmark ([neural_speedup_benchmark.md](neural_speedup_benchmark.md))
found that neural surrogates do not pay off on two-body transfers. There a physics
evaluation is a single Lambert solve, which is too cheap for any learned model to
save time. Does a neural model help when evaluations are expensive?

**Task.** Re-optimize the patched-conic Galileo VEEGA optimum (18 variables) under
the Sun + planet three-body model, where one evaluation costs about 1.6 s. The
cheap patched-conic model of the same trajectory costs about 1 ms.

**Answer.**
* **Small budgets (about 30–95 three-body evaluations): yes.** The neural method finds
  clearly better trajectories than the gradient baseline, which spends its first
  ~95 evaluations on finite-difference gradients and a line search.
* **Larger budgets: no.** From about 96 evaluations on, finite-difference L-BFGS-B is
  better, and it reaches a lower final cost.
* **The neural network itself matters.** The same method with a linear correction is
  worse at every budget, so the gain comes from the network, not just from using
  the cheap model.
* **Wall time is higher.** Training the networks and searching the cheap model take
  about 4× longer per three-body evaluation than the baseline's bookkeeping.

The neural method is therefore available as `refine_three_body(method="neural")`
for budgets of under ~100 expensive evaluations. It is not the default.

## Methods

All runs start from the same point: the patched optimum in
[galileo_veega_mga1dsm.json](galileo_veega_mga1dsm.json), whose three-body cost is
1.3443 km/s. Each run is limited to 600 three-body evaluations. Every call counts,
failed ones included.

| Method | What it does |
|---|---|
| `lbfgs-fd1e-5`, `lbfgs-fd1e-4` | L-BFGS-B on the three-body cost; finite-difference gradients with step 1e-5 / 1e-4 (unit-cube units). Deterministic. |
| `neural` | Multi-fidelity trust region (`astra.optimization.multifidelity`). An ensemble of 5 two-layer tanh networks learns *three-body cost − patched cost* from the expensive points so far. Each iteration minimizes *patched cost + predicted difference − 1σ* inside a box around the incumbent, evaluates the 4 best candidates with the three-body model, then grows or shrinks the box. 3 seeds. |
| `linear` | The same trust region, with ridge-regression (linear) correction. Ablation. 3 seeds. |

The network only learns the difference between two physical models. The
resonance, launch geometry and flyby turns all come from the patched-conic physics.

## Results

Best three-body total Δv (km/s) after *n* three-body evaluations (mean over seeds;
range in brackets):

| n | L-BFGS-B fd 1e-5 | L-BFGS-B fd 1e-4 | Neural | Linear |
|---|---|---|---|---|
| 25 | 1.3427 | 1.3283 | **1.2533** [1.231–1.275] | 1.3335 [1.312–1.344] |
| 50 | 1.3427 | 1.3283 | **1.2104** [1.179–1.245] | 1.2362 [1.226–1.251] |
| 75 | 1.3427 | 1.3283 | **1.1642** | 1.2244 |
| 100 | **1.0759** | **1.0752** | 1.1345 [1.117–1.153] | 1.2221 [1.194–1.248] |
| 200 | **1.0204** | 1.0214 | 1.0893 [1.068–1.107] | 1.2216 [1.194–1.248] |
| 300 | **1.0027** | 1.0072 | 1.0817 [1.048–1.107] | 1.2216 |
| 600 | **0.9446** | 0.9884 | 1.0816 [1.048–1.107] | 1.2216 |

Three-body evaluations needed to reach a given cost (per seed):

| Target (km/s) | L-BFGS-B fd 1e-5 | Neural | Linear |
|---|---|---|---|
| ≤ 1.20 | 96 | 46, 57, 58 | 51 (other two seeds: never) |
| ≤ 1.15 | 96 | 67, 78, 104 | never |
| ≤ 1.10 | 96 | 135, 145 (third seed: never) | never |
| ≤ 1.05 | 134 | 293 (other two: never) | never |

The validation report's run uses the same L-BFGS-B fd 1e-5 from the same start,
yet it reached 0.9484 km/s in 2,472 evaluations, while this run got to 0.9446 km/s
in 600. The paths diverge because the three-body cost carries numerical noise of
about 1e-6 km/s, and finite-difference gradients are sensitive to it. The baseline's
result therefore varies by a few m/s between runs.

**Early stopping.** The trust-region methods stopped before using the full budget.
Neural used 272, 297 and 370 evaluations; linear used 140, 142 and 159. Their trust
regions shrank below the minimum size: each had converged on its own surrogate,
which is not exact to first order. That, not the budget, limits their final cost.

**Wall time.** Mean time per run, with all 8 runs in parallel on a 16-core machine:

| Method | Wall time | Per three-body evaluation |
|---|---|---|
| L-BFGS-B | 1,365 s | 2.3 s |
| Neural | 5,823 s | 18.6 s |
| Linear | 1,149 s | 7.8 s |

The neural method's extra time goes to training the ensemble and to the inner
searches on the cheap model. It pays off only when a single expensive evaluation
costs far more than here, for example with a full N-body or finite-burn model.

## Interpretation

* Learning the *difference* between a cheap and an expensive physical model is
  effective early on. From the first few dozen expensive points, the cheap model
  plus the learned correction points in good directions, while a finite-difference
  method is still paying d + 1 = 19 evaluations per gradient.
* A nonlinear model is needed. The linear correction stalls at 1.19–1.25 km/s; the
  network gets to 1.05–1.11.
* For a precise final answer, gradient refinement on the expensive model wins. The
  learned correction does not match the expensive model's gradient, so the trust
  region converges to a point that is good but not optimal. A natural next step is
  to hand the neural result to L-BFGS-B, or to enforce first-order consistency of
  the correction (trust-region model management); neither is tested here.

## Reproduce

```bash
python scripts/benchmark_galileo_multifidelity.py \
    --start docs/validation/galileo_veega_mga1dsm.json --budget 600 --seeds 3 \
    --out docs/validation/galileo_neural_multifidelity.json
```

Raw results (complete per-run histories): [galileo_neural_multifidelity.json](galileo_neural_multifidelity.json).
