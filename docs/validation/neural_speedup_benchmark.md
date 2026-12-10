# Neural Acceleration Benchmark: Measured Speed-ups at Equal Budget

## Question
Do ASTRA's neural acceleration strategies make direct-transfer optimization faster or better than plain Bayesian search?

Two claims were being made:
- **Neural feasibility pre-filter** (`optimize_mission_neural_accelerated`): the README said it "saves 40-70% of evaluation time".
- **PINN warm start** (`optimize_mission_pinn_accelerated`): [pinn-warmstart.md](../audits/pinn-warmstart.md) reported a 1.8-1.9x speed-up.

## Method
Reproduce with:

```powershell
uv run python scripts/benchmark_neural.py --budgets 500 1000 2000 --seeds 5 --out docs/validation/neural_speedup_benchmark.json
```

- **Missions**: Earth-Mars 2031, Mars Odyssey 2001, MRO 2005 (all direct transfers from `data/benchmarks/`).
- **Budgets**: 500, 1000 and 2000 Optuna trials, **identical for every strategy**.
- **Seeds**: 0-4 for each configuration (135 runs in total).
- **Cost counted honestly**:
  - Physics evaluations: every call to `evaluate_transfer` (one Lambert solve plus patched-conic Δv), including the 500 calls each neural strategy spends generating its training data.
  - Wall time: end to end, including network training.
- **Quality**: the gap between each run's best Δv and the best Δv any run found for that mission.
- **Raw data**: every run is in [neural_speedup_benchmark.json](neural_speedup_benchmark.json), together with machine and version details.

## Results (medians over 5 seeds)

| Mission | Trials | Bayesian time | Pre-filter time | PINN time | Bayesian calls | Pre-filter calls | PINN calls | Median gap to best Δv (B / NN / PINN) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Earth-Mars 2031 | 500 | 2.10 s | 2.90 s | 3.89 s | 538 | 1022 | 1033 | 0.26% / 0.21% / 0.26% |
| Earth-Mars 2031 | 1000 | 3.09 s | 3.27 s | 3.46 s | 1123 | 1532 | 1621 | 0.26% / 0.11% / 0.26% |
| Earth-Mars 2031 | 2000 | 5.79 s | 6.74 s | 6.77 s | 2285 | 2469 | 2777 | 0.13% / 0.11% / 0.13% |
| Mars Odyssey 2001 | 500 | 1.27 s | 1.74 s | 1.95 s | 594 | 1094 | 1096 | 0.00% / 0.00% / 0.00% |
| Mars Odyssey 2001 | 1000 | 2.35 s | 3.01 s | 2.86 s | 1172 | 1672 | 1669 | 0.00% / 0.00% / 0.00% |
| Mars Odyssey 2001 | 2000 | 5.04 s | 6.14 s | 6.15 s | 2315 | 2815 | 2807 | 0.00% / 0.00% / 0.00% |
| MRO 2005 | 500 | 0.99 s | 1.32 s | 1.55 s | 579 | 1079 | 1086 | 0.01% / 0.01% / 0.01% |
| MRO 2005 | 1000 | 2.17 s | 2.63 s | 2.57 s | 1196 | 1696 | 1679 | 0.01% / 0.01% / 0.01% |
| MRO 2005 | 2000 | 4.84 s | 5.67 s | 5.78 s | 2420 | 2920 | 2911 | 0.00% / 0.00% / 0.00% |

**Pruning.** The pre-filter skipped this share of the optimizer's own physics calls (training data excluded):
- Earth-Mars 2031: about 1% (500 trials), 9% (1000) and 14% (2000).
- Mars Odyssey and MRO: 0% at every budget.

## Findings
1. **Neither neural strategy is faster.** At equal budgets, the pre-filter was 1.02-1.50x slower (median) than plain Bayesian search, and the PINN warm start 1.18-1.77x slower. Training cost is never recovered on these problems.
2. **Neither strategy uses fewer physics evaluations.** Both spend 500 evaluations on training data. The pre-filter's pruning saves at most about 280 evaluations, which is less than that.
3. **No measurable quality gain.** Median and worst-case gaps to the best known Δv are effectively identical across strategies. Direct-transfer search spaces are two-dimensional and smooth, so Bayesian search already converges to within 0.3% of the best known optimum by 500-1000 trials.
4. **The earlier PINN speed-up was a budget artefact.** [pinn-warmstart.md](../audits/pinn-warmstart.md) compared PINN with 1000 trials against Bayesian with 2000 trials. The speed-up came from running half as many trials, not from the PINN. At equal budgets, plain Bayesian is faster.

## Implications
- Plain Bayesian search stays the default for direct transfers.
- The neural strategies remain available as research code. They must not be described as accelerations unless a future benchmark (for example, higher-dimensional multi-leg problems where physics evaluations are expensive) shows a measured gain at equal budget.
- The README claims have been corrected to match this report.

## Limitations
- Only direct transfers were measured. Neural pre-filtering could plausibly help where a single evaluation is far more expensive than a Lambert solve (high-fidelity propagation, multi-leg chains). That remains untested.
- Timings come from one Windows workstation (details in the JSON). Ratios between strategies matter more than absolute times.
- The runs used ASTRA's ephemeris cache as it then was, which rounded epochs to a 60-second grid (since fixed to exact epochs). That shifts absolute Δv values by a few m/s at most. It applies identically to every strategy, so it does not affect the comparison.
