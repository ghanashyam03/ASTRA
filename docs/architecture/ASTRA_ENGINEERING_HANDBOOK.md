# ASTRA: Autonomous Space Trajectory Reasoning Architecture
## Engineering Handbook

This document serves as the canonical onboarding and technical reference handbook for the Autonomous Space Trajectory Reasoning Architecture (ASTRA). It is intended to onboard new principal engineers (human or AI) with no prior knowledge of the repository, enabling high-fidelity astrodynamics research, optimization model development, and architectural design decisions without needing to constantly inspect the source code.

---

## 1. Project Vision

### Overall Purpose
ASTRA is a physics-constrained orbital trajectory optimization and mission analysis platform designed for advanced astrodynamics research. It bridges high-level mission specifications (expressed via a domain-specific language) with a double-precision physics engine and multi-objective global-local optimization solvers. The goal is to rapidly find, analyze, and explain complex interplanetary transfer paths (direct, resonant, and gravity-assist chains) while enforcing physical feasibility bounds.

### Long-Term Research Goals
1. **Unified Multi-Fidelity Models**: Seamlessly transition from analytical patched-conics approximations to high-fidelity Circular Restricted Three-Body Problem (CR3BP) and $N$-body numerical propagations.
2. **Explainable AI in Astrodynamics**: Develop post-hoc explainability layers that convert raw numerical state vectors into human-understandable physical rationales (e.g., synodic window alignment, Oberth energy boosts).
3. **Surrogate-Accelerated Search Spaces**: Create physics-informed neural network (PINN) surrogates and neural pre-filters that speed up global trajectory search (MCTS, Bayesian optimization) by pruning mathematically infeasible orbital regions.

### Scope and Non-Goals
*   **In Scope**: Patched-conics interplanetary gravity assist planning; Deep Space Maneuver (DSM) planning; multi-revolution Lambert boundary value problems; circular restricted three-body numerical propagation; multi-objective optimization (Pareto-front extraction, hypervolume metrics); explanation generation; FastAPI web routing; and in-memory DuckDB caching.
*   **Out of Scope**: Full $N$-body numerical integration during early optimization phases; real-time guidance, navigation, and control (GNC) loops; closed-loop continuous low-thrust propulsion steering; aerodynamic surface heating and lifting reentry guidance; and real-world spacecraft hardware command compilation.

---

## 2. Repository Structure

### Directory Layout
The repository is organized as follows:
```text
astra/
├── config/
│   ├── logging.yaml                # Standard logging config settings
│   └── settings.yaml               # Global application settings (physics tolerances, default seeds)
├── data/
│   ├── benchmarks/                 # Labeled reference mission DSL files (.yaml)
│   ├── spice_kernels/              # SPICE kernels (fetch with scripts/download_kernels.py)
│   └── astra.duckdb                # Trajectory database (created at runtime, not versioned)
├── docs/
│   ├── architecture/
│   │   └── ASTRA_ENGINEERING_HANDBOOK.md # [This Document] Canonical repository documentation
│   ├── design/
│   │   └── cr3bp_design.md         # Circular Restricted Three-Body Problem design specs
│   └── validation/                 # Validation reports, SOI audits, and divergence studies
├── src/
│   └── astra/
│       ├── api/                    # FastAPI routers, middlewares, and response schemas
│       ├── constraints/            # Hard and soft physical constraint engines
│       ├── dsl/                    # Mission DSL parsers, compilers, and schemas (Pydantic v2)
│       ├── explainability/         # Delta-v decomposition and launch window rationale analyzers
│       ├── neural/                 # PINN models, feature extractors, and surrogate validation audits
│       ├── optimization/           # MCTS planners, Bayesian/hybrid solvers, and chain solvers
│       ├── physics/                # Lambert solvers, ephemerides, propagators, flybys, and forces
│       ├── state/                  # State models for orbital states, maneuvers, and trajectories
│       └── visualization/          # Trajectory renderer formatting and Plotly porkchop builders
└── tests/                          # Automated unit, integration, and regression test suites
```

### Major Packages & Modules
*   [`src/astra/physics/`](../../src/astra/physics): The mathematical foundation of ASTRA. Houses ephemeris queries, the universal variables Lambert solver, numerical propagation ODEs, SOI boundaries, and the CR3BP model.
*   [`src/astra/physics/forces/`](../../src/astra/physics/forces): Extensible orbital perturbation components (gravity, J2 oblateness, atmospheric drag, solar radiation pressure).
*   [`src/astra/optimization/`](../../src/astra/optimization): Core search algorithms. Resolves departure windows, performs MCTS tree searches for flyby chains, manages Optuna Bayesian runs, and conducts gradient-based local refinements.
*   [`src/astra/dsl/`](../../src/astra/dsl): Mission definition translation layer. Converts YAML configuration files into structured, typed schema compilers.
*   [`src/astra/explainability/`](../../src/astra/explainability): Interpretation module. Translates trajectories into quantitative phase angle explanations, hypervolume spreads, and margin reports.

### Execution Entry Points & CLI
The primary interface to run tasks is the ASTRA command-line interface implemented in [`src/astra/cli.py`](../../src/astra/cli.py).
*   **Run Mission Optimization**:
    ```powershell
    uv run astra optimize data/benchmarks/earth_mars_2031.yaml --trials 500 --time-limit 60
    ```
*   **Replay Trajectory Manifest**:
    ```powershell
    uv run astra optimize --replay data/benchmarks/test_manifest.json
    ```

---

## 3. Complete Execution Pipeline

ASTRA processes mission specifications through a multi-stage compilation, optimization, and explainability pipeline. The following flow diagram illustrates the lifecycle of a mission run, from YAML configuration to finalized 3D visualizations:

```mermaid
graph TD
    A[Mission Spec YAML] -->|DSL Parser| B[DSL Schema Pydantic]
    B -->|Compiler| C[CompiledMission]
    C -->|Search Space Setup| D[Optimization Engine]
    D -->|Discrete Search| E[MCTS Flyby Planner]
    D -->|Continuous Global Search| F[Bayesian TPE / NSGA-II]
    F -->|Feasibility Lookup| G{Neural Pre-filter}
    G -->|Probability < 0.3| H[Pruned with Penalty]
    G -->|Probability >= 0.3| I[Physics Core Evaluator]
    I -->|Planet Ephemeris| J[Izzo Lambert Solver]
    J -->|Multi-Revolution & Branches| K[Chain Solver]
    K -->|Deflection Geometry Check| L{Flyby Feasibility Gate}
    L -->|Infeasible| M[Impossible Geometry Rejection]
    L -->|Feasible / Powered Assist| N[Assemble Trajectory]
    N -->|Local Refinement| O[L-BFGS-B Gradient Refiner]
    O -->|Pareto Front Selection| P[Constraint / Penalty Engine]
    P -->|Pass| Q[Trajectory Save to DuckDB]
    Q -->|Post-hoc Analysis| R[Explainability Trace Engine]
    R -->|Build Plotly contours / JSON| S[API / Visualization Interface]
```

### Detailed Pipeline Breakdown
1.  **Mission DSL Parsing**: The YAML file is parsed by Pydantic schemas in [`src/astra/dsl/schema.py`](../../src/astra/dsl/schema.py).
2.  **Compilation**: Validated DSL models are compiled into a strongly-typed `CompiledMission` in [`src/astra/dsl/compiler.py`](../../src/astra/dsl/compiler.py). UTC dates are converted into J2000 epoch seconds via the SPICE engine.
3.  **MCTS Planning (Optional)**: If the mission specifies multiple candidate flyby sequences, Monte Carlo Tree Search finds the most promising paths and discrete timing.
4.  **Bayesian Optimization**: The global optimizer (Optuna) generates trials within bounds.
5.  **Neural Surrogate Filtering (Optional)**: If neural acceleration is enabled, the 8 physics-grounded geometric features are extracted. If the classifier predicts low feasibility, the solver immediately rejects the trial, saving Lambert solve computational time.
6.  **Lambert Target Solving**: The Izzo solver computes transfer velocity vectors.
7.  **Flyby & DSM Resolution**: The chain solver resolves all legs. If the required turn angle exceeds the unpowered deflection limit, a bisection solver finds the unique periapsis altitude that achieves the deflection. If still insufficient, a powered gravity assist is calculated. If the budget is exceeded, the trial is rejected.
8.  **Local Refinement**: The best candidate solutions are refined using the local L-BFGS-B gradient-based optimizer on the continuous $\Delta v$ surface.
9.  **Verification and Database Logging**: The trajectory is audited, verified, and persisted in DuckDB (`data/astra.duckdb`).
10. **Explainability**: Sensitivities and phase-angle rationales are calculated.
11. **Visualization**: Serializes the data for contour porkchop plots and 3D renderings.

---

## 4. Major Modules

| Module | Core Responsibility | Public Interface & Key Classes | Key Assumptions |
| :--- | :--- | :--- | :--- |
| **Physics** | Planetary positions, Lambert BVPs, numerical propagation, and force composability. | `PhysicsKernel`<br>`EphemerisEngine`<br>`RK45Integrator` | Point-mass central body (two-body) or J2/SRP/drag perturbations. |
| **Optimization** | Trajectory search, parameter tracking, and Pareto front computation. | `optimize_mission_bayesian`<br>`optimize_mission_hybrid`<br>`SearchSpace` | The optimization landscape is locally smooth but globally multi-modal. |
| **DSL** | YAML schema parsing and barycentric time alignment. | `parse_mission_file`<br>`compile_mission`<br>`CompiledMission` | Input files strictly follow the Pydantic JSON/YAML schema structure. |
| **Flyby Engine** | Patch-conics gravity assist, turn geometry, and powered periapsis burns. | `compute_flyby`<br>`check_flyby_feasibility`<br>`FlybyResult` | Flybys occur instantaneously at the planet's heliocentric position. |
| **Lambert Solver** | Solving two-point boundary value conics. | `lambert_izzo`<br>`lambert_izzo_multirev`<br>`LambertSolution` | Universal variables converge robustly using Householder/Halley root-finding. |
| **DSM** | Positioning mid-course maneuvers. | `resolve_leg_with_dsm`<br>`DSMResolution` | Deep space maneuvers occur impulsively at a fixed leg fraction ($t_\text{dsm}$). |
| **CR3BP** | High-fidelity three-body integration. | `propagate_cr3bp`<br>`nondimensionalize_state`<br>`CR3BPSystem` | Primary and secondary bodies move in circular orbits around their barycenter. |
| **Explainability**| Trajectory sensitivity and physical rationales. | `explain`<br>`decompose_delta_v`<br>`build_window_rationale` | Approximates sensitivities using central finite differences. |
| **Visualization** | Plotly charts and 3D spacecraft coordinates. | `build_render_data`<br>`build_porkchop_plot` | Web browser rendering structures scaled to Astronomical Units (AU). |
| **API** | FastAPI routing and async job management. | `app`<br>`RequestLoggingMiddleware` | The SPICE kernel behaves as a single-threaded singleton resource. |
| **Benchmarking** | Regressions and validation verification. | `soi_crossing_displacement_ratio`<br>`TrajectoryPhysicsAuditor` | Validates against textbook reference problems and historical parameters. |

---

## 5. Core Data Models

The principal domain data models reside in [`src/astra/state/`](../../src/astra/state) and solver returns:

### `OrbitalState`
*   `epoch` (`float`): Time in J2000 barycentric seconds.
*   `position` (`np.ndarray`): Cartesian coordinates $[x, y, z]$ in kilometers.
*   `velocity` (`np.ndarray`): Cartesian velocity vector $[v_x, v_y, v_z]$ in km/s.
*   `frame` (`ReferenceFrame`): ICRF, J2000, or ECLIPJ2000 coordinates.
*   `central_body` (`CelestialBody`): Planet or Sun acting as the central mass.
*   *Computed Properties*: `mu`, `r`, `v`, `specific_energy`, `semi_major_axis`, `eccentricity_vector`, `eccentricity`.

### `Maneuver`
*   `epoch` (`float`): Maneuver execution time (J2000 seconds).
*   `delta_v` (`np.ndarray`): Velocity increment vector $[dv_x, dv_y, dv_z]$ in km/s.
*   `label` (`str`): Identifier (e.g., `"TMI"`, `"MOI"`, `"DSM"`, `"FLY_VENUS"`).
*   *Computed Property*: `magnitude` ($\|\Delta \mathbf{v}\|$).

### `Trajectory`
*   `states` (`list[OrbitalState]`): Positions and velocities along the flight path.
*   `maneuvers` (`list[Maneuver]`): Chronological sequence of impulsive burns.
*   `metadata` (`dict[str, Any]`): Solver execution diagnostics (e.g., branch, $C_3$, flight parameters).

### `FlybyResult`
*   `body` (`str`): Celestial flyby target name.
*   `periapsis_km` (`float`): Radius of closest approach from planet center.
*   `turn_angle_deg` (`float`): Angular deflection magnitude.
*   `powered_dv_km_s` (`float`): Magnitude of periapsis burn (0.0 if unpowered).
*   `dv_helio_km_s` (`float`): Heliocentric velocity change vector difference: $\|\mathbf{v}_{\infty,\text{out}} - \mathbf{v}_{\infty,\text{in}}\|$.
*   `is_valid` (`bool`): True if periapsis lies outside the safe atmospheric cutoff.

### `DSMResolution`
*   `dsm_epoch` (`float`): Time of the deep space maneuver.
*   `dsm_position` (`np.ndarray`): Heliocentric position vector where the burn occurs.
*   `dsm_delta_v_km_s` (`float`): Velocity change magnitude.
*   `dsm_delta_v_vector` (`np.ndarray`): Burn direction and magnitude.
*   `effective_arrival_velocity` (`np.ndarray`): Spacecraft velocity vector just prior to encountering the destination body.

### `ChainResult`
*   `feasible` (`bool`): True if the entire trajectory sequence compiles and satisfies all constraints.
*   `trajectory` (`Trajectory`): Composed multi-leg flight paths.
*   `reason_code` (`RejectionReason`): Rejection diagnostic code (e.g., `IMPOSSIBLE_GEOMETRY`, `BUDGET_EXCEEDED`).

### `OptimizationResult`
*   `best_trajectory` (`Trajectory`): Trajectory with the lowest objective value.
*   `pareto_front` (`list[Trajectory]`): Non-dominated multi-objective tradeoffs.
*   `n_evaluations` (`int`): Total trials run.
*   `n_feasible` (`int`): Feasible trajectories discovered.
*   `rejection_reasons` (`dict[str, int]`): Quantitative breakdown of optimizer rejections.

---

## 6. Optimization Architecture

### Optimization Variables
For a multi-leg trajectory with $M$ legs, the continuous decision parameters are:
$$X = [t_{\text{dep}}, \Delta t_1, \Delta t_2, \dots, \Delta t_M, f_{\text{dsm},1}, \dots, f_{\text{dsm},M}]$$
where $t_{\text{dep}}$ is the J2000 launch epoch, $\Delta t_i$ is the time of flight for leg $i$, and $f_{\text{dsm},i} \in (0, 1)$ represents the optional deep-space maneuver timing fraction.

### Objectives and Soft-Penalty Formulation
ASTRA handles multi-objective problems (minimizing $\Delta v_{\text{total}}$ and time of flight $TOF$) using a soft-penalty formulation. If constraints are violated, the objective vector is penalized to guide the optimizer back into the feasible domain.

$$\text{Obj}_1(X) = \Delta v_{\text{total}} + \sum w_j \cdot \max(0, g_j(X))$$
$$\text{Obj}_2(X) = TOF_{\text{total}} + \sum w_j \cdot \max(0, g_j(X))$$

### Constraints
1.  **Temporal Bounds**: $t_{\text{dep}} \in [t_{\text{start}}, t_{\text{end}}]$ and $\Delta t_i \in [TOF_{\text{min}}, TOF_{\text{max}}]$.
2.  **Propellant Limits (Tsiolkovsky)**: The mass ratio must satisfy:
    $$\Delta v_{\text{total}} \le I_{sp} \cdot g_0 \cdot \ln\left(\frac{m_{\text{dry}} + m_{\text{fuel}}}{m_{\text{dry}}}\right)$$
3.  **Physical Altitude Clearance**: Periapsis altitudes must exceed safe atmospheric cutoffs:
    $$r_{p,i} \ge R_{\text{body},i} + h_{\text{safe},i}$$
4.  **Gravity Assist Deflection Geometry**: The required deflection angle $\delta_{\text{req},i}$ must be less than the maximum possible deflection angle at that body:
    $$\delta_{\text{req},i} \le \delta_{\text{max},i}(v_{\infty}, r_{p,\text{min}})$$

### Leg Time-of-Flight Bounds
Leg TOF bounds are configurable in the mission DSL. `launch_window.tof_min_days` / `tof_max_days` (defaults `30` / `400` days) set the global bounds, and each entry of `multi_body_trajectory.flyby_sequence` may override them for the leg arriving at that body with its own `tof_min_days` / `tof_max_days` (and `max_revs`). The final leg into the destination always uses the global bounds.

### Continuity-Aware Branch Selection
Interplanetary transfers solved via multi-revolution Lambert equations have multiple branches (Lowpath vs. Highpath). The optimizer uses **continuity-aware branch selection**, checking all branches ($N=0, 1, 2$) and picking the one that minimizes the unpowered flyby continuity mismatch at intermediate flyby nodes:
$$\Delta v_{\infty,\text{mismatch}} = \|\mathbf{v}_{\infty,\text{out}} - \mathbf{v}_{\infty,\text{in}}\| \to 0$$

---

## 7. Physics Models

### Universal Variables Lambert Solver
The BVP solver implements Dario Izzo's formulation (2015). The non-dimensional variables are defined as:
$$x^2 = 1 - \frac{a}{s}$$
where $a$ is the semi-major axis and $s$ is the semiperimeter. The solver utilizes a third-order Halley root finder to solve:
$$T(x) = T_{\text{target}}$$
If $T_{\text{target}} < T_{\text{min}}$, a `LambertSingularityError` is raised. Householder steps are dampened to prevent crossing the turning point $x_{\text{min}}$ during multi-revolution searches:
$$x_{k+1} = x_k - \alpha \Delta x_k$$

### Flyby Mechanics and Hyperbolic Deflection
A flyby planet acts as a moving gravity well, deflecting the incoming asymptote direction $\hat{\mathbf{s}}_{\text{in}}$ to the outgoing asymptote direction $\hat{\mathbf{s}}_{\text{out}}$ by turn angle $\delta$:

$$\sin(\delta/2) = \frac{1}{e} = \frac{1}{1 + \frac{r_p v_{\infty}^2}{\mu}}$$

For powered flybys, the incoming and outgoing eccentricities ($e_{\text{in}}, e_{\text{out}}$) differ, resulting in:
$$\delta = \arcsin(1/e_{\text{in}}) + \arcsin(1/e_{\text{out}})$$
The vector deflection is computed using a Rodrigues rotation about the orbital plane normal $\hat{\mathbf{h}}$:
$$\hat{\mathbf{s}}_{\text{out}} = \hat{\mathbf{s}}_{\text{in}}\cos\delta + (\hat{\mathbf{h}} \times \hat{\mathbf{s}}_{\text{in}})\sin\delta + \hat{\mathbf{h}}(\hat{\mathbf{h}} \cdot \hat{\mathbf{s}}_{\text{in}})(1 - \cos\delta)$$

### Tisserand Parameter
The Tisserand parameter $T_{\text{body}}$ is monitored during gravity assists to verify Jacobi energy conservation:
$$T_{\text{body}} = \frac{a_{\text{body}}}{a} + 2\cos i \sqrt{\frac{a}{a_{\text{body}}}(1 - e^2)}$$

### Circular Restricted Three-Body Problem (CR3BP)
CR3BP equations of motion are solved in the rotating frame centered at the Sun-planet barycenter:
$$\ddot{x} - 2\dot{y} = x - \frac{(1 - \mu^*)(x + \mu^*)}{r_1^3} - \frac{\mu^*(x - 1 + \mu^*)}{r_2^3}$$
$$\ddot{y} + 2\dot{x} = y - \frac{(1 - \mu^*)y}{r_1^3} - \frac{\mu^* y}{r_2^3}$$
$$\ddot{z} = -\frac{(1 - \mu^*)z}{r_1^3} - \frac{\mu^* z}{r_2^3}$$
The Jacobi constant is computed to monitor integration quality:
$$C = 2\Omega(x,y,z) - v^2$$

---

## 8. Current Validation Status

### Supported Validation Benchmarks
The codebase is validated against several reference cases (documented in the [Benchmarks Registry](../benchmarks.md)):
1.  **Analytical Correctness**: Verified via the Curtis Earth Satellite BVP (Example 5.2). Computes departure velocities exactly to a tolerance of $< 1\times 10^{-5}$ km/s.
2.  **Historical Integrity**: Direct transfers (Mars Odyssey 2001, MRO 2005) converge within 10% of historical durations (TOF $\approx 200 - 215$ days).
3.  **Flyby Deflection validation**: Mariner 10 (Venus), Voyager 1 (Jupiter), and Voyager 2 (Saturn) flyby geometries are verified to pass the unpowered feasibility gate.
4.  **Displacement Ratio Screening**: Displacement ratios are tracked to determine how much the planet moves in its orbit during the flyby. Ratios range from 23.3 (Mercury) to 1.1 (Neptune), helping engineers decide when patched-conics approximations are sufficient.

### Verification Categories
*   **Experimentally Verified**: The Universal Variables Lambert solver, single-flyby deflection constraints, and patched-conics mission optimization.
*   **Theoretically Supported**: Composable force perturbation models (J2, SRP, drag) and the CR3BP rotating frame transformations.
*   **Planned Work**: Low-thrust trajectory integration, and full N-body (all planets) propagation of complete tours.

---

## 9. Known Technical Debt

1.  **Patched-Conic Error Outside MGA-1DSM (Medium Severity)**: The gated chain solver and MCTS planner still use zero-radius patched conics, whose error is largest at the giant planets (about 260 m/s of unspent planetary potential at Jupiter's SOI; see [phase4_6_readiness_gate.md](../validation/phase4_6_readiness_gate.md)). The MGA-1DSM solver's `three_body` model removes it by integrating Sun + planet over each half-leg with no SOI cut-off. Joining Sun-only arcs at a finite SOI radius does *not* remove it: the result then depends on the boundary radius.
2.  **No Shadow models in SRP (Low Severity)**: Solar Radiation Pressure calculations assume the spacecraft is in constant sunlight, ignoring planetary eclipses.
3.  **Constant Scale-Height Atmospheres (Low Severity)**: Atmospheric drag models use static exponential scale heights ($H$) and ignore diurnal and solar-cycle variations.

---

## 10. Future Roadmap

1.  **MGA-1DSM for MESSENGER and Cassini (High Priority)**: The MGA-1DSM solver reproduces Galileo's VEEGA tour (including its 2:1 Earth resonance). Encode the MESSENGER and Cassini sequences as MGA-1DSM problems and validate them the same way.
2.  **Three-Body Model in the Chain Solver and MCTS (Medium Priority)**: Reuse the Sun + planet half-leg propagation (`astra.physics.soi_flyby`) outside MGA-1DSM.
3.  **SRP Umbra / Penumbra Shadows (Low Priority)**: Integrate analytical shadow cylinders to model Solar Radiation Pressure drops during planetary eclipses.

---

## 11. Engineering Principles

*   **Modularity**: Decouple numerical solvers (e.g., `RK45Integrator`) from physics forces and constraints. Ensure the API routing engine is isolated from core numerical computations.
*   **Physics-First Interfaces**: Prioritize scientific correctness and explicit validation gates over loose, unconstrained numerical convergence.
*   **Explainability**: Trajectory results must output a trace explaining launch window alignments, phase angles, and constraint limits in clear, physical terms.
*   **Validation-Driven Development**: All physical equations and algorithms must be verified against analytical benchmarks and regression locks before merging.
*   **Reproducibility**: Capture all seed states, SPICE kernel versions, and configuration files in JSON replay manifests to guarantee exact reproducibility of Pareto fronts.

---

## 12. Repository Status

*   **Maturity**: **Mid-Stage Production Ready**. The patched-conics core and the multi-objective optimizer are highly stable and thoroughly tested.
*   **Merge Readiness**: **High**. The full unit, integration, regression and benchmark suites pass in CI together with Ruff lint/format checks and strict Mypy.
*   **Confidence Level**: **95%** for inner-planet patched-conics trajectory generation.
*   **Biggest Technical Risks**:
    *   Numerical divergence during close-approach integrations near planetary surfaces.
    *   State branch ambiguity when mapping multi-revolution Lambert solutions in highly chaotic gravitational systems.
    *   The single-threaded singleton design of the SPICE ephemeris engine under high-concurrency API workloads.
