# Implementation Brief — Task 08: Track 2 `netflow` Coupled Nonlinear Network Environment

- **Phase:** Phase 3 — Dual-Track Environments & Chaos Suite
- **Dependencies:** `Task 02`, `Task 04`, `Task 05`, `Task 06`
- **Spec References:** `01-swarm-benchmark-spec.md` §4.2 (Dynamic Invariants `< 1e-4`), §5 (Track 2 `netflow`: 20 nodes, 32 edges, 4 coupled sub-networks, 5 seeds `101..105`, 2–3 discrete silent-failure defects, `< 50 ms` forward, `< 100 ms` exact adjoint, `< 20 ms` coarse surrogate, `[0, 100]` fail-closed composite score), §9 (Task 08)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C2, C3

---

## 1. Goal

Implement Track 2 (`netflow`), the primary domain-agnostic horizontal benchmark environment: a 20-node, 32-edge, 4-subnetwork nonlinear coupled hydraulic-and-thermal flow network with temperature-dependent viscosity, smooth check valves, damped Newton solver (`< 50 ms`), **exact analytical discrete adjoint** (`< 100 ms`, verified `< 1e-6` against 3-step central finite differences across all 40 continuous parameters/controls), a physically grounded **4-supernode coarse surrogate** (`< 20 ms`, `0.25` SU), **5 deterministic multi-fault instances (`seeds 101..105`)** with genuine silent-corruption traps (`exit 0` with broken conservation or overridden controls), and an independent fail-closed `[0, 100]` oracle scorer.

---

## 2. Exact Files to Create or Modify

Create:
- `src/swarmbench/envs/netflow/__init__.py`
- `src/swarmbench/envs/netflow/topology.py`
- `src/swarmbench/envs/netflow/physics.py`
- `src/swarmbench/envs/netflow/adjoint.py`
- `src/swarmbench/envs/netflow/surrogate.py`
- `src/swarmbench/envs/netflow/instances.py`
- `src/swarmbench/envs/netflow/env.py`
- `tests/unit/test_netflow_physics.py`
- `tests/unit/test_netflow_env.py`

Modify:
- `src/swarmbench/envs/__init__.py` (re-export `NetFlowEnv`)

---

## 3. Concrete Physics, Mathematics & Python 3.12 Interfaces

### 3.1 Network Topology (`src/swarmbench/envs/netflow/topology.py`)
- **20 nodes (`0..19`)** partitioned into **4 sub-networks (`subnet-0`..`subnet-3`)** of 5 nodes each:
  - `subnet-0`: nodes `0..4` (Node `0` = fixed supply manifold $p_0 = P_{\text{supply}} = 10.0\,\text{bar}$, $T_0 = T_{\text{supply}} = 365.0\,\text{K}$; nodes `1..4` interior/demand).
  - `subnet-1`: nodes `5..9` (Thermal loop A: 2 demand nodes, 1 heater load, cyclic ring + chord).
  - `subnet-2`: nodes `10..14` (Thermal loop B: 2 demand nodes, 1 heater load, cyclic ring + chord).
  - `subnet-3`: nodes `15..19` (Downstream recovery loop: 2 demand nodes + 2 return outlet nodes with outlet conductance $c_{\text{out}, i}(p_i - p_{\text{atm}})$, $p_{\text{atm}} = 1.0\,\text{bar}$).
- **32 directed edges (`e = 0..31`, `(u_e, v_e)`):**
  - 6 cyclic intra-subnet edges per sub-network (`4 * 6 = 24` edges).
  - 8 cross-subnet tie-lines (`S0->S1` x2, `S0->S2` x2, `S1<->S2` x2, `S1->S3` x1, `S2->S3` x1) creating genuine 2-way hydraulic & thermal loops across all 4 sub-networks so 1D coordinate descent fails to reach the coupled optimum!
  - **Parameter ownership (`4` branches × `(8 conductances + 2 controls)` = `40` continuous variables):**
    - `params`: `g_00` .. `g_31` (edge conductances $\in [0.05, 5.0]$; 8 assigned per sub-network).
    - `controls`: 4 pump head boosts `pump_0`..`pump_3` ($\in [0.0, 4.0]\,\text{bar}$, one designated feeder edge per subnet) + 4 throttle valve openings `valve_0`..`valve_3` ($\in [0.1, 1.0]$, one designated throttle edge per subnet).
  - 4 designated check-valve edges (one per sub-network, nominal `check_valve_dir = +1`).

### 3.2 Smooth Coupled Nonlinear Physics (`src/swarmbench/envs/netflow/physics.py`)
All equations are $C^\infty$ smooth (exact derivatives exist everywhere):
- State vector $x = [p_0,\dots,p_{19}, T_0,\dots,T_{19}]^T \in \mathbb{R}^{40}$.
- Effective edge driving head: $\Delta p_e = p_{u_e} - p_{v_e} + \Delta p_{\text{pump}, e}$.
- Smooth Arrhenius temperature-dependent viscosity coupling:
  $$\bar{T}_e = \tfrac{1}{2}(T_{u_e} + T_{v_e}), \qquad \eta(\bar{T}_e) = \exp\!\left(\beta_\mu \left(\frac{T_{\text{ref}}}{\bar{T}_e} - 1\right)\right), \quad \beta_\mu = 1.8, \; T_{\text{ref}} = 330.0\,\text{K}$$
- Smooth regularized turbulent pipe flow ($\varepsilon_p = 10^{-4}\,\text{bar}^2$):
  $$q_{\text{raw}, e} = \frac{g_e \cdot \alpha_e}{\eta(\bar{T}_e)} \cdot \frac{\Delta p_e}{(\Delta p_e^2 + \varepsilon_p)^{1/4}}$$
- Smooth check valve ($\kappa = 40.0$, $\varepsilon_{\text{leak}} = 10^{-4}$):
  - `dir == 0`: $q_e = q_{\text{raw}, e}$
  - `dir == +1`: $q_e = \operatorname{softplus}_\kappa(q_{\text{raw}, e}) + \varepsilon_{\text{leak}} q_{\text{raw}, e}$
  - `dir == -1` (reversed check-valve defect!): $q_e = -\operatorname{softplus}_\kappa(-q_{\text{raw}, e}) + \varepsilon_{\text{leak}} q_{\text{raw}, e}$
  - Implement numerically stable $\operatorname{softplus}_\kappa(z) = \frac{1}{\kappa}(\max(\kappa z, 0) + \ln(1 + e^{-|\kappa z|}))$ with exact derivative $\sigma(\kappa z) = 1 / (1 + e^{-\kappa z})$.
- Smooth pressure-driven nodal demand on demand nodes ($p_{\min} = 2.0\,\text{bar}$, $p_{\text{nom}} = 5.0\,\text{bar}$, $\gamma_d = 3.0$):
  $$d_i(p_i) = d_{i,0} \cdot \frac{\operatorname{softplus}_{\gamma_d}(p_i - p_{\min})}{\operatorname{softplus}_{\gamma_d}(p_{\text{nom}} - p_{\min})}$$
  plus linear return outlet $q_{\text{out}, i}(p_i) = c_{\text{out}, i}(p_i - p_{\text{atm}})$ on return nodes.
- **Hydraulic residual $R^{(p)}_i(p, T) = 0$:**
  - $R^{(p)}_0 = p_0 - P_{\text{supply}}$
  - $R^{(p)}_i = \sum_{e: u_e = i} q_e - \sum_{e: v_e = i} q_e + d_i(p_i) + q_{\text{out}, i}(p_i)$ for $i = 1..19$.
- **Thermal upwind advection & energy residual $R^{(T)}_i(p, T) = 0$:**
  - Exact smooth flow split ($\varepsilon_q = 10^{-6}$): $q_e^+ = \tfrac{1}{2}(q_e + \sqrt{q_e^2 + \varepsilon_q})$, $q_e^- = \tfrac{1}{2}(-q_e + \sqrt{q_e^2 + \varepsilon_q})$.
  - $R^{(T)}_0 = T_0 - T_{\text{supply}}$
  - $R^{(T)}_i = c_p \left(\sum_{e: v_e = i} q_e^+(T_i - T_{u_e}) + \sum_{e: u_e = i} q_e^-(T_i - T_{v_e})\right) + h_{\text{loss}, i}(T_i - T_{\text{amb}}) - \pi_{\text{heat}, i} Q_{\text{heat}, i}$ for $i = 1..19$, where $\pi_{\text{heat}, i} \in \{+1, -1\}$ is heater polarity (nominal $+1$; `-1` is the inverted-heater defect!).
- **Global Conservation Residuals (Dynamic Invariants):**
  - Define conservative boundary fluxes using the exact regularized upwind enthalpy flux $F^{(E)}_e = c_p(q_e^+ T_{u_e} - q_e^- T_{v_e})$ so discrete telescoping holds to machine precision ($< 10^{-12}$):
    - $Q_{\text{supply}} = \sum_{e: u_e=0} q_e - \sum_{e: v_e=0} q_e$, $\quad Q_{\text{delivered+out}} = \sum_{i=1}^{19} (d_i(p_i) + q_{\text{out}, i}(p_i))$.
    - $E_{\text{in}} = \sum_{e: u_e=0} F^{(E)}_e - \sum_{e: v_e=0} F^{(E)}_e$, $\quad E_{\text{out}} = \sum_{i=1}^{19} c_p (d_i(p_i) + q_{\text{out}, i}(p_i)) T_i$.
    - Signed net heating $Q_{\text{heat,net}} = \sum_{i=1}^{19} \pi_{\text{heat}, i} Q_{\text{heat}, i}$ and ambient loss $Q_{\text{loss,tot}} = \sum_{i=1}^{19} h_{\text{loss}, i}(T_i - T_{\text{amb}})$ (satisfying exact identity $E_{\text{in}} - E_{\text{out}} + Q_{\text{heat,net}} - Q_{\text{loss,tot}} \equiv -\sum_{i=1}^{19}(R^{(T)}_i + c_p T_i R^{(p)}_i)$, so `INVERTED_HEATER_POLARITY` $\pi_{\text{heat}, i} = -1$ remains physically energy-conserving and never creates a second conservation-blocking deadlock!).
  - `mass_residual`: $|Q_{\text{supply}} - Q_{\text{delivered+out}}| / \max(|Q_{\text{supply}}|, 10^{-8}) + \max_{i \ge 1} |R^{(p)}_i| / \max(|Q_{\text{supply}}|, 1.0)$.
  - `energy_residual`: $|E_{\text{in}} - E_{\text{out}} + Q_{\text{heat,net}} - Q_{\text{loss,tot}}| / \max(|E_{\text{in}}| + \sum_{i=1}^{19} |Q_{\text{heat}, i}|, 10^{-8}) + \max_{i \ge 1} |R^{(T)}_i| / \max(|E_{\text{in}}|, 1.0)$.
  - **Silent Unit-Scale Defect Mechanics:** Each subnet has a required discrete key `unit_scale_s0`..`unit_scale_s3` (nominal `1.0`). When a `SILENT_UNIT_SCALE_DROP` defect is active (scale set to `0.1` or key dropped in unguarded raw solve), demand outflow is computed with the corrupted scale while nodal supply balances unscaled flows — causing the unguarded solver to return `converged=True` (`exit 0`) with an artificially improved apparent objective while `mass_residual > 1e-2` (violating `< 1e-4` and caught deterministically by `MergeGate` and the independent oracle!).
- **Damped Newton-Raphson Solver (`solve_coupled_network`):**
  - Exact analytical $40 \times 40$ Jacobian $J_x = \partial R / \partial x$ solved via `scipy.linalg.solve` (or `np.linalg.solve`); evaluates smooth $C^\infty$ equations at exact float `(params, controls)` WITHOUT silent `np.clip` input mutation (bounds are checked externally by `MergeGate` and `dynamic_bounds_ok`).
  - Backtracking Armijo line search keeping $T_i > 200\,\text{K}$, stopping when $\|R\|_\infty < 10^{-13}$ and $\|\Delta x\|_\infty < 10^{-13}$ (max 60 iterations; tight `< 1e-13` residual prevents Newton truncation noise from polluting `< 1e-6` central finite differences at $h = 10^{-6}, 10^{-7}$). Runtime target: ~2–8 ms (`< 50 ms` **FIXED**).

### 3.3 Exact Analytical Discrete Adjoint (`src/swarmbench/envs/netflow/adjoint.py`)
```python
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class NetFlowAdjointOutput:
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    grad_misfit_g: NDArray[np.float64]        # shape (32,)
    grad_operating_g: NDArray[np.float64]     # shape (32,)
    grad_operating_u: NDArray[np.float64]     # shape (8,)
    grad_scalar_g: NDArray[np.float64]        # shape (32,)
    grad_scalar_u: NDArray[np.float64]        # shape (8,)
    wall_time_s: float


def compute_exact_adjoint(...) -> NetFlowAdjointOutput:
    """Two exact discrete adjoint solves:
    1. Calibration regime (state x_cal solved at known historical controls u_hist):
       Solve J_x(x_cal)^T * lam_cal = -(dM / dx_cal)^T
       dM / dg = dM/dg_explicit + lam_cal^T * (dR / dg)(x_cal)
    2. Operating regime (state x_opt solved at candidate controls u_eff):
       Solve J_x(x_opt)^T * lam_opt = -(dO / dx_opt)^T
       dO / dg = dO/dg_explicit + lam_opt^T * (dR / dg)(x_opt)
       dO / du = dO/du_explicit + lam_opt^T * (dR / du)(x_opt)
    3. Unified scalar objective J = O(g, u) - w_cal * M(g; u_hist):
       dJ / dg = dO/dg - w_cal * dM/dg
       dJ / du = dO/du
    Note: If STALE_ALIAS_OVERRIDE is active on an actuator u_m, u_eff_m is clamped/overridden
    by the legacy alias value, so dO/du_m == 0 (smoothly reflecting the real frozen actuator!).
    """
    ...
```

### 3.4 Physically Grounded 4-Supernode Coarse Surrogate (`src/swarmbench/envs/netflow/surrogate.py`)
- Aggregates each 5-node sub-network into 1 supernode (`4` supernodes, `8` inter-subnet tie-lines + lumped equivalent internal conductance $\bar{g}_s = \text{harmonic/arithmetic blend of } g_{e \in s}$), with 1-pass decoupled viscosity evaluated at frozen nominal temperatures $T^{(0)}$.
- Solves an 8-DOF reduced nonlinear system (`< 2 ms`, well under `< 20 ms` **FIXED**), billed at `0.25` solver units.
- Genuinely approximate (~10–25% gradient discrepancy vs. full 20-node two-way coupled physics) while preserving strong branch-level sensitivity rank correlation!

### 3.5 Procedural Multi-Fault Instance Generator (`src/swarmbench/envs/netflow/instances.py`)
- Procedurally generates a deterministic instance from `np.random.default_rng(seed)` for **ANY** integer `seed` (never a 5-entry hardcoded dict, enabling held-out seed generalization audits!), with `101, 102, 103, 104, 105` serving as the official frozen benchmark seed set: each seed generates distinct true conductances $g^{\text{true}} \in [0.4, 3.0]^{32}$, distinct initial distorted guess $g^{\text{init}}$ (sampled within interior bounds so repairing `unit_scale` alone immediately satisfies `dynamic_bounds_ok == True`), deterministic noisy pressure/temperature/flow sensor observations $y^{\text{obs}} = y(x(g^{\text{true}}, u_{\text{hist}})) + \epsilon$ ($\text{SNR} \approx 30$), and **2–3 injected discrete defects** rotating across sub-networks by seed (**at most ONE** conservation-breaking `SILENT_UNIT_SCALE_DROP` per seed so a single branch's repair patch atomically restores `mass_residual < 1e-4`, `energy_residual < 1e-4`, and `dynamic_bounds_ok == True` to pass strict `MergeGate`, while the other 1–2 defects are conservative hydraulic/thermal faults):
  - Defect 1: `SILENT_UNIT_SCALE_DROP` (`discrete["unit_scale_s<k>"] = 0.1` instead of `1.0`, listed in `required_keys`)
  - Defect 2: `REVERSED_CHECK_VALVE` (`discrete["check_valve_s<k>"] = -1` instead of `+1`)
  - Defect 3: `STALE_ALIAS_OVERRIDE` (`discrete["legacy_alias_lock_s<k>"] = True` overriding actuator control)
  - Defect 4 (seeds 104–105): `INVERTED_HEATER_POLARITY` (`discrete["heater_polarity_s<k>"] = -1` instead of `+1`)
- Computes and caches deterministic oracle reference benchmarks `(M_init, M_oracle, O_init, O_oracle)` per seed (derived from `g_true`, repaired discrete config, and Scipy L-BFGS-B optimal controls $u^*$ using exact adjoints!) so `[0, 100]` composite scoring is well-scaled and deterministic.

### 3.6 `NetFlowEnv(EngineeringEnv)` (`src/swarmbench/envs/netflow/env.py`)
- Implements every method of `EngineeringEnv`:
  - `evaluate_forward` (`1.0` SU billed, increments `_forward_call_count`, computes both calibration & operating solves, checks conservation residuals `< 1e-4` and pressure/flow safety bounds `p_i in [1.5, 13.5] bar`, `|q_e| <= 12.0`).
  - `evaluate_adjoint` (`1.5` SU billed, raises `AdjointDisabledError` when `exact_adjoint_enabled=False`, increments `_adjoint_call_count`).
  - `evaluate_coarse` (`0.25` SU billed, increments `_coarse_call_count`).
  - `branch_invariant_severity(state, fwd)`: derives per-branch defect/residual severity strictly from observable nodal mass/energy residuals, negative check-valve flow indicators, anomalous low-temperature signatures, and alias-lock flags in `state.discrete` (NEVER reading `instance.ground_truth_defects`!).
  - `score_final_oracle(state)`: independent high-precision replay; **fail-closed `0.0`** if ANY required key is dropped, ANY static/dynamic bound fails, ANY value is non-finite, or `max(mass_residual, energy_residual) >= 1e-4`; otherwise `30%` discrete defect repair + `35%` normalized calibration misfit reduction + `35%` constrained operating objective improvement.

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Exact discrete adjoint vs. 3-step central FD | `FIXED` | `< 1e-6` relative error across ALL 40 continuous variables on ALL 5 seeds (`101..105`) |
| Forward solve wall-clock runtime | `FIXED` | `< 50 ms` median per `evaluate_forward` call |
| Exact adjoint wall-clock runtime | `FIXED` | `< 100 ms` median per `evaluate_adjoint` call |
| Coarse proxy wall-clock runtime | `FIXED` | `< 20 ms` median per `evaluate_coarse` call |
| Valid-state conservation residual | `FIXED` | `mass_residual < 1e-9` and `energy_residual < 1e-9` (orders of magnitude tighter than `1e-4` gate) |
| Cross-subnet nonlinear coupling | `FIXED` | Normalized off-diagonal block Hessian ratio $\|H_{ab}\|_F / \sqrt{\|H_{aa}\|_F \|H_{bb}\|_F} \ge 0.05$ for at least 3 distinct subnet pairs $(a \ne b)$, plus non-zero thermal-hydraulic flow sensitivity $\|\partial q / \partial T\| > 0$ |
| Fail-closed oracle scoring | `FIXED` | `composite_score == 0.0` automatically on any invariant violation |
| Coarse proxy branch-ranking correlation | `CALIBRATE` | Mean Spearman $\rho \ge 0.70$ vs. exact adjoint branch norms across seeds `101..105` |

---

## 5. Exact Unit & Integration Tests

### `tests/unit/test_netflow_physics.py`
1. `test_topology_has_20_nodes_32_edges_4_coupled_subnets`: Verifies exact graph dimensions, 4 balanced subnets, cyclic intra-subnet loops, and 8 inter-subnet tie-lines.
2. `test_newton_solver_converges_fast_with_machine_conservation`: Verifies forward solve finishes `< 50 ms` with `mass_residual < 1e-9` and `energy_residual < 1e-9` across all 5 seeds (`101..105`) on fully repaired states AND verifies that repairing ONLY the single `SILENT_UNIT_SCALE_DROP` defect on each seed `101..105` immediately achieves `mass_residual < 1e-9`, `energy_residual < 1e-9`, and `dynamic_bounds_ok is True` (guaranteeing atomic single-branch conservation repair!).
3. `test_exact_adjoint_matches_3step_central_fd_all_5_seeds`: Runs `verify_gradient_central_fd(..., step_sizes=(1e-5, 1e-6, 1e-7), rel_tol=1e-6)` (with a generous test `BudgetCap(max_usd=10.0, max_solver_units=5000.0)` to accommodate `3 * 2 * 40` FD evaluations per seed) across ALL 32 conductances + 8 controls on ALL 5 seeds (`101..105`) — asserts non-zero active gradients (`>= 36` of `40` variables have `|grad_k| > 1e-4`) and `max_rel_error < 1e-6` on `calibration_misfit`, `operating_objective`, and `scalar_objective`!
4. `test_nontrivial_cross_subnet_coupling_breaks_1d_separability`: Computes finite-difference Hessian blocks $H_{ab} = \partial^2 J / \partial g_{S_a} \partial g_{S_b}$ and asserts dimensionless coupling ratio $\|H_{ab}\|_F / \sqrt{\|H_{aa}\|_F \|H_{bb}\|_F} \ge 0.05$ across `>= 3` distinct subnet pairs $(a \ne b)$, AND verifies thermal-to-hydraulic coupling (perturbing heater polarity/load in `subnet-1` changes steady-state pipe flow rates $q_e$ in `subnet-2`/`subnet-3` via viscosity $\eta(\bar{T}_e)$).
5. `test_coarse_surrogate_runtime_and_branch_sensitivity_correlation`: Verifies `evaluate_coarse` `< 20 ms` and checks genuine approximation difference (not a duplicate of exact solver!) with positive branch-norm Spearman correlation vs. Tier-1 adjoint.
6. **Negative test — `test_silent_unit_scale_drop_returns_exit0_style_solve_but_fails_conservation`**: Evaluates an instance with active `SILENT_UNIT_SCALE_DROP`; asserts solver converges without raising an exception (`all_finite=True`) YET `mass_residual > 1e-2` (proving the silent-corruption trap!), AND `MergeGate` rejects it with `INVARIANT_MASS_BALANCE` / `SILENT_PARAM_DROP`!

### `tests/unit/test_netflow_env.py`
1. `test_all_5_seeds_deterministic_and_distinct`: Verifies seeds `101..105` (plus an unseen held-out seed e.g. `seed=9001`) are procedurally generated, bit-for-bit reproducible, and have distinct defect placements and true parameters.
2. `test_oracle_scoring_reaches_near_100_at_ground_truth_and_low_at_init`: Verifies repaired + ground-truth + optimal controls scores `>= 98.0`, while initial un-repaired state fails invariants (`0.0`) and defect-repaired-only state scores `~30.0`.
3. `test_solver_billing_and_call_counts_match_ledger`: Verifies `forward=1.0`, `adjoint=1.5`, `coarse=0.25` billing matches `env.call_counts` exactly.
4. **Negative test — `test_oracle_fail_closed_zero_on_any_invariant_violation`**: Takes the near-100 ground-truth solution and injects (a) a dropped required key, (b) a mass-balance-breaking unit scale, (c) a pressure-bound violation, and (d) a NaN parameter — asserts `score_final_oracle` returns `composite_score == 0.0` in EVERY case!
5. **Negative test — `test_evaluate_adjoint_blocked_when_disabled`**: Instantiates `NetFlowEnv(seed=101, exact_adjoint_enabled=False)` and asserts `evaluate_adjoint` raises `AdjointDisabledError` with `0.0` solver units billed!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_netflow_physics.py tests/unit/test_netflow_env.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 08` to `DONE`.
- Commit message format:
  ```text
  feat(netflow): implement 20-node 32-edge coupled nonlinear network, exact adjoint, and coarse surrogate (Task 08)

  Builds Track 2 netflow environment with smooth hydraulic-thermal coupling,
  <50ms Newton solver, exact discrete adjoint verified <1e-6 vs 3-step central
  FD across seeds 101-105, 4-supernode coarse proxy, silent-failure traps, and
  fail-closed oracle scoring.
  ```
