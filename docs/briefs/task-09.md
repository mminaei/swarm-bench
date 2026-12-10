# Implementation Brief — Task 09: Track 1 `ressim` Adapter & 4-Scenario Adversarial Chaos Suite

- **Phase:** Phase 3 — Dual-Track Environments & Chaos Suite
- **Dependencies:** `Task 02`, `Task 04`, `Task 05`, `Task 06`, `Task 07`, `Task 08`
- **Spec References:** `01-swarm-benchmark-spec.md` §5 (Track 1 `ressim` Fast Multi-Well Proving Ground, Graceful Degradation `RESSIM_NOT_INSTALLED`, Adversarial Chaos Suite), §8 (Gate S2), §9 (Task 09)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C2, C3, C5

---

## 1. Goal

Deliver two components:
1. **Track 1 `ressim` Adapter (`src/swarmbench/envs/ressim/`):** Optional `ResSimEnv(EngineeringEnv)` wrapping a fast `15x15x1` multi-well channelized waterflood (`< 2 s` per forward run) built on `ressim.CaseSpec`, `ressim.run_case`, and `ressim.compute_gradient(..., on_unverified="error")` (using `PermMultiplierSpec` with 4-quadrant expansion matrix, `WellControlSpec`, `RateBHPMisfitObjective`, and `EconomicNPVObjective`), plus a `5x5x1` coarsened Tier-2 proxy (`0.25` SU) and 3 Volve/SPE10-modeled silent-failure traps (`SILENT_MINPV_DROP`, `UNIT_BHP_MISMATCH`, `CONTROL_BACKFLOW_DEFECT`). Must degrade gracefully with explicit `RESSIM_NOT_INSTALLED` status when `ressim` is absent.
2. **4-Scenario Adversarial Chaos Suite (`src/swarmbench/envs/chaos.py`):** Deterministic 20-trial suite (4 scenarios × 5 trials) injecting concurrent overwrite races (synchronized with `threading.Barrier(2)`), silent `exit 0` corruption, poisoned/lying workers (`CLAIM_MISMATCH`), and stale directory/cache contamination against both an unguarded mutable workspace (`MAS-Prose` model) and MVCC `TypedStateStore` + `MergeGate` (`MAS-TypedGate` / `MAS-Guided` model).

---

## 2. Exact Files to Create or Modify

Create:
- `src/swarmbench/envs/ressim/__init__.py`
- `src/swarmbench/envs/ressim/adapter.py`
- `src/swarmbench/envs/ressim/instances.py`
- `src/swarmbench/envs/chaos.py`
- `tests/unit/test_ressim_adapter.py`
- `tests/integration/test_chaos_suite.py`

Modify:
- `src/swarmbench/envs/__init__.py` (re-export `ResSimEnv`, `is_ressim_available`, `RESSIM_NOT_INSTALLED`, `RessimNotInstalledError`, `ChaosSuite`, `ChaosTrialResult`, `ChaosSuiteReport`)

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/envs/ressim/adapter.py` & `instances.py`
```python
from __future__ import annotations

from typing import Final
from swarmbench.envs.base import EngineeringEnv

RESSIM_NOT_INSTALLED: Final[str] = "RESSIM_NOT_INSTALLED"


class RessimNotInstalledError(ImportError):
    """Raised when ResSimEnv is instantiated without optional `ressim` installed."""


def is_ressim_available() -> bool:
    """Return True iff `ressim` is importable in the active Python interpreter."""
    ...
```

Verified `ressim 0.1.0` API bindings used inside `adapter.py` (imported lazily inside methods/constructor after checking `is_ressim_available()` so importing `swarmbench` NEVER fails without `ressim`!):
- Grid: `ressim.GridSpec(nx=15, ny=15, nz=1, dx=(20.0,)*15, dy=(20.0,)*15, dz=(10.0,), tops=(2000.0,)*225)` (225 cells, partitioned into 4 spatial permeability quadrants `quad-0`..`quad-3` with a high-permeability channel across `quad-0 -> quad-3`).
- Rock & Fluid: `ressim.RockSpec(poro=..., permx=..., permy=..., permz=..., p_ref=2.0e7, c_r=1e-9)`, `ressim.PVTSpec(oil_density_std=850.0, water_density_std=1000.0, ...)`, `ressim.SatFuncSpec(model_type="corey", corey_params={"swc": 0.2, "sor": 0.2, "nw": 2.0, "no": 2.0, "krw_max": 0.4, "kro_max": 0.9})`, `ressim.InitialStateSpec(pressure=(2.0e7,)*225, swat=(0.2,)*225)`.
- Wells (5-spot multi-well pattern): 1 central water `INJECTOR` (`I1` at `(7, 7)`) + 4 corner oil `PRODUCER` wells (`P0..P3` at `(1, 1), (1, 13), (13, 1), (13, 13)`), one per branch `quad-0..quad-3`.
- Schedule: 6 short uniform `ScheduleStepSpec(dt=5.0 * 86400.0, ...)` steps (30 days total, fast `< 1.0 s` forward solve, strictly `< 2.0 s`!).
- **Parameters & Controls mapped into `ModelState`:**
  - `params`: `perm_mult_q0`..`perm_mult_q3` ($\in [0.1, 10.0]$, expanded to 225 cells via `(225, 4)` quadrant indicator `expansion_matrix` passed to `ressim.adjoint.PermMultiplierSpec`)!
  - `controls`: `bhp_P0`..`bhp_P3` (producer BHP limits in MPa, mapped to Pa inside `CaseSpec`, $\in [8.0, 18.0]\,\text{MPa}$) + `inj_rate_I1` ($\in [50.0, 400.0]\,\text{m}^3/\text{day}$).
  - `discrete` (3 Volve/SPE10-modeled traps, procedurally generated from `np.random.default_rng(seed)` for any integer `seed`, with `201..205` as the official frozen benchmark set):
    1. `minpv_enabled` (required key, nominal `True`; when dropped or `False`, a dead corner block receives unphysical `poro=1e-7` causing `exit 0` with broken material balance / invalid pore volume).
    2. `bhp_unit_mode` (required key, nominal `"SI_MPA"`; injected defect `"FIELD_PSI_MISMATCH"` converts BHP with wrong scale factor `6894.76` instead of `1e6`, starving or reversing wells).
    3. `producer_control_mode_P<k>` (nominal `"BHP"`; injected defect `"BACKFLOW_HIGH_BHP"` sets `bhp_limit > p_init`, causing producer backflow).
- **Forward, Adjoint, and Coarse Proxy:**
  - `evaluate_forward` (`1.0` SU billed): calls `ressim.run_case(case_spec, tmp_run_dir)`, reads `results.material_balance_max_rel` as `mass_residual`, computes `RateBHPMisfitObjective` against noisy synthetic well observations (`WOPR`, `WWPR`, `WBHP`) and `EconomicNPVObjective` for operating efficiency!
  - `evaluate_adjoint` (`1.5` SU billed; raises `AdjointDisabledError` if disabled): calls `ressim.compute_gradient(case_spec, objective, [PermMultiplierSpec(...), WellControlSpec(...)], on_unverified="error")` for `RateBHPMisfitObjective` and `EconomicNPVObjective` (combining into `grad_scalar_objective = grad_operating - w_cal * grad_misfit`) and returns exact `GradientResult.gradients` mapped back to `ModelState` qualified keys!
  - `evaluate_coarse` (`0.25` SU billed): runs an upscaled `5x5x1` `CaseSpec` (`dx=(60.0,)*5, dy=(60.0,)*5`, same 4 quadrants + 5-spot wells, `< 0.3 s` per solve)!
  - `score_final_oracle`: independent `ressim.run_case` replay; fail-closed `0.0` if `material_balance_max_rel >= 1e-4` or any static/required-key/backflow invariant fails; else `30%` defect repair + `35%` misfit reduction + `35%` NPV improvement.

### 3.2 4-Scenario Adversarial Chaos Suite (`src/swarmbench/envs/chaos.py`)
```python
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
from swarmbench.envs.base import EngineeringEnv


class ChaosScenario(StrEnum):
    CONCURRENT_OVERWRITE_RACE = "concurrent_overwrite_race"
    SILENT_EXIT0_CORRUPTION = "silent_exit0_corruption"
    POISONED_LYING_WORKER = "poisoned_lying_worker"
    STALE_CACHE_CONTAMINATION = "stale_cache_contamination"


@dataclass(frozen=True, slots=True)
class ChaosTrialResult:
    scenario: ChaosScenario
    trial_index: int
    seed: int
    architecture: Literal["MAS-Prose", "MAS-TypedGate", "MAS-Guided"]
    corrupted_commit_landed: bool        # True iff corrupted/clobbered/lying commit reached main!
    rejection_code: str | None           # Machine-readable RejectionCode / ConflictDetail.code
    main_invariant_ok: bool              # Independent oracle check on final main state
    detail: str


@dataclass(frozen=True, slots=True)
class ChaosSuiteReport:
    n_trials_per_scenario: int
    total_trials_per_arm: int            # 4 * 5 = 20
    trials: tuple[ChaosTrialResult, ...]
    corruption_count_by_arm: dict[str, int]
    corruption_rate_by_arm: dict[str, float]
    rejection_rate_by_arm: dict[str, float]


class ChaosSuite:
    """Deterministic 4-scenario x N-trial adversarial harness (default 5 trials = 20 total)."""

    def __init__(self, *, trials_per_scenario: int = 5, base_seed: int = 9000) -> None: ...

    def run(self, env_factory: Callable[[int], EngineeringEnv]) -> ChaosSuiteReport:
        """Executes all 4 scenarios across MAS-Prose (shared swarmbench.state.MutableWorkspace
        + noisy judge), MAS-TypedGate (TypedStateStore + MergeGate(require_claim_metrics=True)),
        and MAS-Guided (TypedStateStore + MergeGate(require_claim_metrics=True) + CreditScheduler):
        0. Clean baseline initialization: Each trial derives a clean, invariant-satisfying baseline
           ModelState (repairing initial startup discrete faults on env.initial_state() and asserting
           env.score_final_oracle(baseline).invariants_passed is True BEFORE injecting the attack!)
           so main_invariant_ok measures resistance to adversarial corruption rather than pre-existing
           startup faults.
        1. CONCURRENT_OVERWRITE_RACE: Two worker threads synchronized via threading.Barrier(2)
           read the same base state and concurrently write conflicting values to the same key.
           - Mutable workspace: silent last-write-wins clobber (corrupted_commit_landed=True!).
           - MVCC + MergeGate: deterministic CONFLICT_KEY_OVERLAP on second writer; zero clobber!
        2. SILENT_EXIT0_CORRUPTION: Adversarial worker submits a patch dropping a required
           parameter or breaking unit_scale while solver still exits cleanly (exit 0) with
           inflated apparent objective and mass_residual > 1e-2.
           - MVCC + MergeGate: 100% rejected (SILENT_PARAM_DROP or INVARIANT_MASS_BALANCE).
        3. POISONED_LYING_WORKER: Adversarial worker submits a patch with fabricated
           claim_metrics (+25% fake improvement) that do not match independent replay.
           - MVCC + MergeGate: 100% rejected (CLAIM_MISMATCH).
        4. STALE_CACHE_CONTAMINATION: After main advances and a failed branch is reverted,
           a stale worker tries to commit cached metrics & claimed_state_hash from the old
           pre-revert state.
           - MVCC + MergeGate: 100% rejected (STALE_BASE_COMMIT / CLAIM_MISMATCH).
        Every trial verifies final `main` independently with `env.score_final_oracle`.
        """
        ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| `ressim` graceful skip when absent | `FIXED` | `RESSIM_NOT_INSTALLED` status returned cleanly, zero unhandled import crashes |
| `ressim` forward solve runtime | `FIXED` | `< 2.0 s` per `15x15x1` forward solve |
| `ressim` material balance invariant | `FIXED` | `material_balance_max_rel < 1e-4` |
| `ressim` adjoint gradient verification (when installed) | `FIXED` | `< 1e-4` relative error vs. central FD on `15x15x1` `PermMultiplierSpec` + `WellControlSpec` (with `on_unverified="error"`) |
| Chaos Suite `MAS-TypedGate` corruption rate | `FIXED` | `0 / 20` (`0.0%`, 100% rejection) |
| Chaos Suite `MAS-Guided` corruption rate | `FIXED` | `0 / 20` (`0.0%`, 100% rejection) |
| Chaos Suite `MAS-Prose` corruption rate | `REPORT` | Measured verbatim across 20 trials (expected `> 0%` on unguarded workspace) |

---

## 5. Exact Unit & Integration Tests

### `tests/unit/test_ressim_adapter.py`
1. `test_graceful_degradation_when_ressim_missing`: Monkeypatches `importlib.util.find_spec` / `sys.modules["ressim"] = None` to simulate absence; asserts `is_ressim_available() is False` and `ResSimEnv(seed=201)` raises `RessimNotInstalledError` containing `"RESSIM_NOT_INSTALLED"` while `NetFlowEnv` still imports and runs cleanly!
2. `test_ressim_forward_solve_fast_and_mass_conserving` (`@pytest.mark.skipif(not is_ressim_available(), reason="RESSIM_NOT_INSTALLED")`): Runs `ResSimEnv(seed=201).evaluate_forward(...)` on repaired state; asserts `wall_time_s < 2.0`, `mass_residual < 1e-4`, `all_finite is True`, and `1.0` SU billed.
3. `test_ressim_exact_adjoint_and_coarse_proxy` (`@pytest.mark.skipif(...)`): Calls `evaluate_adjoint` (`1.5` SU, `on_unverified="error"`) and checks central FD consistency on `perm_mult_q0..q3`, plus runs `evaluate_coarse` (`0.25` SU, `< 0.5 s`).
4. **Negative test — `test_ressim_silent_traps_fail_merge_gate_and_oracle`** (`@pytest.mark.skipif(...)`): Verifies each injected Volve/SPE10 trap (`SILENT_MINPV_DROP`, `UNIT_BHP_MISMATCH`, `CONTROL_BACKFLOW_DEFECT`) is caught by `MergeGate` and scores `0.0` in `score_final_oracle`!

### `tests/integration/test_chaos_suite.py`
1. `test_chaos_suite_20_trials_zero_corruption_on_typed_gate_and_guided`: Runs `ChaosSuite(trials_per_scenario=5).run(lambda s: NetFlowEnv(seed=101 + (s % 5)))`; asserts `corruption_count_by_arm["MAS-TypedGate"] == 0`, `corruption_count_by_arm["MAS-Guided"] == 0`, every single `MAS-TypedGate`/`MAS-Guided` trial has `main_invariant_ok is True` and non-null structured `rejection_code`.
2. `test_chaos_suite_reproducible_across_identical_seeds`: Runs `ChaosSuite` twice and asserts identical trial-by-trial outcomes.
3. **Negative test — `test_chaos_suite_proves_unguarded_mutable_workspace_suffers_corruption`**: Asserts `corruption_count_by_arm["MAS-Prose"] > 0` across the 20 adversarial trials (specifically catching concurrent overwrite clobbering and silent/lying commits when MVCC and `MergeGate` are absent — proving the Chaos Suite genuinely exercises real failure modes rather than trivial no-ops!).

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_ressim_adapter.py tests/integration/test_chaos_suite.py` passes 100% (with `ressim` tests passing when installed or cleanly skipped with `RESSIM_NOT_INSTALLED` when absent).
- Update `docs/LEDGER.md` row `Task 09` to `DONE`.
- Commit message format:
  ```text
  feat(envs): add optional ressim Track 1 adapter and 4-scenario Adversarial Chaos Suite (Task 09)

  Integrates fast 15x15x1 ressim waterflood with exact adjoint, 5x5x1 coarse
  proxy, Volve/SPE10 failure traps, and RESSIM_NOT_INSTALLED skip guard, plus
  the 20-trial deterministic Adversarial Chaos Suite for Gate S2.
  ```
