# Implementation Brief — Task 06: `EngineeringEnv` Contract & Tiered Sensitivity Engine (T1/T2)

- **Phase:** Phase 2 — Sensitivity Engine & Credit Scheduler
- **Dependencies:** `Task 02`, `Task 04`, `Task 05`
- **Spec References:** `01-swarm-benchmark-spec.md` §3 (`solver_units`: `1.0`, `1.5`, `0.25`), §4.3 (Tiered Sensitivity Engine — Tier 1 exact adjoint & Tier 2 black-box coarse/screening billed to `BudgetLedger`), §5 (Abstract `EngineeringEnv` interface), §8 (Gate S5), §9 (Task 06)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C2, C3, C4

---

## 1. Goal

Define the domain-agnostic `EngineeringEnv` abstract base class (conforming to Task 05's `ReplayEvaluator` protocol) so all four experimental arms and the scheduler work identically across Track 2 (`netflow`) and Track 1 (`ressim`) with zero domain hacks. Implement the **Tiered Sensitivity Engine** supporting:
- **Tier 1 (`TIER_1_ADJOINT`):** Exact analytical/discrete adjoint gradients (`1.5` solver units billed via `BudgetLedger`), plus a reusable 3-step central finite-difference gradient verifier (`< 1e-6` relative error).
- **Tier 2 (`TIER_2_BLACKBOX`):** Disables exact adjoints completely; computes per-branch sensitivity estimates via (a) `coarse_fd` central directional finite differences on `evaluate_coarse` (`0.25` SU per eval) and (b) deterministic `sobol_screening` (Morris/Sobol elementary effects on `evaluate_coarse` using `scipy.stats.qmc.Sobol`), billing EVERY single perturbation honestly to `BudgetLedger`.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/envs/__init__.py`
- `src/swarmbench/envs/base.py`
- `src/swarmbench/scheduler/__init__.py`
- `src/swarmbench/scheduler/sensitivity.py`
- `tests/unit/test_sensitivity.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/envs/base.py`
```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray
from swarmbench.gates.protocols import ReplayEvalOutput
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState


class AdjointDisabledError(RuntimeError):
    """Raised if evaluate_adjoint is called when exact_adjoint_enabled is False."""


@dataclass(frozen=True, slots=True)
class SubproblemBranchSpec:
    """Partition of state keys assigned to one specialist branch (4 branches total)."""
    branch_id: str                       # e.g. "subnet-0" .. "subnet-3"
    description: str
    param_keys: tuple[str, ...]          # Unqualified keys in ModelState.params
    control_keys: tuple[str, ...]        # Unqualified keys in ModelState.controls
    discrete_keys: tuple[str, ...]       # Unqualified keys in ModelState.discrete


@dataclass(frozen=True, slots=True)
class ForwardResult:
    state_hash: str
    calibration_misfit: float            # Lower is better (>= 0)
    operating_objective: float           # Higher is better
    scalar_objective: float              # Unified scalar J to MAXIMIZE (= operating_obj - w_cal * misfit)
    mass_residual: float
    energy_residual: float | None
    all_finite: bool
    dynamic_bounds_ok: bool
    dynamic_bound_violations: tuple[str, ...]
    active_node_count: int
    expected_node_count: int
    saturation_sum_error: float = 0.0
    diagnostics: dict[str, float] = field(default_factory=dict)  # Sensor residuals, anomalies
    wall_time_s: float = 0.0

    def to_replay_eval(self) -> ReplayEvalOutput:
        return ReplayEvalOutput(
            metrics={
                "calibration_misfit": self.calibration_misfit,
                "operating_objective": self.operating_objective,
                "scalar_objective": self.scalar_objective,
            },
            mass_residual=self.mass_residual,
            energy_residual=self.energy_residual,
            all_finite=self.all_finite,
            dynamic_bounds_ok=self.dynamic_bounds_ok,
            dynamic_bound_violations=self.dynamic_bound_violations,
            active_node_count=self.active_node_count,
            expected_node_count=self.expected_node_count,
            saturation_sum_error=self.saturation_sum_error,
        )


@dataclass(frozen=True, slots=True)
class AdjointResult:
    forward: ForwardResult
    param_keys: tuple[str, ...]          # Qualified keys ("params.k", "controls.k")
    grad_scalar_objective: dict[str, float]  # Exact dJ/dphi for each qualified key
    grad_calibration_misfit: dict[str, float]
    grad_operating_objective: dict[str, float]
    wall_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class CoarseResult:
    state_hash: str
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    mass_residual: float
    all_finite: bool
    wall_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class EnvScoreBreakdown:
    """Post-run independent oracle verification & [0, 100] composite score."""
    invariants_passed: bool
    failure_reasons: tuple[str, ...]
    mass_residual: float
    energy_residual: float | None
    defects_repaired: int
    defects_total: int
    defect_score: float                  # [0, 30]
    calibration_score: float             # [0, 35]
    optimization_score: float            # [0, 35]
    composite_score: float               # 0.0 if not invariants_passed else sum (0..100)
    calibration_misfit: float
    operating_objective: float


class EngineeringEnv(ABC):
    """Domain-agnostic benchmark environment shared identically across all 4 arms."""

    def __init__(self, *, name: str, seed: int, exact_adjoint_enabled: bool = True) -> None:
        self.name = name
        self.seed = seed
        self.exact_adjoint_enabled = exact_adjoint_enabled
        self._forward_call_count: int = 0
        self._adjoint_call_count: int = 0
        self._coarse_call_count: int = 0

    @property
    def call_counts(self) -> dict[str, int]:
        """Instrumentation counters used by Gate S1 (zero unbilled calls) & Gate S5 (0 adjoints)."""
        return {
            "forward": self._forward_call_count,
            "adjoint": self._adjoint_call_count,
            "coarse": self._coarse_call_count,
        }

    @abstractmethod
    def problem_spec_dict(self) -> dict[str, object]:
        """Canonical problem spec dict (hashed into RunProvenance)."""

    @abstractmethod
    def initial_state(self) -> ModelState: ...

    @abstractmethod
    def branches(self) -> tuple[SubproblemBranchSpec, ...]: ...

    @abstractmethod
    def static_bounds(self) -> dict[str, tuple[float, float]]: ...

    @abstractmethod
    def branch_invariant_severity(self, state: ModelState, fwd: ForwardResult) -> dict[str, float]:
        """Estimate non-negative unresolved defect / residual severity per branch_id
        from observable telemetry ONLY (never peeking at hidden ground-truth defects!).
        """

    @abstractmethod
    def evaluate_forward(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ForwardResult:
        """Reserve & settle 1.0 solver unit via ledger BEFORE executing forward physics."""

    @abstractmethod
    def evaluate_adjoint(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> AdjointResult:
        """MUST raise AdjointDisabledError immediately (without billing) if not exact_adjoint_enabled.
        Otherwise reserve & settle 1.5 solver units via ledger BEFORE solving forward + adjoint.
        """

    @abstractmethod
    def evaluate_coarse(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> CoarseResult:
        """Reserve & settle 0.25 solver units via ledger BEFORE solving coarse proxy."""

    @abstractmethod
    def score_final_oracle(self, state: ModelState) -> EnvScoreBreakdown:
        """Independent post-run oracle grading (fail-closed 0.0 on any invariant violation).
        MUST execute an internal unbilled solve WITHOUT incrementing self._forward_call_count
        (so self.call_counts strictly reflects in-run billed agent/gate/scheduler calls)
        and MUST NEVER be exposed as an agent tool.
        """

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        """Default ReplayEvaluator implementation delegating to evaluate_forward (1.0 SU)."""
        return self.evaluate_forward(
            state, ledger, agent_id=agent_id, branch_id=branch_id, role=role
        ).to_replay_eval()
```

### 3.2 `src/swarmbench/scheduler/sensitivity.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
import numpy as np
from swarmbench.envs.base import EngineeringEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState


class SensitivityTier(StrEnum):
    TIER_1_ADJOINT = "TIER_1_ADJOINT"
    TIER_2_BLACKBOX = "TIER_2_BLACKBOX"


class Tier2Method(StrEnum):
    COARSE_FD = "coarse_fd"
    SOBOL_SCREENING = "sobol_screening"


@dataclass(frozen=True, slots=True)
class SensitivityReport:
    tier: SensitivityTier
    method: str
    branch_norms: dict[str, float]            # Scale-normalized L2 sensitivity norm per branch_id
    branch_normalized_weights: dict[str, float]  # Sums to 1.0 across branches (or uniform if all 0)
    param_gradients: dict[str, float]         # Qualified key -> estimated/exact dJ/dphi
    solver_units_spent: float
    n_evaluations: int


@dataclass(frozen=True, slots=True)
class FDCheckResult:
    passed: bool
    max_rel_error: float
    worst_key: str
    step_sizes: tuple[float, ...]
    per_step_max_rel_errors: dict[float, float]
    per_key_rel_errors: dict[str, float]


class SensitivityEngine:
    """Computes scale-normalized per-branch sensitivities under Tier 1 or Tier 2."""

    def __init__(
        self,
        *,
        tier: SensitivityTier,
        tier2_method: Tier2Method = Tier2Method.COARSE_FD,
        fd_rel_step: float = 1e-5,
        sobol_n_trajectories: int = 2,
        max_budget_fraction: float = 0.15,
        full_per_param_fd: bool = False,
        seed: int = 0,
    ) -> None: ...

    def compute(
        self,
        env: EngineeringEnv,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str = "sensitivity_engine",
        branch_id: str = "global",
    ) -> SensitivityReport:
        """
        - TIER_1_ADJOINT: calls env.evaluate_adjoint (1.5 SU). For each branch b,
          computes scale-normalized L2 norm:
            g_b = sqrt(sum_{k in b} ((hi_k - lo_k) * dJ/dphi_k)^2) / sqrt(|b|)
          so parameters with different physical units are comparable!
        - TIER_2_BLACKBOX: NEVER calls env.evaluate_adjoint! Caps screening spend per
          compute() call to max_su = max_budget_fraction * ledger.snapshot().remaining_solver_units
          (default <= 15% of remaining SU so Tier-2 screening never cannibalizes worker solver budget!):
          * COARSE_FD: evaluates coarse proxy along deterministic scale-normalized branch
            subspace probe directions within max_su (1 baseline + orthogonal directional probes
            per branch, ~2.25-4.5 SU total), running full per-parameter central FD ONLY when
            full_per_param_fd=True (or remaining budget within max_su covers 2 * n_vars * 0.25 SU),
            each eval billed 0.25 SU via env.evaluate_coarse! Respects parameter bounds.
          * SOBOL_SCREENING: generates deterministic low-discrepancy base points via
            scipy.stats.qmc.Sobol(d=n_branches, scramble=True, seed=self.seed) and
            computes Morris/Sobol elementary effects per branch via env.evaluate_coarse
            (0.25 SU per eval, strictly billed to ledger).
        - If BudgetExhaustedError occurs mid-screening: stops cleanly without overdraft,
          returning partial estimates computed so far (or re-raising if 0 estimates).
        """
        ...


def verify_gradient_central_fd(
    env: EngineeringEnv,
    state: ModelState,
    ledger: BudgetLedger,
    *,
    target: Literal["full_adjoint", "coarse_proxy"] = "full_adjoint",
    analytic_grad: dict[str, float] | None = None,
    step_sizes: tuple[float, float, float] = (1e-5, 1e-6, 1e-7),
    rel_tol: float = 1e-6,
    abs_floor: float = 1e-8,
) -> FDCheckResult:
    """3-step central finite-difference verifier:
    For each parameter/control key k and each h in step_sizes:
      fd_k(h) = (J(phi + h*e_k) - J(phi - h*e_k)) / (2*h)
      rel_err_k(h) = |grad_k - fd_k(h)| / max(|grad_k|, |fd_k(h)|, abs_floor)
    A key passes iff min_{h in step_sizes} rel_err_k(h) < rel_tol AND at least two distinct
    step sizes in step_sizes satisfy rel_err_k(h) < 10.0 * rel_tol (preventing single-step
    cancellation flukes while verifying O(h^2) truncation convergence!).
    """
    ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Tier-1 exact adjoint vs. 3-step central FD | `FIXED` | `< 1e-6` relative error across all continuous parameters/controls |
| Tier-2 coarse central FD vs. proxy exact gradient | `FIXED` | `< 1e-6` relative error on analytic proxy test fixture |
| Tier-2 adjoint isolation | `FIXED` | `0` calls to `evaluate_adjoint` (`env.call_counts["adjoint"] == 0`) |
| Tier-2 billing integrity | `FIXED` | `spent_solver_units == 0.25 * env.call_counts["coarse"]` (exact equality) |
| Tier-2 branch ranking fidelity on coupled fixture | `CALIBRATE` | Spearman rank correlation `>= 0.80` vs. Tier-1 exact branch norms |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_sensitivity.py`)

Build a self-contained **Coupled Nonlinear Analytic Test Fixture** (`CoupledNonlinearTestEnv(EngineeringEnv)` with 4 coupled branches, 8 continuous parameters + 4 controls, nonlinear cross-branch terms $\sum_{a \ne b} c_{ab} \phi_a \sin(\phi_b)$ solved via coupled implicit equilibrium $F(x, \phi) = 0$ to Newton residual $\|F\|_\infty < 10^{-13}$ with exact discrete adjoint $\lambda^T (\partial F / \partial \phi)$ AND a slightly simplified coarse proxy with known analytical gradient!). Pass ALL tests:
1. `test_tier1_adjoint_matches_3step_central_fd_below_1e6`: Runs `verify_gradient_central_fd(..., target="full_adjoint", step_sizes=(1e-5, 1e-6, 1e-7), rel_tol=1e-6)` on `CoupledNonlinearTestEnv`; asserts non-trivial active gradients (`min(|g| for g in grad.values()) > 1e-4`), `result.passed is True`, and `result.max_rel_error < 1e-6`.
2. `test_tier2_coarse_fd_matches_proxy_analytic_gradient_below_1e6`: Runs Tier-2 `COARSE_FD` (`full_per_param_fd=True, max_budget_fraction=1.0`) on the coarse proxy and verifies central FD matches the proxy's analytical gradient to `< 1e-6` relative error across all keys, AND verifies default `max_budget_fraction=0.15` keeps runtime screening spend `<= 15%` of a `60.0`-SU `MEDIUM` cap.
3. `test_tier2_sobol_screening_deterministic_and_ranks_branches`: Runs `SOBOL_SCREENING` twice with same seed (asserts bit-for-bit identical output) and verifies top-2 highest-sensitivity branches match Tier-1 exact ranking (Spearman $\rho \ge 0.80$).
4. `test_tier1_and_tier2_billing_exact_in_budget_ledger`: Asserts Tier 1 bills exactly `1.5` SU (`env.call_counts["adjoint"] == 1`) and Tier 2 bills exactly `0.25 * n_evals` SU (`env.call_counts["coarse"] == n_evals`) with 0 discrepancies.
5. **Negative test — `test_tier2_never_calls_evaluate_adjoint_when_disabled`**: Sets `exact_adjoint_enabled=False`; asserts Tier 1 immediately raises `AdjointDisabledError` at `0.0` SU billed, while Tier 2 (`COARSE_FD` and `SOBOL_SCREENING`) succeeds with `env.call_counts["adjoint"] == 0`!
6. **Negative test — `test_fd_verifier_fails_when_adjoint_sign_or_term_is_corrupted`**: Perturbs one entry of the analytic gradient by `1%` (or flips sign) and asserts `verify_gradient_central_fd` returns `passed=False` naming the exact corrupted `worst_key`!
7. **Negative test — `test_tier2_respects_budget_cap_zero_overdraft`**: Runs Tier 2 (`max_budget_fraction=1.0`) against a tight `BudgetCap(max_usd=1.0, max_solver_units=1.0)` (allowing at most 4 coarse evals); asserts all 4 allowed evaluations executed (`spent_solver_units == 1.0`, `env.call_counts["coarse"] == 4` — non-vacuous cap hit!) with zero overdraft and clean bounded partial return!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_sensitivity.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 06` to `DONE`.
- Commit message format:
  ```text
  feat(scheduler): define EngineeringEnv contract and Tier-1/Tier-2 SensitivityEngine (Task 06)

  Adds domain-agnostic EngineeringEnv ABC, exact adjoint Tier-1 and billed
  black-box Tier-2 (coarse FD and Sobol screening) sensitivity engines, and
  3-step central finite-difference gradient verification (< 1e-6).
  ```
