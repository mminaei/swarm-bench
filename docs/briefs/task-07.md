# Implementation Brief — Task 07: Sensitivity-Guided `CreditScheduler`

- **Phase:** Phase 2 — Sensitivity Engine & Credit Scheduler
- **Dependencies:** `Task 02`, `Task 06`
- **Spec References:** `01-swarm-benchmark-spec.md` §4.3 (Credit Allocation Policy), §6 (Arm D `MAS-Guided`), §8 (Gate S3: `>= 70%` solver compute units to top-sensitivity half of branches), §9 (Task 07)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C4

---

## 1. Goal

Implement the deterministic `CreditScheduler` that allocates remaining token (USD) and solver-unit credits across parallel swarm branches by **marginal expected improvement per credit**, dynamically concentrating compute on the highest-sensitivity / highest-invariant-severity branches while cleanly terminating branches that converge, plateau (`< 1%` gain over 2 consecutive rounds), or repeatedly fail `MergeGate`. The scheduler uses pure deterministic arithmetic (zero LLM calls, zero solver calls, zero overdraft).

---

## 2. Exact Files to Create or Modify

Create:
- `src/swarmbench/scheduler/credit.py`
- `tests/unit/test_credit_scheduler.py`

Modify:
- `src/swarmbench/scheduler/__init__.py` (re-export `CreditScheduler`, `SchedulerConfig`, `BranchStatus`, `BranchLedgerState`, `RoundAllocation`, `BranchGrant`)

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/scheduler/credit.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from swarmbench.ledger.budget import BudgetSnapshot
from swarmbench.scheduler.sensitivity import SensitivityReport


class BranchStatus(StrEnum):
    ACTIVE = "ACTIVE"
    CONVERGED = "CONVERGED"
    PLATEAUED = "PLATEAUED"
    TERMINATED_VIOLATIONS = "TERMINATED_VIOLATIONS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    sensitivity_weight: float = 0.70          # w_g
    invariant_weight: float = 0.30            # w_inv
    diminishing_decay: float = 0.85           # gamma in (0, 1] applied per round allocated
    sharpening_beta: float = 1.75             # Priority sharpening exponent (> 1 focuses compute)
    min_cost_floor: float = 0.25              # Avoids division-by-zero on round 0
    convergence_norm_tol: float = 1e-3        # Normalized sensitivity below this + 0 invariant -> CONVERGED
    plateau_rel_gain_tol: float = 0.01        # < 1% gain over plateau_patience consecutive rounds -> PLATEAUED
    plateau_patience: int = 2
    max_consecutive_rejections: int = 3       # >= 3 consecutive MergeGate failures -> TERMINATED_VIOLATIONS
    round_budget_fraction: float = 0.35       # Max fraction of remaining budget committed per round
    min_branch_solver_grant: float = 2.0      # >= 1 exploration solve + 1.0 SU MergeGate commit verification
    min_branch_usd_grant: float = 0.005


@dataclass(slots=True)
class BranchLedgerState:
    branch_id: str
    status: BranchStatus = BranchStatus.ACTIVE
    sensitivity_norm: float = 0.0
    normalized_sensitivity: float = 0.0
    invariant_severity: float = 0.0
    rounds_allocated: int = 0
    recent_rel_gains: list[float] = field(default_factory=list)
    consecutive_gate_rejections: int = 0
    total_usd_spent: float = 0.0
    total_solver_units_spent: float = 0.0
    last_priority_score: float = 0.0


@dataclass(frozen=True, slots=True)
class BranchGrant:
    branch_id: str
    max_usd: float
    max_solver_units: float
    priority_score: float
    share: float                              # Fraction of round allocation in [0, 1]


@dataclass(frozen=True, slots=True)
class RoundAllocation:
    round_index: int
    grants: tuple[BranchGrant, ...]           # Only ACTIVE branches receiving viable grants
    terminated_branches: dict[str, BranchStatus]
    total_usd_granted: float
    total_solver_units_granted: float


@dataclass(frozen=True, slots=True)
class BranchRoundOutcome:
    branch_id: str
    rel_objective_gain: float                 # (J_after - J_before) / max(|J_before|, 1.0)
    gate_accepted: bool
    usd_spent: float
    solver_units_spent: float


class CreditScheduler:
    """Deterministic marginal-gain-per-credit branch scheduler."""

    def __init__(
        self,
        branch_ids: tuple[str, ...],
        config: SchedulerConfig | None = None,
    ) -> None: ...

    def update_signals(
        self,
        sensitivity: SensitivityReport,
        invariant_severity: dict[str, float],
    ) -> None:
        """Update per-branch sensitivity norms and unresolved invariant severities,
        and mark branches CONVERGED if normalized_sensitivity < convergence_norm_tol
        and invariant_severity == 0.0.
        """
        ...

    def record_round_outcomes(self, outcomes: tuple[BranchRoundOutcome, ...]) -> None:
        """Update per-branch realized spend, recent_rel_gains, and consecutive rejections.
        Applies termination rules:
        - consecutive_gate_rejections >= max_consecutive_rejections -> TERMINATED_VIOLATIONS
        - len(recent_rel_gains) >= plateau_patience and
          all(g < plateau_rel_gain_tol for g in recent_rel_gains[-plateau_patience:])
          and invariant_severity == 0.0 -> PLATEAUED
        (Note: do NOT prematurely plateau a branch that still has unresolved hard defects!)
        """
        ...

    def allocate_round(
        self,
        round_index: int,
        snapshot: BudgetSnapshot,
        *,
        reserve_usd_for_overhead: float = 0.0,
        reserve_solver_for_sensitivity: float = 0.0,
    ) -> RoundAllocation:
        """Compute next round's branch grants strictly within available budget:
        1. avail_usd = max(0.0, snapshot.remaining_usd - reserve_usd_for_overhead)
           avail_su  = max(0.0, snapshot.remaining_solver_units - reserve_solver_for_sensitivity)
        2. Round tranche = (avail_usd * tranche_frac, avail_su * tranche_frac),
           using tranche_frac = 1.0 on final tight tranche when remaining <= 2 * min_grant.
        3. For each ACTIVE branch b:
             avg_cost = max(b.total_solver_units_spent / max(b.rounds_allocated, 1), min_cost_floor)
             numerator = (w_g * b.normalized_sensitivity + w_inv * norm_inv_b) * (gamma ** b.rounds_allocated)
             priority_b = numerator / avg_cost
        4. Convert priorities via sharpened weights w_b = (priority_b ** beta) / sum_k(priority_k ** beta).
        5. Quantize solver grants in multiples of 0.25 SU (matching coarse unit granularity)
           and drop branches whose grant falls below effective_min_su = min(min_branch_solver_grant,
           1.25 if avail_su >= 1.25 else 1.0) or min_branch_usd_grant (ensuring every granted branch
           can afford exploration PLUS 1.0 SU MergeGate commit verification within its ScopedBudgetLedger!),
           redistributing to the highest-priority ACTIVE branch so sum(grants) NEVER exceeds
           (avail_usd, avail_su) — zero overdraft!
        """
        ...

    def active_branches(self) -> tuple[str, ...]: ...
    def states(self) -> dict[str, BranchLedgerState]: ...
    def top_half_solver_share(self, initial_sensitivity: SensitivityReport) -> float:
        """Return fraction of branch-attributed total_solver_units_spent (excluding
        global sensitivity calls with branch_id == 'global') allocated to the top
        ceil(N/2) branches ranked by initial_sensitivity.branch_norms (used by Gate S3).
        """
        ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Allocation sum vs. remaining budget | `FIXED` | `total_usd_granted <= snapshot.remaining_usd` AND `total_solver_units_granted <= snapshot.remaining_solver_units` |
| Plateau termination rule | `FIXED` | Terminates to `PLATEAUED` after exactly `2` consecutive rounds with `rel_gain < 0.01` (when `invariant_severity == 0.0`) |
| Violation termination rule | `FIXED` | Terminates to `TERMINATED_VIOLATIONS` after `3` consecutive `MergeGate` rejections |
| Scheduler determinism | `FIXED` | Identical inputs produce bit-for-bit identical `RoundAllocation` |
| Top-sensitivity half compute share (skewed sensitivities) | `CALIBRATE` | `>= 0.70` (`>= 70%`) of solver units go to the top-2 branches when sensitivities follow a realistic skewed distribution (e.g. `[0.55, 0.30, 0.10, 0.05]`) |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_credit_scheduler.py`)

Write and pass ALL of the following tests:
1. `test_skewed_sensitivity_allocates_at_least_70_percent_to_top_half`: Feeds 4 branches with sensitivity norms `[10.0, 6.0, 1.5, 0.8]` over 4 simulated rounds; asserts `top_half_solver_share >= 0.70`.
2. `test_invariant_severity_boosts_branch_with_unresolved_defect`: Branch 2 has moderate sensitivity (`1.0`) but high unresolved invariant severity (`1.0`), while Branch 0 has sensitivity `2.0` and severity `0.0`; verifies Branch 2 receives elevated priority and is NOT prematurely plateaued until severity clears.
3. `test_diminishing_returns_decay_shifts_budget_after_repeated_rounds`: Allocates to Branch 0 repeatedly while Branch 1 stays fresh; verifies diminishing decay `gamma ** rounds_allocated` shifts marginal priority toward Branch 1.
4. `test_plateau_termination_after_two_low_gain_rounds`: Records gains `[0.008, 0.004]` (both `< 1%`) on `branch-0` with `invariant_severity == 0.0`; asserts status transitions to `PLATEAUED` and `branch-0` receives `0` grants on the next round.
5. `test_convergence_termination_when_sensitivity_below_tolerance`: Sets `branch-1` normalized sensitivity `< 1e-3` and `invariant_severity == 0.0`; asserts status transitions to `CONVERGED`.
6. **Negative test — `test_repeated_merge_gate_violations_terminates_rogue_branch`**: Records 3 consecutive `gate_accepted=False` outcomes on `branch-3`; asserts `branch-3` transitions to `TERMINATED_VIOLATIONS` and receives zero further credits (releasing its budget share to healthy branches!).
7. **Negative test — `test_allocations_never_exceed_remaining_budget_even_near_zero`**: Sweeps `remaining_usd` from `0.50` down to `0.001` and `remaining_solver_units` from `20.0` down to `0.5` across 20 steps; asserts EVERY round strictly satisfies `total_usd_granted <= remaining_usd` and `total_solver_units_granted <= remaining_solver_units`, returning empty `grants=()` when below minimum viable grant (never negative, never NaN, never overdraft!).

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_credit_scheduler.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 07` to `DONE`.
- Commit message format:
  ```text
  feat(scheduler): implement sensitivity-guided CreditScheduler with branch lifecycle (Task 07)

  Adds deterministic marginal-gain-per-credit allocation combining sensitivity
  norms, invariant severity, and diminishing returns, with convergence, plateau,
  and repeated-violation termination and zero-overdraft budget bounds.
  ```
