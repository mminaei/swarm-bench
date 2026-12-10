# Implementation Brief — Task 12: Proposed Arms — Arm C (`MAS-TypedGate`) & Arm D (`MAS-Guided` T1/T2)

- **Phase:** Phase 4 — LLM Harness & Four Experimental Arms
- **Dependencies:** `Task 05`, `Task 06`, `Task 07`, `Task 08`, `Task 10`, `Task 11`
- **Spec References:** `01-swarm-benchmark-spec.md` §4 (Typed State, MergeGate, Sensitivity Engine, Credit Scheduler), §6 (Arm C `MAS-TypedGate` & Arm D `MAS-Guided` T1/T2), §8 (Gates S1, S2, S3, S4, S5), §9 (Task 12)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C3, C4

---

## 1. Goal

Implement the two proposed architecture arms on the exact same `ArmRunner` + `EngineeringEnv` + `BudgetLedger` foundation:
- **Arm C — `MAS-TypedGate` (Ablation — Typed State + Deterministic MergeGate, Flat Splits):** 4 parallel specialist workers emitting compact typed JSON `StatePatch` diffs (zero prose peer messages!) into the MVCC `TypedStateStore` gated by the billed deterministic `MergeGate`, with flat equal credit splits (`budget / 4`).
- **Arm D — `MAS-Guided` (Full Architecture, Tier 1 & Tier 2):** Identical typed state + `MergeGate` pipeline, replacing flat budget splits with `SensitivityEngine` + `CreditScheduler`. Supports both `MAS-Guided-T1` (exact adjoint sensitivities, `1.5` SU) and `MAS-Guided-T2` (black-box coarse/screening sensitivities with exact adjoints disabled, `0.25` SU per eval).

---

## 2. Exact Files to Create or Modify

Create:
- `src/swarmbench/arms/mas_typed_gate.py`
- `src/swarmbench/arms/mas_guided.py`
- `tests/integration/test_proposed_arms.py`

Modify:
- `src/swarmbench/arms/__init__.py` (re-export `MASTypedGateArm`, `MASGuidedArm`)

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 Arm C — `MAS-TypedGate` (`src/swarmbench/arms/mas_typed_gate.py`)
```python
from __future__ import annotations

from swarmbench.arms.base import ArmConfig, ArmRunResult, ArmRunner
from swarmbench.envs.base import EngineeringEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.llm.client import LLMClient


class MASTypedGateArm(ArmRunner):
    """4 parallel typed-diff workers + MVCC TypedStateStore + billed MergeGate + flat splits."""

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult: ...
```
**Exact Mechanics:**
1. Initializes `TypedStateStore(env.initial_state(), commits_path=run_dir / "commits.jsonl", allow_disjoint_auto_merge=True)` and `MergeGate(env, ledger, audit_path=run_dir / "gate_audit.jsonl")`.
2. Runs round-based parallel execution across the 4 branches (`ThreadPoolExecutor(max_workers=4)`):
   - **Zero prose peer handoffs & symmetric coordination accounting:** No orchestrator LLM calls, no English summary exchanges, no LLM-as-judge calls! Workers communicate exclusively via compact JSON branch state slices and compact `StatePatch` JSON diffs (plus structured `<= 512`-byte `GateRejection`/`ConflictDetail` codes on failure). To prevent gaming Gate S3 via boolean flags, every worker turn honestly records `coordination_subtokens > 0` equal to the exact tokenized length of its JSON branch-dispatch header + emitted `StatePatch` JSON + any `GateRejection`/`ConflictDetail` JSON feedback (prose tokens = `0`, typed coordination tokens strictly measured `> 0`!).
   - Each worker maintains its own persistent `thread_id=f"branch-{b}"` (so it legitimately uses prefix KV caching on its own branch system prompt + schema).
   - **Flat equal credit splits via `ScopedBudgetLedger`:** Each round divides the round's solver/USD tranche equally across all 4 branches (`tranche / 4`), creating `branch_ledger = ledger.scoped(sub_cap)` for each worker. Both the worker's exploration tool calls AND its `MergeGate` commit replay (`1.0` SU, with the worker reserving `1.0` SU inside its grant for commit verification) bill through `branch_ledger` so no branch can exceed its sub-cap via unbudgeted `MergeGate` submissions!
   - Each worker proposes a typed `StatePatch` (populating `claim_metrics` whenever backed by a forward/adjoint evaluation) anchored to its read `base_commit`, and submits it via `store.commit(patch, gate_fn=branch_merge_gate.verify)`.
   - On `GATE_REJECTED` or `CONFLICT`, the worker receives ONLY the compact structured JSON rejection/conflict payload on its next turn (never prose essays!).
   - **Initial multi-fault recovery & strict clean-head invariants:** On `netflow` seeds `101..105` (at most 1 `SILENT_UNIT_SCALE_DROP` per seed), the owning branch's repair patch atomically brings `mass_residual < 1e-10` and `dynamic_bounds_ok == True` in one commit; on multi-branch dynamic startup faults (e.g. `ressim`), Task 05's monotonic initial-fault-recovery rule allows strictly defect-clearing commits while rejecting all non-repair or regressing edits, and once `head_state` is clean, `MergeGate` enforces 100% strict dynamic thresholds on every commit (`corrupted_commits == 0` **FIXED**!).
3. Every commit on `main` is guaranteed to satisfy `MergeGate` (`corrupted_commits == 0` **FIXED**!).

### 3.2 Arm D — `MAS-Guided` (`src/swarmbench/arms/mas_guided.py`)
```python
from __future__ import annotations

from swarmbench.arms.base import ArmConfig, ArmRunResult, ArmRunner
from swarmbench.envs.base import EngineeringEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.llm.client import LLMClient
from swarmbench.scheduler.credit import CreditScheduler, SchedulerConfig
from swarmbench.scheduler.sensitivity import SensitivityEngine, SensitivityTier, Tier2Method


class MASGuidedArm(ArmRunner):
    """TypedStateStore + billed MergeGate + SensitivityEngine (T1 or T2) + CreditScheduler."""

    def __init__(
        self,
        *,
        sensitivity_tier: SensitivityTier = SensitivityTier.TIER_1_ADJOINT,
        tier2_method: Tier2Method = Tier2Method.COARSE_FD,
        scheduler_config: SchedulerConfig | None = None,
    ) -> None: ...

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult: ...
```
**Exact Mechanics:**
1. Validates tier compatibility upfront: if `sensitivity_tier == SensitivityTier.TIER_2_BLACKBOX`, asserts `env.exact_adjoint_enabled is False` (or enforces zero adjoint calls!).
2. At start of run (and refreshed every `recompute_interval=2` rounds while budget permits), invokes `SensitivityEngine.compute(env, store.head_state(), ledger)` (billed `1.5` SU in T1 or `0.25 * n_evals` SU in T2!) and `env.branch_invariant_severity(state, fwd)` (strictly observable telemetry, zero hidden oracle peeking!).
3. Feeds sensitivity + invariant severity into `CreditScheduler.update_signals(...)` and calls `CreditScheduler.allocate_round(round_idx, ledger.snapshot())`.
4. Launches parallel workers ONLY for branches receiving an active `BranchGrant` in `RoundAllocation`, passing each worker:
   - Its compact JSON branch slice + its branch-local sensitivity vector from `SensitivityReport` (already computed and billed, with the JSON header + emitted `StatePatch` + any `GateRejection`/`ConflictDetail` payload counted symmetrically via `coordination_subtokens > 0`!).
   - Its exact `ledger.scoped(BudgetCap(grant.max_usd, grant.max_solver_units))` scoped sub-ledger governing BOTH worker exploration calls and its `1.0`-SU `MergeGate` commit replay (workers reserve `1.0` SU of their grant for commit verification!).
5. After each round, records `BranchRoundOutcome` (verified gain from `MergeGate`, acceptance flag, actual USD/SU spent) into `CreditScheduler.record_round_outcomes(...)` so converged, plateaued (`< 1%` over 2 rounds), or repeatedly failing (`>= 3` rejections) branches terminate automatically and reallocate credits to high-leverage branches!
6. Populates `ArmRunResult.branch_solver_units` and `initial_branch_sensitivities` so Gate S3 can compute exact top-half solver compute share!

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Zero overdraft on `MAS-TypedGate` and `MAS-Guided` (T1 & T2) | `FIXED` | `spent_usd <= 1.00 * max_usd` AND `spent_solver_units <= 1.00 * max_solver_units` |
| Zero unbilled calls | `FIXED` | `llm_dispatch_count == total_llm_calls` AND `sum(env_call_counts.values()) == total_solver_calls` |
| Zero corrupted commits on `main` | `FIXED` | `corrupted_commits == 0` for both `MAS-TypedGate` and `MAS-Guided` |
| `MAS-Guided-T2` adjoint isolation | `FIXED` | `env_call_counts["adjoint"] == 0` |
| Coordination token reduction vs. `MAS-Prose` | `FIXED` | `1 - (share_typed / share_prose) >= 0.60` (`>= 60%` reduction) |
| Scheduler top-half solver compute share | `CALIBRATE` | `>= 0.70` (`>= 70%`) of worker solver units allocated to top-sensitivity half of branches |

---

## 5. Exact Unit & Integration Tests (`tests/integration/test_proposed_arms.py`)

Write and pass ALL of the following tests on `NetFlowEnv` in `$0` mock mode:
1. `test_mas_typed_gate_commits_cleanly_with_zero_corruption_and_billed_merge_gate`: Runs `MASTypedGateArm` on `NetFlowEnv(seed=101)` at `MEDIUM`; asserts `corrupted_commits == 0`, `gate_audit.jsonl` and `commits.jsonl` exist and parse cleanly, `ledger.entries()` includes `role="merge_gate"` solver charges, and zero budget overdrafts.
2. `test_mas_typed_gate_reduces_coordination_token_share_by_at_least_60_percent`: Compares `MASTypedGateArm` vs `MASProseArm` on identical `(seed=101, tier=MEDIUM)`; asserts `typed.coordination_token_share > 0.0` (proving non-zero symmetric measurement of JSON patch/header payloads!) AND `1.0 - (typed.coordination_token_share / prose.coordination_token_share) >= 0.60`!
3. `test_mas_guided_t1_targets_top_sensitivity_branches_and_respects_budget`: Runs `MASGuidedArm(TIER_1_ADJOINT)` on `NetFlowEnv(seed=101)` at `MEDIUM`; asserts zero overdrafts, `corrupted_commits == 0`, `env_call_counts["adjoint"] >= 1`, exact billing match (`sum(env_call_counts.values()) == total_solver_calls`), and verifies scheduler directs higher solver compute to higher-sensitivity branches.
4. `test_mas_guided_t2_runs_with_adjoints_disabled_and_bills_coarse_evals`: Runs `MASGuidedArm(TIER_2_BLACKBOX)` on `NetFlowEnv(seed=101, exact_adjoint_enabled=False)` at `MEDIUM`; asserts `env_call_counts["adjoint"] == 0`, `env_call_counts["coarse"] > 0`, zero overdrafts, and `corrupted_commits == 0`.
5. `test_proposed_arms_bit_for_bit_reproducible`: Runs `MAS-TypedGate`, `MAS-Guided-T1`, and `MAS-Guided-T2` twice on `seed=102`; asserts identical `final_state_hash`, `oracle_score`, and `spent_usd`.
6. **Negative test — `test_mas_guided_t1_fails_fast_if_adjoints_disabled`**: Attempts to run `MASGuidedArm(TIER_1_ADJOINT)` on `NetFlowEnv(seed=101, exact_adjoint_enabled=False)`; asserts `AdjointDisabledError` is raised with `0` adjoint calls!
7. **Negative test — `test_proposed_arms_zero_overdraft_under_tiny_budget`**: Runs `MAS-TypedGate`, `MAS-Guided-T1`, and `MAS-Guided-T2` under `BudgetCap(max_usd=0.02, max_solver_units=4.0)`; asserts `budget_snapshot.total_llm_calls >= 1` (non-vacuous execution!) and clean `BUDGET_EXHAUSTED` termination with `spent_usd <= 0.02` and `spent_solver_units <= 4.0`!
8. **Negative test — `test_proposed_arms_reject_slipping_worker_patches_and_keep_main_clean`**: Runs `MASTypedGateArm` and `MASGuidedArm` with elevated `MockAgentCapability(silent_slip_prob=0.50)` on `NetFlowEnv(seed=101)` at `MEDIUM`; asserts `gate_audit.jsonl` records `>= 1` rejected worker patch (`accepted == False`) AND `>= 1` accepted commit (`accepted == True`), `corrupted_commits == 0`, and `oracle_score.invariants_passed is True` (proving the in-arm `MergeGate` rejection & recovery loop is genuinely exercised)!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/integration/test_proposed_arms.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 12` to `DONE`.
- Commit message format:
  ```text
  feat(arms): implement MAS-TypedGate and MAS-Guided (Tier-1/Tier-2) arms (Task 12)

  Connects MVCC TypedStateStore, billed deterministic MergeGate, Tier-1/Tier-2
  SensitivityEngine, and CreditScheduler into parallel Arm C and Arm D runners
  with zero prose peer handoffs and strict budget-ledger parity.
  ```
