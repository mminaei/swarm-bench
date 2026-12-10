# Implementation Brief — Task 05: Deterministic `MergeGate` Engine

- **Phase:** Phase 1 — Typed State & Deterministic Merge Gate
- **Dependencies:** `Task 02`, `Task 04`
- **Spec References:** `01-swarm-benchmark-spec.md` §3 (`gate_audit.jsonl`, zero overdraft), §4.2 (Deterministic Merge Gate), §8 (Gate S2), §9 (Task 05)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C2, C4

---

## 1. Goal

Implement the deterministic, fail-closed `MergeGate` verification engine that gates every `StatePatch` before commit to `main` (and scores proposed states). `MergeGate` runs zero-cost static checks first (`SILENT_PARAM_DROP`, bounds, schema, non-finite), then reserves and bills `1.0` solver unit to `BudgetLedger` before running an independent physics replay to verify mass/energy conservation (`< 1e-4`), dynamic physical bounds, and anti-self-deception (`CLAIM_MISMATCH`), returning compact machine-readable rejection payloads (`<= 512` bytes, zero prose) and auditing every decision to `gate_audit.jsonl`.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/gates/__init__.py`
- `src/swarmbench/gates/models.py`
- `src/swarmbench/gates/protocols.py`
- `src/swarmbench/gates/merge_gate.py`
- `tests/unit/test_merge_gate.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/gates/models.py`
```python
from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


MAX_REJECTION_BYTES: int = 512  # Enforces compact machine-readable codes, never prose essays


class RejectionCode(StrEnum):
    INVARIANT_MASS_BALANCE = "INVARIANT_MASS_BALANCE"
    INVARIANT_ENERGY_BALANCE = "INVARIANT_ENERGY_BALANCE"
    INVARIANT_NON_FINITE = "INVARIANT_NON_FINITE"
    INVARIANT_PHYSICAL_BOUNDS = "INVARIANT_PHYSICAL_BOUNDS"
    SILENT_PARAM_DROP = "SILENT_PARAM_DROP"
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    STALE_BASE_COMMIT = "STALE_BASE_COMMIT"
    CONFLICT_KEY_OVERLAP = "CONFLICT_KEY_OVERLAP"
    CLAIM_MISMATCH = "CLAIM_MISMATCH"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class GateRejection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: RejectionCode
    field: str
    expected: str | float
    actual: str | float
    magnitude: float

    def compact_json(self) -> str:
        """Canonical JSON guaranteed <= MAX_REJECTION_BYTES bytes."""
        ...


class GateDecision(BaseModel):
    """Satisfies Task 04's GateCallbackResult protocol."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool
    patch_id: str
    branch_id: str
    agent_id: str
    candidate_state_hash: str
    replay_hash: str | None = None
    verified_metrics: dict[str, float] = Field(default_factory=dict)
    rejections: tuple[GateRejection, ...] = ()
    solver_units_billed: float = 0.0
    timestamp_utc: str

    @property
    def rejection_payload(self) -> dict[str, Any] | None:
        if self.accepted:
            return None
        return {
            "patch_id": self.patch_id,
            "rejections": [r.model_dump(mode="json") for r in self.rejections],
        }

    def to_audit_json_line(self) -> str: ...
```

### 3.2 `src/swarmbench/gates/protocols.py`
Minimal domain-agnostic evaluator protocol (implemented cleanly by `EngineeringEnv` in Task 06 and concrete envs in Tasks 08–09, and mocked via a deterministic synthetic physics evaluator in Task 05 unit tests):
```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState


@dataclass(frozen=True, slots=True)
class ReplayEvalOutput:
    metrics: dict[str, float]              # e.g. {"calibration_misfit": ..., "operating_objective": ...}
    mass_residual: float
    energy_residual: float | None          # None if isothermal / single-physics
    all_finite: bool
    dynamic_bounds_ok: bool
    dynamic_bound_violations: tuple[str, ...]
    active_node_count: int
    expected_node_count: int
    saturation_sum_error: float = 0.0      # Max |sum(S_p) - 1.0| across active cells (0.0 if N/A)


class ReplayEvaluator(Protocol):
    def static_bounds(self) -> dict[str, tuple[float, float]]:
        """Map qualified key ('params.k', 'controls.k') -> (low, high) inclusive bounds."""
        ...

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        """Reserve 1.0 solver unit from ledger BEFORE solving, run independent forward
        evaluation of state (ignoring any cached/claimed metrics), settle solver reservation,
        and return ReplayEvalOutput.
        """
        ...
```

### 3.3 `src/swarmbench/gates/merge_gate.py`
```python
from __future__ import annotations

from pathlib import Path
from swarmbench.config import CONSERVATION_RESIDUAL_TOL
from swarmbench.gates.models import GateDecision, GateRejection
from swarmbench.gates.protocols import ReplayEvaluator
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState, StatePatch


DEFAULT_CLAIM_REL_TOL: float = 1e-4
DEFAULT_CLAIM_ABS_TOL: float = 1e-6
SATURATION_SUM_TOL: float = 1e-6


class MergeGate:
    """Deterministic physical & anti-self-deception verification gate."""

    def __init__(
        self,
        evaluator: ReplayEvaluator,
        ledger: BudgetLedger,
        *,
        audit_path: Path | None = None,
        conservation_tol: float = CONSERVATION_RESIDUAL_TOL,
        claim_rel_tol: float = DEFAULT_CLAIM_REL_TOL,
        claim_abs_tol: float = DEFAULT_CLAIM_ABS_TOL,
        require_claim_metrics: bool = False,
    ) -> None: ...

    def check_static(
        self,
        candidate_state: ModelState,
        base_state: ModelState,
    ) -> tuple[GateRejection, ...]:
        """Zero-cost deterministic static invariant checks:
        1. SILENT_PARAM_DROP: every key in base_state.required_keys MUST exist in
           candidate_state (and not be None / empty string).
        2. INVARIANT_PHYSICAL_BOUNDS: every key in evaluator.static_bounds() present in
           candidate_state MUST satisfy low <= val <= high; all conductances/permeabilities > 0.
        3. INVARIANT_NON_FINITE: double-check all numeric params/controls are math.isfinite.
        """
        ...

    def verify(
        self,
        candidate_state: ModelState,
        patch: StatePatch,
        base_state: ModelState,
        head_state: ModelState,
        is_auto_merge: bool,
    ) -> GateDecision:
        """Full deterministic verification pipeline (matches Task 04's GateFn signature):
        Step 1 — Static invariants (0.0 solver units):
          - If any static violation -> reject immediately (do NOT spend solver units!).
        Step 2 — Stale claimed_state_hash guard:
          - Compute pure_patched = apply_patch_pure(base_state, patch).
          - If patch.claimed_state_hash is not None and
            patch.claimed_state_hash != pure_patched.state_hash():
            reject with STALE_BASE_COMMIT / CLAIM_MISMATCH (stale-cache contamination!).
        Step 3 — Independent dynamic replay (billed 1.0 SU via evaluator.evaluate_for_gate,
          passing agent_id='merge_gate', branch_id=patch.branch_id, role='merge_gate'):
          - Wrap call to catch BudgetExhaustedError -> fail-closed reject with
            RejectionCode.BUDGET_EXHAUSTED (NEVER approve when unable to verify!).
          - Check dynamic invariants:
            * Always strictly require: all_finite == True (else INVARIANT_NON_FINITE),
              active_node_count == expected_node_count (else INVARIANT_PHYSICAL_BOUNDS),
              saturation_sum_error <= SATURATION_SUM_TOL (else INVARIANT_PHYSICAL_BOUNDS).
            * Clean-head strictness (default when head_state already satisfies dynamic
              conservation & bounds): require mass_residual < conservation_tol (else
              INVARIANT_MASS_BALANCE), energy_residual is None or energy_residual < conservation_tol
              (else INVARIANT_ENERGY_BALANCE), and dynamic_bounds_ok == True (else
              INVARIANT_PHYSICAL_BOUNDS) — zero regressions ever permitted!
            * Initial multi-fault recovery rule (ONLY when head_state itself still violates
              dynamic conservation or dynamic_bounds_ok from multi-branch initial faults):
              evaluate head_state (cached by head_state.state_hash() or billed once) and accept
              candidate ONLY IF it introduces zero new dynamic_bound_violations, worsens neither
              mass_residual nor energy_residual (cand_res <= head_res + 1e-12, never pushing a
              passing < conservation_tol residual >= conservation_tol), AND strictly clears >= 1
              active dynamic_bound_violation or reduces an above-tolerance residual by >= 50%
              (or < conservation_tol). Non-repair edits on a broken head remain rejected!
        Step 4 — Anti-self-deception check (CLAIM_MISMATCH):
          - If self.require_claim_metrics and not patch.claim_metrics:
            reject immediately with CLAIM_MISMATCH (prevents bypassing anti-lie checks with {}).
          - Fast-forward (not is_auto_merge): compare every key in patch.claim_metrics
            against replay_output.metrics; if key missing OR
            |claimed - actual| > max(claim_rel_tol * abs(actual), claim_abs_tol)
            -> reject with CLAIM_MISMATCH (exact metric name, expected=actual, actual=claimed,
            magnitude=|claimed - actual|).
          - Auto-merge (is_auto_merge == True): if patch.claim_metrics is non-empty,
            independently replay pure_patched (billed 1.0 SU via ledger; fail-closed on
            BudgetExhaustedError) and verify patch.claim_metrics against pure_patched's
            replay so a lying worker CANNOT hide fabricated claims behind an auto-merge!
            Commit verified_metrics from candidate_state's (merged) replay!
        Step 5 — Compute independent replay_hash = sha256(candidate_state.state_hash() +
          canonical_json(verified_metrics)), append audit entry to gate_audit.jsonl,
          and return GateDecision.
        """
        ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Global mass conservation residual | `FIXED` | `< 1e-4` |
| Global energy conservation residual | `FIXED` | `< 1e-4` (when thermal residual is present) |
| Saturation sum-to-one error | `FIXED` | `<= 1e-6` |
| Anti-lie claim tolerance (`CLAIM_MISMATCH`) | `FIXED` | `|claimed - replayed| <= max(1e-4 * |replayed|, 1e-6)` |
| Rejection payload size | `FIXED` | `<= 512` bytes per `GateRejection` (zero prose) |
| Dynamic replay billing | `FIXED` | `1.0` solver unit per independent replay billed to `BudgetLedger` (`role="merge_gate"`) |
| Static rejection billing | `FIXED` | `0.0` solver units (rejected before calling evaluator) |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_merge_gate.py`)

Create a small deterministic `SyntheticPhysicsEvaluator` fixture in the test file (satisfies `ReplayEvaluator`, bills `1.0` solver unit via `ledger.reserve_solver`/`settle_solver`, supports injecting mass/energy residual violations, NaNs, or dynamic bound failures) and pass ALL of the following tests:
1. `test_valid_patch_accepted_audited_and_billed`: Commits a valid patch through `TypedStateStore.commit(patch, gate_fn=gate.verify)`; asserts `COMMITTED`, `replay_hash` non-empty, `ledger.snapshot().spent_solver_units == 1.0`, and `gate_audit.jsonl` records `accepted=True`.
2. `test_disjoint_auto_merge_verifies_claims_and_commits_merged_metrics`: Two disjoint workers commit concurrently; verifies auto-merge checks worker 2's claims on `base + patch_2` AND verifies physical invariants on `merged_state`, storing merged verified metrics.
3. `test_rejection_payload_is_compact_json_under_512_bytes`: Checks every rejection code serialized via `compact_json()` is `<= 512` bytes and contains no multi-sentence prose.
4. **Negative test — `test_rejects_silent_param_drop_at_zero_solver_cost`**: Patch deletes a key listed in `base_state.required_keys`; asserts `GATE_REJECTED` with `RejectionCode.SILENT_PARAM_DROP`, `field` naming the dropped key, `main` unchanged, AND `spent_solver_units == 0.0`!
5. **Negative test — `test_rejects_physical_bounds_and_saturation_sum_violations`**: Tests negative conductance/permeability (`INVARIANT_PHYSICAL_BOUNDS` at `0.0` SU) and dynamic saturation sum error `1e-3 > 1e-6` (`INVARIANT_PHYSICAL_BOUNDS`).
6. **Negative test — `test_rejects_mass_and_energy_conservation_violations`**: Injects `mass_residual = 1.5e-4` (above `1e-4`) and separately `energy_residual = 2e-4`; asserts `INVARIANT_MASS_BALANCE` and `INVARIANT_ENERGY_BALANCE` reject with exact offending magnitude and `main` unchanged!
7. **Negative test — `test_rejects_lying_agent_claim_mismatch`**: Agent submits a physically valid patch whose `claim_metrics` inflates `operating_objective` by `+5%` over independent replay (plus tests empty `claim_metrics={}` when `require_claim_metrics=True` and unknown metric keys); asserts `GATE_REJECTED` with `RejectionCode.CLAIM_MISMATCH` and exact `magnitude`!
8. **Negative test — `test_rejects_stale_cache_claimed_state_hash`**: Agent submits a patch with `claimed_state_hash` copied from an earlier commit (simulating stale cache bleed); asserts `GATE_REJECTED` with `CLAIM_MISMATCH` / `STALE_BASE_COMMIT`!
9. **Negative test — `test_fail_closed_when_budget_exhausted_during_replay`**: Exhausts `BudgetLedger.max_solver_units` before calling `MergeGate.verify`; asserts `GATE_REJECTED` with `RejectionCode.BUDGET_EXHAUSTED` and `main` unchanged (proves gate NEVER approves without verification)!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_merge_gate.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 05` to `DONE`.
- Commit message format:
  ```text
  feat(gates): implement deterministic MergeGate with billed replay and anti-lie checks (Task 05)

  Enforces static required-key/bounds checks at zero solver cost and dynamic
  mass/energy conservation plus independent-replay CLAIM_MISMATCH checks billed
  honestly to BudgetLedger, logging compact structured decisions to gate_audit.jsonl.
  ```
