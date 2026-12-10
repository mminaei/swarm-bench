# Implementation Brief — Task 04: MVCC `TypedStateStore`, `StatePatch`, Conflict Detection, `revert()`, and `bisect()`

- **Phase:** Phase 1 — Typed State & Deterministic Merge Gate
- **Dependencies:** `Task 01`
- **Spec References:** `01-swarm-benchmark-spec.md` §3 (`commits.jsonl`), §4.1 (Typed Shared-State Plane), §8 (Gate S2), §9 (Task 04)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C2

---

## 1. Goal

Implement the typed, immutable, MVCC shared-state plane replacing prose handoffs and mutable shared files: canonical Pydantic `ModelState` with SHA-256 content hashes, compact JSON `StatePatch` diffs (forbidding prose), thread-safe optimistic-concurrency commit engine (`CONFLICT_KEY_OVERLAP` with structured diff payloads, disjoint auto-merge gated by an external gate callback), append-only commit DAG persisted to `commits.jsonl`, instant `revert()`, and deterministic $O(\log N)$ `bisect()`.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/state/__init__.py`
- `src/swarmbench/state/models.py`
- `src/swarmbench/state/diff.py`
- `src/swarmbench/state/store.py`
- `src/swarmbench/state/mutable.py`
- `tests/unit/test_state_store.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/state/models.py`
Use Pydantic v2 (`ConfigDict(frozen=True, extra="forbid")`) so unknown/prose fields are rejected at parse time:
```python
from __future__ import annotations

from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


MAX_METADATA_STR_LEN: int = 128  # Prevents smuggling prose paragraphs into metadata


class ModelState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    env_name: str
    seed: int
    params: dict[str, float] = Field(default_factory=dict)
    controls: dict[str, float] = Field(default_factory=dict)
    discrete: dict[str, int | str | bool] = Field(default_factory=dict)
    required_keys: tuple[str, ...] = ()  # Qualified keys e.g. "params.g_00", "discrete.unit_scale"
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("params", "controls")
    @classmethod
    def _validate_finite_floats(cls, v: dict[str, float]) -> dict[str, float]:
        # Reject NaN or +/-Inf immediately; return sorted-key dict copy
        ...

    @field_validator("metadata")
    @classmethod
    def _reject_prose_metadata(
        cls, v: dict[str, str | int | float | bool]
    ) -> dict[str, str | int | float | bool]:
        # Reject any str value longer than MAX_METADATA_STR_LEN or containing newlines
        ...

    def canonical_json(self) -> str:
        """Deterministic JSON string (sort_keys=True, separators=(',', ':'), allow_nan=False)."""
        ...

    def state_hash(self) -> str:
        """SHA-256 hex digest of canonical_json()."""
        ...


class PatchOpKind(StrEnum):
    SET_PARAM = "set_param"
    SET_CONTROL = "set_control"
    SET_DISCRETE = "set_discrete"
    DELETE_KEY = "delete_key"


class PatchOp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    op: PatchOpKind
    key: str
    value: float | int | str | bool | None = None
    expected_old_value: float | int | str | bool | None = None

    def qualified_key(self) -> str:
        """Return canonical '<section>.<key>' identifier (e.g. 'params.g_00').
        For SET_PARAM/SET_CONTROL/SET_DISCRETE prepends 'params.'/'controls.'/'discrete.'
        (rejecting keys that already contain '.'). For DELETE_KEY requires self.key to
        already be qualified ('params.<k>', 'controls.<k>', or 'discrete.<k>').
        """
        ...


class StatePatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    base_commit: str
    branch_id: str
    agent_id: str
    ops: tuple[PatchOp, ...] = Field(min_length=1)
    claim_metrics: dict[str, float] = Field(default_factory=dict)
    claimed_state_hash: str | None = None

    @field_validator("ops")
    @classmethod
    def _reject_duplicate_op_keys(cls, v: tuple[PatchOp, ...]) -> tuple[PatchOp, ...]:
        # Reject intra-patch duplicate or contradictory ops targeting the same qualified_key()
        ...

    @field_validator("claim_metrics")
    @classmethod
    def _validate_finite_claims(cls, v: dict[str, float]) -> dict[str, float]: ...


class ConflictDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: Literal["CONFLICT_KEY_OVERLAP", "STALE_BASE_COMMIT", "CAS_MISMATCH"]
    base_commit: str
    head_commit: str
    conflicting_keys: tuple[str, ...]
    base_values: dict[str, float | int | str | bool | None]
    main_values: dict[str, float | int | str | bool | None]
    proposed_values: dict[str, float | int | str | bool | None]


class CommitRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit_id: str
    parent_ids: tuple[str, ...]
    branch_id: str
    agent_id: str
    state_hash: str
    patch_id: str | None
    touched_keys: tuple[str, ...] = ()
    is_auto_merge: bool = False
    is_revert: bool = False
    reverted_to_commit: str | None = None
    verified_metrics: dict[str, float] = Field(default_factory=dict)
    timestamp_utc: str

    def to_json_line(self) -> str: ...
```

### 3.2 `src/swarmbench/state/diff.py`
Pure, non-mutating patch application and key-set diff helpers:
```python
from __future__ import annotations

from swarmbench.state.models import ModelState, PatchOp, StatePatch


class PatchApplicationError(ValueError):
    """Raised when a patch op is malformed (e.g. non-float for set_param or CAS mismatch)."""


def apply_patch_pure(base_state: ModelState, patch: StatePatch) -> ModelState:
    """Return a NEW ModelState with patch.ops applied; NEVER mutates base_state.
    Note: DELETE_KEY removes a key from the specified section (qualified '<section>.<key>');
    whether deleting a required key is permitted is enforced by MergeGate (SILENT_PARAM_DROP),
    so StatePatch can construct both legal and adversarial silent-drop candidates for testing!
    """
    ...


def touched_keys_between(ancestor: ModelState, descendant: ModelState) -> frozenset[str]:
    """Return all qualified keys ('params.k', 'controls.k', 'discrete.k') whose value
    was added, deleted, or modified between ancestor and descendant.
    """
    ...


def patch_touched_keys(patch: StatePatch) -> frozenset[str]:
    """Return all qualified keys touched by patch.ops."""
    ...


def get_qualified_value(state: ModelState, qualified_key: str) -> float | int | str | bool | None: ...
```

### 3.3 `src/swarmbench/state/store.py`
```python
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from swarmbench.state.models import CommitRecord, ConflictDetail, ModelState, StatePatch


class GateCallbackResult(Protocol):
    @property
    def accepted(self) -> bool: ...
    @property
    def verified_metrics(self) -> dict[str, float]: ...
    @property
    def rejection_payload(self) -> dict[str, Any] | None: ...


# Callback signature accepted by TypedStateStore.commit():
# (candidate_state, patch, base_state, head_state, is_auto_merge) -> GateCallbackResult
GateFn = Callable[[ModelState, StatePatch, ModelState, ModelState, bool], GateCallbackResult]


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    status: Literal["COMMITTED", "CONFLICT", "GATE_REJECTED", "STALE_BASE"]
    commit: CommitRecord | None = None
    conflict: ConflictDetail | None = None
    gate_rejection: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class BisectResult:
    first_bad_commit_id: str
    last_good_commit_id: str
    evaluations_performed: int
    checked_commits: tuple[str, ...]


class TypedStateStore:
    """Thread-safe MVCC commit DAG with optimistic concurrency control."""

    def __init__(
        self,
        initial_state: ModelState,
        *,
        commits_path: Path | None = None,
        allow_disjoint_auto_merge: bool = True,
        max_base_staleness: int | None = None,
    ) -> None: ...

    def head(self, branch: str = "main") -> CommitRecord: ...
    def head_state(self, branch: str = "main") -> ModelState: ...
    def get_commit(self, commit_id: str) -> CommitRecord: ...
    def get_state(self, commit_id: str) -> ModelState: ...
    def history(self, branch: str = "main") -> tuple[CommitRecord, ...]:
        """Return first-parent linear history from root to current head."""
        ...

    def commit(
        self,
        patch: StatePatch,
        *,
        gate_fn: GateFn | None = None,
        target_branch: str = "main",
    ) -> CommitOutcome:
        """Optimistic-concurrency commit under threading.RLock:
        1. Verify patch.base_commit exists in DAG and is an ancestor of current head
           (if unknown, non-ancestor of head, distance > max_base_staleness, OR an
           intervening is_revert=True commit along base_commit -> ... -> head rolled back
           to an ancestor of patch.base_commit -> return STALE_BASE with ConflictDetail(
           code='STALE_BASE_COMMIT', ...)).
        2. Fast-forward case (patch.base_commit == head.commit_id):
           - Apply candidate = apply_patch_pure(head_state, patch); if expected_old_value
             fails CAS check -> return CONFLICT with ConflictDetail(code='CAS_MISMATCH', ...).
           - is_auto_merge = False.
        3. Concurrent advancement case (patch.base_commit != head.commit_id):
           - Compute main_keys as the union of CommitRecord.touched_keys across all commits
             along the path (patch.base_commit -> ... -> head] unioned with
             touched_keys_between(base_state, head_state) (preventing ABA conflict blindness!),
             and p_keys = patch_touched_keys(patch).
           - If main_keys & p_keys is non-empty -> return CONFLICT with ConflictDetail(
             code='CONFLICT_KEY_OVERLAP', conflicting_keys=sorted(overlap), ...).
           - If not allow_disjoint_auto_merge -> return STALE_BASE.
           - Re-apply patch onto head_state (pure, returning CONFLICT with code='CAS_MISMATCH'
             if expected_old_value fails); is_auto_merge = True.
        4. If gate_fn is provided: call gate_fn(candidate, patch, base_state, head_state, is_auto_merge).
           - If not result.accepted -> do NOT advance head; return GATE_REJECTED.
        5. Create immutable CommitRecord (recording touched_keys=tuple(sorted(patch_touched_keys(patch))),
           parent_ids=(head.commit_id,) or (head.commit_id, patch.base_commit) on auto-merge),
           store state, advance head, append canonical line to commits.jsonl, return COMMITTED.
        """
        ...

    def revert(
        self,
        target_commit_id: str,
        *,
        agent_id: str = "system",
        target_branch: str = "main",
    ) -> CommitRecord:
        """Append a new revert commit restoring exact state of target_commit_id (immutable DAG)."""
        ...

    def bisect(
        self,
        invariant_fn: Callable[[ModelState], bool],
        good_commit_id: str,
        bad_commit_id: str,
    ) -> BisectResult:
        """Deterministic binary search along first-parent chain [good .. bad].
        Asserts invariant_fn(good) is True and invariant_fn(bad) is False (else ValueError).
        Finds exact first commit where invariant_fn turns False in <= ceil(log2(N)) + 2 evals.
        """
        ...
```

### 3.4 `src/swarmbench/state/mutable.py`
Shared unguarded baseline container reused identically by `ChaosSuite` (Task 09) and `MASProseArm` (Task 11) so Gate S2 exercises the exact mutable-workspace primitive used by `MAS-Prose`:
```python
from __future__ import annotations

from swarmbench.state.models import ModelState, PatchOp


class MutableWorkspace:
    """Lock-free / last-write-wins mutable shared state baseline (no MVCC, no MergeGate)."""

    def __init__(self, initial_state: ModelState) -> None: ...
    def read(self) -> ModelState: ...
    def write_ops_unguarded(self, ops: tuple[PatchOp, ...], *, agent_id: str) -> ModelState:
        """Overwrite keys directly onto current state (last-write-wins, recording raw snapshot
        history for post-run telemetry without locking or base_commit verification).
        """
        ...
    def snapshots(self) -> tuple[ModelState, ...]: ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| State canonical hashing | `FIXED` | Identical logical states (independent of dict insertion order) produce identical SHA-256 |
| Non-finite rejection | `FIXED` | `NaN`, `+Inf`, `-Inf` rejected at `ModelState` and `StatePatch` validation |
| Prose prohibition | `FIXED` | Extra fields forbidden (`extra="forbid"`); metadata strings `<= 128` chars, no newlines |
| Concurrent overlap safety | `FIXED` | Under `threading.Barrier(2)` race on same key, exactly 1 commits and 1 returns `CONFLICT_KEY_OVERLAP` |
| Bisect complexity | `FIXED` | `evaluations_performed <= ceil(log2(chain_len)) + 2` |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_state_store.py`)

Write and pass ALL of the following tests:
1. `test_canonical_state_hash_order_independent`: Constructs two `ModelState` instances with differently ordered `params`/`controls` dicts and asserts identical `state_hash()`.
2. `test_fast_forward_commit_and_commits_jsonl_persistence`: Commits 3 sequential patches, checks `commits.jsonl` has 4 lines (root + 3), verifies parent chain and immutable prior states (`apply_patch_pure` never mutates `base_state`).
3. `test_disjoint_concurrent_edits_auto_merge_when_gate_accepts`: Two workers read `root`; worker 1 edits `params.g_00`, worker 2 edits `params.g_01`; worker 1 commits first, worker 2 auto-merges with `is_auto_merge=True`, 2 parent IDs, and merged `head_state` contains BOTH edits!
4. `test_revert_restores_exact_state_hash_append_only`: Commits 4 patches, reverts to commit #1, asserts `head_state().state_hash() == commit_1_state.state_hash()`, history length increased by 1 (append-only, never deleted!).
5. `test_bisect_finds_first_bad_commit_in_log_n`: Builds a 32-commit linear chain where commit #19 flips an invariant; asserts `bisect()` returns exact commit #19 with `evaluations_performed <= 7` and is bit-for-bit identical on repeat calls.
6. **Negative test — `test_concurrent_overwrite_race_barrier_detects_conflict`**: Launches 2 threads synchronized with `threading.Barrier(2)` both reading `root` and submitting patches modifying `params.g_00` to different values; asserts EXACTLY 1 outcome is `COMMITTED` and EXACTLY 1 outcome is `CONFLICT` with `ConflictDetail.code == "CONFLICT_KEY_OVERLAP"` containing `base_values`, `main_values`, and `proposed_values`!
7. **Negative test — `test_disjoint_auto_merge_rejected_when_gate_rejects`**: Worker 2 submits a disjoint edit against an older base, `gate_fn` returns `accepted=False`; asserts `outcome.status == "GATE_REJECTED"` and `head()` did NOT change!
8. **Negative test — `test_stale_unknown_or_non_ancestor_base_commit_rejected`**: Submits patch with nonexistent `base_commit`, a `base_commit` exceeding `max_base_staleness`, a `base_commit` invalidated by an intervening `revert()` rollback barrier (plus an ABA `A -> B -> A` intermediate key edit), and a failing `expected_old_value` op; asserts `STALE_BASE` (`STALE_BASE_COMMIT`), `CONFLICT` (`CONFLICT_KEY_OVERLAP` on ABA), and `CONFLICT` (`CAS_MISMATCH`) respectively!
9. **Negative test — `test_rejects_prose_extra_fields_and_nan_values`**: Asserts passing `"explanation": "long prose..."` to `StatePatch`, passing duplicate `qualified_key()` ops in one `StatePatch`, passing multi-line/long prose in `ModelState.metadata`, or passing `float("nan")`/`float("inf")` in `params` or `claim_metrics` ALL raise Pydantic `ValidationError`!
10. **Negative test — `test_bisect_rejects_invalid_endpoints`**: Asserts `bisect()` raises `ValueError` if `good` fails invariant or `bad` passes invariant or `good` is not an ancestor of `bad`.

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_state_store.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 04` to `DONE`.
- Commit message format:
  ```text
  feat(state): implement MVCC TypedStateStore, StatePatch, revert, and bisect (Task 04)

  Replaces mutable workspaces and prose handoffs with canonical SHA-256
  ModelState snapshots, optimistic-concurrency conflict detection, gated
  disjoint auto-merge, append-only commit DAG, revert, and O(log N) bisect.
  ```
