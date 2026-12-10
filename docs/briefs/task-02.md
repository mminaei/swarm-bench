# Implementation Brief — Task 02: `BudgetLedger` & `RunProvenance` Writer

- **Phase:** Phase 0 — Scaffold, Budget & Honesty Firewall
- **Dependencies:** `Task 01`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rules 2, 3, 4), §3 (Unified Budget & Provenance Model), §8 (Gate S1), §9 (Task 02)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C4, C5

---

## 1. Goal

Implement the centralized, thread-safe, fail-closed `BudgetLedger` and the `RunProvenance` writer. Every LLM call (system prompts, tool schemas, uncached/cached input tokens, output tokens, thinking tokens, orchestrator/judge calls) and every solver call (`forward=1.0`, `adjoint=1.5`, `coarse=0.25`, including `MergeGate` replays and Tier-2 screening perturbations) MUST reserve budget *before* execution and settle afterward so that realized spend NEVER exceeds `1.00 * budget_cap`, even under concurrent parallel swarm workers.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/ledger/__init__.py`
- `src/swarmbench/ledger/models.py`
- `src/swarmbench/ledger/pricing.py`
- `src/swarmbench/ledger/budget.py`
- `src/swarmbench/ledger/provenance.py`
- `tests/unit/test_budget_ledger.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/ledger/models.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal


class BudgetExhaustedError(RuntimeError):
    """Raised BEFORE execution whenever a reservation would exceed the hard cap."""

    def __init__(
        self,
        resource: Literal["usd", "solver_units", "overdraft_post_settle"],
        requested: float,
        available: float,
        cap: float,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> None: ...


class LedgerAccountingError(ValueError):
    """Raised on invalid token counts, unknown reservation IDs, or double settlement."""


class EntryKind(StrEnum):
    LLM_CALL = "llm_call"
    SOLVER_CALL = "solver_call"


class SolverOpKind(StrEnum):
    FORWARD = "forward"      # 1.0 solver unit
    ADJOINT = "adjoint"      # 1.5 solver units
    COARSE = "coarse"        # 0.25 solver units


@dataclass(frozen=True, slots=True)
class ModelPricing:
    model_id: str
    provider: str
    input_uncached_per_1m_usd: float
    input_cached_per_1m_usd: float
    output_per_1m_usd: float
    thinking_per_1m_usd: float
    min_cacheable_prefix_tokens: int


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens_uncached: int
    input_tokens_cached: int
    output_tokens: int
    thinking_tokens: int = 0

    def __post_init__(self) -> None:
        # Reject negative or non-int counts immediately (fail-fast).
        ...

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens_uncached + self.input_tokens_cached

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens_uncached
            + self.input_tokens_cached
            + self.output_tokens
            + self.thinking_tokens
        )


@dataclass(frozen=True, slots=True)
class LLMReservation:
    reservation_id: str
    model_id: str
    reserved_usd: float
    agent_id: str
    branch_id: str
    role: str
    is_coordination: bool


@dataclass(frozen=True, slots=True)
class SolverReservation:
    reservation_id: str
    op_kind: SolverOpKind
    reserved_solver_units: float
    agent_id: str
    branch_id: str
    role: str


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    entry_id: str
    timestamp_utc: str
    kind: EntryKind
    agent_id: str
    branch_id: str
    role: str
    # LLM fields (populated when kind == LLM_CALL)
    model_id: str | None = None
    input_tokens_uncached: int = 0
    input_tokens_cached: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    usd_cost: float = 0.0
    is_coordination: bool = False
    coordination_tokens: int = 0
    # Solver fields (populated when kind == SOLVER_CALL)
    solver_op: SolverOpKind | None = None
    solver_units: float = 0.0
    # Timing & status
    latency_s: float = 0.0
    wall_time_s: float = 0.0
    call_id: str | None = None
    overdraft_detected: bool = False
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def to_json_line(self) -> str:
        """Canonical single-line JSON serialization (sort_keys=True, allow_nan=False)."""
        ...
```

### 3.2 `src/swarmbench/ledger/pricing.py`
```python
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from swarmbench.ledger.models import ModelPricing, TokenUsage


class PricingTable:
    """Versioned immutable pricing table loaded from pricing.toml."""

    def __init__(
        self,
        schema_version: str,
        effective_date: str,
        sha256: str,
        models: dict[str, ModelPricing],
    ) -> None: ...

    @classmethod
    def from_toml(cls, path: Path) -> PricingTable: ...

    @property
    def sha256(self) -> str: ...

    def get(self, model_id: str) -> ModelPricing:
        """Return ModelPricing or raise KeyError if model_id is not registered."""
        ...

    def compute_cost_decimal(self, model_id: str, usage: TokenUsage) -> Decimal:
        """Exact Decimal arithmetic:
        (uncached * rate_uncached + cached * rate_cached
         + output * rate_output + thinking * rate_thinking) / 1_000_000
        """
        ...

    def compute_cost_usd(self, model_id: str, usage: TokenUsage) -> float:
        return float(self.compute_cost_decimal(model_id, usage))
```
- **CRITICAL ACCOUNTING DETAIL:** Perform cost accumulation internally with exact `Decimal` arithmetic (`Decimal(str(rate))`) so floating-point drift NEVER causes spurious `1e-17` overdrafts OR fails Gate S1 exact-arithmetic verification!

### 3.3 `src/swarmbench/ledger/budget.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from swarmbench.config import BudgetCap, ExecutionMode
from swarmbench.ledger.models import (
    LLMReservation,
    LedgerEntry,
    SolverOpKind,
    SolverReservation,
    TokenUsage,
)
from swarmbench.ledger.pricing import PricingTable


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    max_usd: float
    spent_usd: float
    reserved_usd: float
    remaining_usd: float
    max_solver_units: float
    spent_solver_units: float
    reserved_solver_units: float
    remaining_solver_units: float
    total_llm_calls: int
    total_solver_calls: int
    total_tokens_uncached: int
    total_tokens_cached: int
    total_tokens_output: int
    total_tokens_thinking: int
    coordination_tokens: int
    overdraft_detected: bool
    real_api_spend_usd: float  # 0.0 when execution_mode in {MOCK_MECHANICS, REPLAY}


class BudgetLedger:
    """Thread-safe, fail-closed central budget controller for one run."""

    def __init__(
        self,
        cap: BudgetCap,
        pricing: PricingTable,
        execution_mode: ExecutionMode,
        ledger_path: Path | None = None,
    ) -> None: ...

    def reserve_llm(
        self,
        *,
        model_id: str,
        max_input_tokens_uncached: int,
        min_input_tokens_cached: int = 0,
        max_output_tokens: int,
        max_thinking_tokens: int = 0,
        agent_id: str,
        branch_id: str,
        role: str,
        is_coordination: bool = False,
    ) -> LLMReservation:
        """Atomically reserve worst-case USD cost before dispatching an LLM call, pricing
        guaranteed prefix-cached tokens (min_input_tokens_cached >= 0) at input_cached_per_1m_usd
        and remaining uncached tokens at input_uncached_per_1m_usd.
        Raises BudgetExhaustedError if spent + reserved + cost > cap.max_usd.
        """
        ...

    def settle_llm(
        self,
        reservation: LLMReservation,
        usage: TokenUsage,
        *,
        latency_s: float,
        call_id: str | None = None,
        coordination_subtokens: int | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        """Settle an active LLM reservation to actual usage, releasing unused reserve.
        Computes entry.coordination_tokens as usage.total_tokens when reservation.is_coordination
        is True and coordination_subtokens is None, else explicit coordination_subtokens (validated
        0 <= coordination_subtokens <= usage.total_tokens; default 0 when not is_coordination).
        If actual_usd unexpectedly exceeds cap.max_usd (e.g. live provider over-generation),
        records the entry verbatim with overdraft_detected=True, sets ledger overdraft flag,
        writes to ledger.jsonl, and raises BudgetExhaustedError('overdraft_post_settle', ...).
        """
        ...

    def cancel_llm_reservation(self, reservation: LLMReservation) -> None:
        """Release a reservation ONLY if the call was never sent (e.g. local validation error)."""
        ...

    def reserve_solver(
        self,
        *,
        op_kind: SolverOpKind,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> SolverReservation:
        """Atomically reserve exact solver units (1.0 / 1.5 / 0.25) before a solve.
        Raises BudgetExhaustedError if spent + reserved + units > cap.max_solver_units.
        """
        ...

    def settle_solver(
        self,
        reservation: SolverReservation,
        *,
        wall_time_s: float,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        """Finalize a solver reservation and append a canonical record to ledger.jsonl."""
        ...

    def snapshot(self) -> BudgetSnapshot: ...
    def entries(self) -> tuple[LedgerEntry, ...]: ...
    def solver_units_by_branch(self) -> dict[str, float]: ...
    def coordination_token_share(self) -> float:
        """Return coordination_tokens / total_tokens (0.0 if total_tokens == 0)."""
        ...

    def scoped(self, sub_cap: BudgetCap) -> BudgetLedger:
        """Return a thread-safe ScopedBudgetLedger view enforcing local sub_cap
        (spent_local + reserved_local + delta <= sub_cap) BEFORE atomically delegating
        reserve_*/settle_*/cancel_* to this root BudgetLedger and single ledger.jsonl.
        """
        ...
```

**Concurrency & Fail-Closed Guarantees:**
- Every `reserve_*`, `settle_*`, `cancel_*`, and `snapshot()` method acquires a single `threading.RLock`.
- Track active reservations in `self._active_llm: dict[str, tuple[LLMReservation, Decimal]]` and `self._active_solver: dict[str, tuple[SolverReservation, Decimal]]`. Double-settling or settling an unknown reservation MUST raise `LedgerAccountingError`.
- Append each settled `LedgerEntry` immediately to `ledger_path` (if provided) and flush, ensuring post-mortem auditability even if a run crashes.
- `real_api_spend_usd` equals `0.0` when `execution_mode in {ExecutionMode.MOCK_MECHANICS, ExecutionMode.REPLAY}`, and equals `spent_usd` when `execution_mode == ExecutionMode.LIVE_LLM_MEASURED`.

### 3.4 `src/swarmbench/ledger/provenance.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from swarmbench.config import ExecutionMode


@dataclass(frozen=True, slots=True)
class RunProvenance:
    schema_version: str
    git_commit: str
    git_dirty: bool
    seed: int
    problem_spec_sha256: str
    model_id: str
    temperature: float
    pricing_sha256: str
    execution_mode: ExecutionMode
    python_version: str
    platform: str
    installed_packages: dict[str, str]
    created_utc: str


def sha256_canonical_json(payload: Any) -> str:
    """SHA-256 hex digest of canonical JSON (sort_keys=True, separators=(',', ':'), allow_nan=False)."""
    ...


def capture_provenance(
    *,
    seed: int,
    problem_spec: dict[str, Any],
    model_id: str,
    temperature: float,
    pricing_sha256: str,
    execution_mode: ExecutionMode,
    repo_root: Path | None = None,
) -> RunProvenance: ...


def write_run_artifacts(
    run_dir: Path,
    *,
    config_payload: dict[str, Any],
    provenance: RunProvenance,
) -> tuple[Path, Path]:
    """Write canonical config.json and provenance.json inside run_dir (creating dir if needed).
    Returns (config_path, provenance_path).
    """
    ...
```

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| USD overdraft parity | `FIXED` | `spent_usd <= 1.00 * cap.max_usd` (exact `Decimal` check, zero tolerance) |
| Solver unit overdraft parity | `FIXED` | `spent_solver_units <= 1.00 * cap.max_solver_units` (exact `Decimal` check) |
| Cached vs. uncached pricing accuracy | `FIXED` | `|recorded_usd - recomputed_decimal_usd| <= 1e-12` |
| Solver unit weights | `FIXED` | `FORWARD = 1.0`, `ADJOINT = 1.5`, `COARSE = 0.25` |
| Thread-safety under parallel workers | `FIXED` | `0` overdrafts across 8 concurrent threads racing against a tight cap |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_budget_ledger.py`)

Write and pass ALL of the following tests:
1. `test_exact_cached_vs_uncached_pricing_arithmetic`: Bills mixed `(uncached=12_345, cached=98_765, output=2_345, thinking=1_111)` on `mock-frontier-v1` and `claude-sonnet-4-20250514`, verifying exact `Decimal` match (`<= 1e-12`) AND proving cached tokens cost strictly less than uncached tokens (10x cheaper on `mock-frontier-v1`).
2. `test_solver_unit_accounting_forward_adjoint_coarse`: Reserves & settles 2 forward (`2.0`), 1 adjoint (`1.5`), and 3 coarse (`0.75`), verifying `spent_solver_units == 4.25` and per-branch breakdown.
3. `test_reservation_releases_unused_usd_on_settlement`: Verifies `min_input_tokens_cached` reserves prefix tokens at the cached rate rather than the uncached rate, settles mixed usage + `coordination_subtokens`, and asserts `remaining_usd` and `coordination_tokens` match exact arithmetic.
4. `test_concurrent_workers_zero_overdraft_stress`: Launches 8 threads synchronized via `threading.Barrier(8)` submitting total attempted demand `>= 3x` a tight `BudgetCap(max_usd=0.05, max_solver_units=10.0)` with mixed LLM and solver calls (including `ledger.scoped(sub_cap)` worker views); asserts `BudgetExhaustedError` is raised at least once, `0.035 <= spent_usd <= 0.05` or `7.0 <= spent_solver_units <= 10.0` (proving non-vacuous cap contention), `reserved == 0.0`, `overdraft_detected is False`, and every settled entry appears in `ledger.jsonl`.
5. `test_provenance_writer_outputs_required_fields`: Calls `capture_provenance` and `write_run_artifacts` into `tmp_path`, asserting `config.json` and `provenance.json` contain `git_commit`, `git_dirty`, `seed`, `problem_spec_sha256`, `model_id`, `pricing_sha256`, `execution_mode`, and `installed_packages`.
6. `test_real_api_spend_zero_in_mock_mode_nonzero_in_live_mode`: Verifies `snapshot().real_api_spend_usd == 0.0` in `MOCK_MECHANICS` while `spent_usd > 0.0`, and `real_api_spend_usd == spent_usd` in `LIVE_LLM_MEASURED`.
7. **Negative test — `test_hard_fail_closed_before_usd_overdraft`**: Sets `max_usd=0.01`, consumes `$0.008`, then attempts to reserve `$0.003`; MUST raise `BudgetExhaustedError` (`resource="usd"`), leaving `spent_usd == 0.008`, `reserved_usd == 0.0`, and `ledger.jsonl` unchanged!
8. **Negative test — `test_hard_fail_closed_before_solver_overdraft`**: Sets `max_solver_units=2.0`, uses `1.5` (adjoint), then attempts `1.0` (forward); MUST raise `BudgetExhaustedError` (`resource="solver_units"`), while a `0.25` (coarse) call STILL succeeds (`1.75 <= 2.0`), and a second `0.5` worth (two coarse -> second fails) raises `BudgetExhaustedError`!
9. **Negative test — `test_unexpected_provider_overdraft_flags_and_raises`**: Simulates a live API returning more output tokens than reserved such that `actual_usd > cap.max_usd`; MUST record the actual spend verbatim in `ledger.jsonl` with `overdraft_detected=True`, set `snapshot().overdraft_detected is True`, and raise `BudgetExhaustedError(resource="overdraft_post_settle")` so no further calls can occur!
10. **Negative test — `test_rejects_negative_tokens_double_settle_and_unknown_model`**: Asserts negative token counts raise `ValueError`/`LedgerAccountingError`, double-settling a reservation raises `LedgerAccountingError`, and reserving an unlisted `model_id` raises `KeyError`.

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/unit/test_budget_ledger.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 02` to `DONE`.
- Commit message format:
  ```text
  feat(ledger): implement fail-closed BudgetLedger and RunProvenance (Task 02)

  Adds thread-safe Decimal pre-call reservation and settlement for uncached,
  cached, output, and thinking tokens plus solver units, preventing overdrafts
  under parallel workers and recording canonical ledger.jsonl and provenance.json.
  ```
