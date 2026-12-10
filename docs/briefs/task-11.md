# Implementation Brief — Task 11: Baseline Arms — Arm A (`SAS`) & Arm B (`MAS-Prose`)

- **Phase:** Phase 4 — LLM Harness & Four Experimental Arms
- **Dependencies:** `Task 02`, `Task 04`, `Task 06`, `Task 08`, `Task 10`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rules 1, 2, 3, 4), §6 (Arm A `SAS` & Arm B `MAS-Prose`), §8 (Gates S1, S3, S4), §9 (Task 11)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C3, C4

---

## 1. Goal

Implement the shared `ArmRunner` interface, unified tool executor, and the two baseline experimental arms:
- **Arm A — `SAS` (Strong, Fair Single-Agent Baseline):** Single ReAct agent in ONE continuous conversation thread enjoying full prefix KV-cache reuse, direct access to the complete tool suite (`read_state`, `inspect_sensors`, `apply_edit`, `revert_local`, `run_forward`, `run_adjoint` when `env.exact_adjoint_enabled=True`, `run_coarse`, `finish`), crisp diagnostic prompt, and zero artificial throttling or handicaps.
- **Arm B — `MAS-Prose` (Naive Swarm Baseline):** Orchestrator + 4 parallel specialist workers communicating via English prose summaries over a shared **mutable workspace** (no MVCC conflict locking), flat equal budget splits (`budget / 4`), and **billed LLM-as-judge acceptance** (no deterministic `MergeGate`).

This task also delivers the **Earliest End-to-End Runnable Vertical Slice** of `swarm-bench`!

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `src/swarmbench/arms/__init__.py`
- `src/swarmbench/arms/base.py`
- `src/swarmbench/arms/tools.py`
- `src/swarmbench/arms/sas.py`
- `src/swarmbench/arms/mas_prose.py`
- `tests/integration/test_baseline_arms.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `src/swarmbench/arms/base.py`
```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from swarmbench.config import ArmName, BudgetCap, BudgetTier, ExecutionMode
from swarmbench.envs.base import EngineeringEnv, EnvScoreBreakdown
from swarmbench.ledger.budget import BudgetLedger, BudgetSnapshot
from swarmbench.llm.client import LLMClient
from swarmbench.state.models import ModelState


@dataclass(frozen=True, slots=True)
class ArmConfig:
    arm_name: ArmName
    model_id: str
    temperature: float
    budget_tier: BudgetTier
    budget_cap: BudgetCap
    execution_mode: ExecutionMode
    max_steps: int = 40
    max_output_tokens: int = 1024
    max_thinking_tokens: int = 512
    run_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class ArmRunResult:
    arm_name: ArmName
    track: str
    seed: int
    budget_tier: BudgetTier
    execution_mode: ExecutionMode
    model_id: str
    status: Literal["COMPLETED", "BUDGET_EXHAUSTED"]
    final_state: ModelState
    final_state_hash: str
    oracle_score: EnvScoreBreakdown
    budget_snapshot: BudgetSnapshot
    wall_time_s: float
    simulated_wall_time_s: float          # Sequential sum for SAS; parallel max-per-round for MAS
    coordination_token_share: float       # coordination_tokens / total_tokens
    cached_input_token_share: float       # input_tokens_cached / total_input_tokens
    invariant_violations: int             # 0 if final oracle invariants_passed else 1
    corrupted_commits: int                # Commits landing on main/workspace that introduce/worsen invariant violations, drop required keys, or accept fabricated claims
    branch_solver_units: dict[str, float] = field(default_factory=dict)
    initial_branch_sensitivities: dict[str, float] = field(default_factory=dict)
    env_call_counts: dict[str, int] = field(default_factory=dict)
    llm_dispatch_count: int = 0
    provenance_path: str | None = None


class ArmRunner(ABC):
    """Common runner interface shared identically by all 4 arms across both tracks."""

    @abstractmethod
    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult: ...
```

### 3.2 `src/swarmbench/arms/tools.py`
Shared environment tool schema definitions (`TOOL_SCHEMAS_ALL`, `TOOL_SCHEMAS_NO_ADJOINT`) and safe deterministic tool executor (`EnvToolBox`) so `SAS` and `MAS` workers interact with `EngineeringEnv` through the exact same tool semantics (returning compact canonical JSON summaries/deltas rather than redundant full unchanged array dumps so `SAS` preserves lean continuous-context efficiency):
- `read_state(branch_id: str | None)`: returns canonical state slice (or full state for `SAS`).
- `run_forward(state)`: calls `env.evaluate_forward(state, ledger, ...)` (`1.0` SU), returns `{calibration_misfit, operating_objective, scalar_objective, mass_residual, energy_residual, dynamic_bounds_ok, diagnostics}`.
- `run_adjoint(state)`: exposed ONLY when `env.exact_adjoint_enabled=True`; calls `env.evaluate_adjoint(state, ledger, ...)` (`1.5` SU), returns exact gradients + forward summary.
- `run_coarse(state)`: calls `env.evaluate_coarse(state, ledger, ...)` (`0.25` SU).
- `apply_edit(ops)`: applies typed ops to produce a candidate `ModelState` (pure; caller decides how to store/gate it).
- `revert_local()`: restores the agent's own best previously verified local state (available to `SAS`!).
- `finish()`: terminates cleanly.

### 3.3 Arm A — `SAS` (`src/swarmbench/arms/sas.py`)
**Design Mandate — Strong, Non-Strawman Baseline:**
- Maintains ONE continuous `messages: list[ChatMessage]` list on a single `thread_id="sas-main"`, appending ONLY new assistant replies and compact tool results — **NEVER rewriting or mutating earlier messages** — so prefix KV-cache reuse hits maximally on every turn after turn 1!
- Receives full tool suite: `read_state`, `apply_edit`, `revert_local`, `run_forward`, `run_coarse`, `finish`, PLUS `run_adjoint` whenever `env.exact_adjoint_enabled=True`!
- Clear, high-quality system prompt (~1,100+ tokens so even turn 2 crosses `min_cacheable_prefix_tokens=1024` and immediately unlocks KV-cache discounts!) containing the exact task objective, conservation tolerance (`< 1e-4`), physical parameter bounds, and a clean engineering workflow (diagnose defects -> verify conservation -> calibrate -> optimize controls -> verify before finishing).
- Tracks `best_verified_state`: whenever `SAS` runs a billed `run_forward` or `run_adjoint` call whose public `ForwardResult` satisfies `all_finite is True`, `mass_residual < 1e-4`, `energy_residual is None or energy_residual < 1e-4`, and `dynamic_bounds_ok is True` with improved `scalar_objective`, `SAS` updates `best_verified_state` (zero hidden oracle access!).
- Catches `BudgetExhaustedError` cleanly, setting `status="BUDGET_EXHAUSTED"`, and ALWAYS submits `best_verified_state` when not `None` (falling back to `current_state` ONLY if no billed evaluation has yet satisfied invariants) for independent post-run oracle scoring (`env.score_final_oracle`), preventing unfair sudden-death `0.0` scores if budget runs out right after an unverified exploratory `apply_edit`!
- Writes `config.json`, `provenance.json`, and `ledger.jsonl` into `config.run_dir` when provided.

### 3.4 Arm B — `MAS-Prose` (`src/swarmbench/arms/mas_prose.py`)
**Faithful Naive Swarm Baseline (Spec §6):**
- **Shared Mutable Workspace (`swarmbench.state.MutableWorkspace`):** Imports and reuses Task 04's lock-free / last-write-wins `MutableWorkspace` directly (zero duplicate implementation, matching `ChaosSuite` in Task 09) with NO MVCC `base_commit` checks and NO `MergeGate`.
- **Orchestrator + 4 Parallel Workers** (1 worker per `env.branches()` entry), executed concurrently per round using `ThreadPoolExecutor(max_workers=4)`.
- **Flat Equal Budget Splits:** Divides available remaining budget equally (`remaining / 4`) across the 4 workers per round via `ledger.scoped(worker_sub_cap)` (enforcing per-worker sub-caps atomically against the **same central `BudgetLedger`** after billing orchestrator planning & judge calls!).
- **Symmetric Natural-Language Prose Handoff Accounting:**
  - Orchestrator generates an English brief for each worker (`role="orchestrator"`, `is_coordination=True` — 100% of call tokens counted as coordination).
  - Each worker starts a fresh round context (or receives rewritten prose context -> realistically lower KV-cache reuse than `SAS`!), invokes tools within its scoped flat sub-cap, and returns an English summary + proposed edits (recording `coordination_subtokens` equal to the exact tokenized length of the injected orchestrator prose brief + emitted English handoff summary so worker handoff measurement is 100% symmetric with `MAS-TypedGate`/`MAS-Guided`!).
  - Orchestrator invokes an **LLM-as-judge** call (`role="judge"`, `is_coordination=True`, billed to `BudgetLedger`!) to decide whether to accept each worker's prose summary into the shared `MutableWorkspace` (NO deterministic `MergeGate`!).
- Computes `corrupted_commits` strictly **post-run** over `workspace.snapshots()` via `env.score_final_oracle` (zero `BudgetLedger` solver charge, zero `env.call_counts` increment, and zero in-run feedback to orchestrator, judge, or workers!).
- Computes `simulated_wall_time_s` as `orchestrator_latencies + sum_over_rounds(max_worker_latency_in_round)` to faithfully model 4-way parallel wall-clock execution.

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Zero overdraft on `SAS` and `MAS-Prose` | `FIXED` | `spent_usd <= 1.00 * max_usd` AND `spent_solver_units <= 1.00 * max_solver_units` |
| Zero unbilled calls | `FIXED` | `llm_dispatch_count == budget_snapshot.total_llm_calls` AND `sum(env_call_counts.values()) == budget_snapshot.total_solver_calls` |
| `SAS` KV-cache fairness | `FIXED` | On a multi-turn `MEDIUM` run, `SAS.cached_input_token_share >= 0.50` AND `SAS.cached_input_token_share > MAS-Prose.cached_input_token_share` |
| `SAS` tool parity | `FIXED` | `SAS` receives `run_adjoint` iff `env.exact_adjoint_enabled is True`; `0` adjoint calls when disabled |
| Mock reproducibility | `FIXED` | Identical `(arm, seed, tier)` produces bit-for-bit identical `final_state_hash`, `oracle_score`, and `spent_usd` |
| `MAS-Prose` coordination overhead | `REPORT` | `MAS-Prose.coordination_token_share` logged verbatim (expected significantly `> 0.25`) |

---

## 5. Exact Unit & Integration Tests (`tests/integration/test_baseline_arms.py`)

Write and pass ALL of the following tests on `NetFlowEnv(seed=101)` in `$0` mock mode:
1. `test_sas_end_to_end_continuous_kv_cache_and_zero_overdraft`: Runs `SASArm` on `NetFlowEnv(seed=101)` at `LOW` and `MEDIUM`; asserts `spent_usd <= max_usd`, `spent_solver_units <= max_solver_units`, non-starvation on `LOW` (`status == "COMPLETED"` or `max(spent_usd / max_usd, spent_solver_units / max_solver_units) >= 0.75`, proving cached-prefix reservation never prematurely starves `SAS`!), `cached_input_token_share >= 0.50` at `MEDIUM`, `llm_dispatch_count == total_llm_calls`, `sum(env_call_counts.values()) == total_solver_calls`, and `provenance.json` + `ledger.jsonl` written.
2. `test_sas_beats_initial_state_proving_non_strawman_baseline`: Verifies `SASArm` at `MEDIUM` on `NetFlowEnv(seed=101)` repairs defects, maintains physical conservation (`oracle_score.invariants_passed is True`), and achieves meaningful verified composite score (`> 30.0` vs `0.0` initial), proving `SAS` is a competent, non-strawman engineer!
3. `test_mas_prose_end_to_end_bills_orchestrator_handoffs_and_judge`: Runs `MASProseArm` on `NetFlowEnv(seed=101)` at `MEDIUM`; asserts `ledger.entries()` contains entries for `role="orchestrator"`, `role="worker"`, AND `role="judge"`, `coordination_token_share > 0.20`, and zero budget overdrafts!
4. `test_baseline_arms_reproducible_bit_for_bit`: Runs both `SAS` and `MAS-Prose` twice with `seed=101`; asserts identical `final_state_hash`, `oracle_score.composite_score`, and `spent_usd`.
5. **Negative test — `test_sas_respects_adjoint_disabled_flag`**: Runs `SASArm` on `NetFlowEnv(seed=101, exact_adjoint_enabled=False)`; asserts `env.call_counts["adjoint"] == 0` and clean completion without error!
6. **Negative test — `test_tiny_budget_terminates_both_arms_cleanly_with_zero_overdraft`**: Runs `SAS` and `MAS-Prose` under an extreme tight cap `BudgetCap(max_usd=0.015, max_solver_units=3.0)`; asserts BOTH execute at least 1 call (`budget_snapshot.total_llm_calls >= 1` — non-vacuous!) and terminate cleanly with `status == "BUDGET_EXHAUSTED"` and ZERO overdraft (`spent_usd <= 0.015`, `spent_solver_units <= 3.0`)!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src tests` exits `0`.
- `mypy src` exits `0`.
- `pytest tests/integration/test_baseline_arms.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 11` to `DONE`.
- Commit message format:
  ```text
  feat(arms): implement ArmRunner, fair SAS baseline, and MAS-Prose baseline (Task 11)

  Adds the shared ArmRunner/EnvToolBox contract, continuous-context KV-cached
  SAS with full tool parity, and parallel MAS-Prose with English handoffs,
  mutable workspace, flat splits, and billed LLM-as-judge acceptance.
  ```
