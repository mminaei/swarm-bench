# `swarm-bench` Phased Implementation Plan

**Source of Truth:** [`01-swarm-benchmark-spec.md`](../01-swarm-benchmark-spec.md) (binding; all budget-parity, KV-cache fairness, zero-overdraft, dual-track environment, four-arm, and Gates S1–S5 rules govern this plan).  
**Planning Scope:** 14 tasks across Phases 0–5 (`task-01.md` through `task-14.md`).  
**Target Runtime:** Python `>=3.12,<3.13`, exact `==` dependency pins in `pyproject.toml`, zero GPL runtime dependencies.

---

## 1. Architectural Invariants & Cross-Cutting Contracts

1. **Zero Forward-Task Dependencies:** Every task imports *only* from standard library, pinned third-party packages, or earlier tasks in the DAG. Specifically:
   - `ModelState`, `StatePatch`, and `TypedStateStore` are defined in **Task 04** (`src/swarmbench/state/`).
   - `MergeGate`, `RejectionCode`, and the `ReplayEvaluator` protocol are defined in **Task 05** (`src/swarmbench/gates/`).
   - The abstract `EngineeringEnv` contract (`src/swarmbench/envs/base.py`) is defined in **Task 06** alongside `SensitivityEngine`, so **Task 07** (`CreditScheduler`), **Task 08** (`NetFlowEnv`), **Task 09** (`ResSimEnv` + Chaos Suite), and **Tasks 11–12** (experimental arms) program exclusively against one domain-agnostic environment contract.
2. **Centralized Fail-Closed Budget Accounting:** A single thread-safe `BudgetLedger` (Task 02) governs every run under `(max_usd, max_solver_units)`. Every LLM call (system prompts, tool schemas, uncached/cached input tokens, output tokens, thinking tokens, orchestrator/judge/handoff calls) and every solver call (forward `1.0`, forward+adjoint `1.5`, coarse proxy `0.25`, including `MergeGate` verification replays and Tier-2 screening perturbations) MUST reserve budget *before* execution and settle afterward. Only post-run oracle grading (which runs after termination and never feeds back to an agent) is outside the agent search budget.
3. **Fair, Non-Strawman `SAS` Baseline:** Arm A (`SAS`, Task 11) runs in one continuous thread with full prefix KV-cache reuse, full tool access (including `run_adjoint` when `exact_adjoint_enabled=True`, `run_coarse`, `run_forward`, local undo), and zero artificial delays or crippled prompts.
4. **Non-Circular `$0` Mock Mode vs. Live Validity:** `--mode mock` (Task 10) executes an arm-agnostic deterministic policy engine using real longest-common-prefix KV-cache accounting and real pricing from `pricing.toml` (`$0` real API spend, full simulated USD budget enforcement). Gate reports explicitly stamp `execution_mode = "MOCK_MECHANICS"` vs. `"LIVE_LLM_MEASURED"` so mock runs validate mechanics without ever masquerading as live LLM scientific proof.
5. **Honest Verdicts & Tolerance Taxonomy:** Every gate check is tagged `FIXED` (hard invariant, fail-closed), `CALIBRATE` (experimental/empirical target threshold), or `REPORT` (measured diagnostic metric logged verbatim). If `SAS` matches or beats `MAS-Guided` at `MEDIUM` or `HIGH`, Gate S4/S5 MUST emit `FAIL (SAS_WINS)` verbatim.

---

## 2. Phase Overview & Task Count

| Phase | Name | Tasks | Count |
|---|---|---|---:|
| **Phase 0** | Scaffold, Budget & Honesty Firewall | `Task 01`, `Task 02`, `Task 03` | 3 |
| **Phase 1** | Typed State & Deterministic Merge Gate | `Task 04`, `Task 05` | 2 |
| **Phase 2** | Sensitivity Engine & Credit Scheduler | `Task 06`, `Task 07` | 2 |
| **Phase 3** | Dual-Track Environments & Chaos Suite | `Task 08`, `Task 09` | 2 |
| **Phase 4** | LLM Harness & Four Experimental Arms | `Task 10`, `Task 11`, `Task 12` | 3 |
| **Phase 5** | Gates S1–S5 & Report Generation | `Task 13`, `Task 14` | 2 |
| **Total** | | `Task 01` – `Task 14` | **14** |

---

## 3. Dependency Graph & Critical Path

```mermaid
flowchart TD
    T01["Task 01: Repo Scaffold & CLI"]
    T02["Task 02: BudgetLedger & Provenance"]
    T03["Task 03: Gate Harness & Honesty Firewall"]
    T04["Task 04: MVCC TypedStateStore"]
    T05["Task 05: Deterministic MergeGate"]
    T06["Task 06: EngineeringEnv & Sensitivity Engine"]
    T07["Task 07: CreditScheduler"]
    T08["Task 08: Track 2 netflow Env & Adjoint"]
    T09["Task 09: Track 1 ressim & Chaos Suite"]
    T10["Task 10: LLM Client & Mock/Replay Harness"]
    T11["Task 11: Baseline Arms (SAS, MAS-Prose)"]
    T12["Task 12: Proposed Arms (MAS-TypedGate, MAS-Guided)"]
    T13["Task 13: Gates S1-S5 Runners"]
    T14["Task 14: Reports, Charts & Mock Validation"]

    T01 --> T02
    T01 --> T03
    T01 --> T04
    T01 --> T10
    T02 --> T05
    T04 --> T05
    T02 --> T06
    T04 --> T06
    T05 --> T06
    T02 --> T07
    T06 --> T07
    T02 --> T08
    T04 --> T08
    T05 --> T08
    T06 --> T08
    T04 --> T09
    T05 --> T09
    T06 --> T09
    T08 --> T09
    T02 --> T10
    T02 --> T11
    T04 --> T11
    T06 --> T11
    T08 --> T11
    T10 --> T11
    T05 --> T12
    T06 --> T12
    T07 --> T12
    T08 --> T12
    T10 --> T12
    T11 --> T12
    T03 --> T13
    T09 --> T13
    T11 --> T13
    T12 --> T13
    T03 --> T14
    T13 --> T14
```

### Critical Path (9 Sequential Hops)
`Task 01` → `Task 04` (parallel with `Task 02`) → `Task 05` → `Task 06` → `Task 08` → `Task 11` → `Task 12` → `Task 13` → `Task 14`

### Parallelizable Off-Critical-Path Tracks
- **Track A (Gate Infrastructure):** `Task 03` can run immediately after `Task 01`, in parallel with `Task 02` and `Task 04`–`Task 12`.
- **Track B (LLM & Mock/Replay Harness):** `Task 10` can run immediately after `Task 02`, in parallel with `Task 04`–`Task 09`.
- **Track C (Scheduler):** `Task 07` can run immediately after `Task 06`, in parallel with `Task 08` and `Task 09`.
- **Track D (`ressim` & Chaos Suite):** `Task 09` can run after `Task 08`, in parallel with `Task 11` and `Task 12`.

---

## 4. Earliest End-to-End Runnable Milestones

1. **Earliest End-to-End Vertical Slice (8 tasks: `T01`, `T02`, `T04`, `T05`, `T06`, `T08`, `T10`, `T11`):**
   - Upon completing **Task 11**, a developer can execute a full `$0` mock run (or live LLM run) of `SAS` and `MAS-Prose` on `netflow` (`seeds 101..105`) with hard `BudgetLedger` enforcement, KV-cache pricing, `provenance.json` + `ledger.jsonl` output, bit-for-bit replay, and independent oracle scoring.
2. **Earliest Full 4-Arm Head-to-Head Milestone (10 tasks: add `T07`, `T12`):**
   - Runs all four arms (`SAS`, `MAS-Prose`, `MAS-TypedGate`, `MAS-Guided-T1`, `MAS-Guided-T2`) head-to-head on `netflow` at matched budgets.
3. **Complete Benchmark & Publication Milestone (all 14 tasks: add `T03`, `T09`, `T13`, `T14`):**
   - Runs all five acceptance gates (S1–S5), the 20-trial Adversarial Chaos Suite, optional Track 1 `ressim` evaluation, paired bootstrap CIs, honesty firewall checks, and publication-grade PNG/SVG Pareto charts.

---

## 5. Phased Task Map & Exact Acceptance Criteria

### Phase 0 — Scaffold, Budget & Honesty Firewall

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 01** | Repository scaffold, `pyproject.toml`, CLI, `pricing.toml`, `README.md` | — | [`task-01.md`](briefs/task-01.md) | Package installs cleanly in Python `>=3.12,<3.13`; all runtime/dev dependencies use exact `==` pins; automated test verifies zero GPL/LGPL/AGPL runtime dependencies; `swarmbench --help` runs and lists subcommands (`run`, `gate`, `report`, `version`); `pricing.toml` parses cleanly with versioned list rates (`uncached`, `cached`, `output`, `thinking`); `README.md` encodes all 5 binding positioning/anti-gaming rules; `ruff`, `mypy --strict`, `pytest` pass. |
| **Task 02** | `BudgetLedger` & `RunProvenance` writer | `Task 01` | [`task-02.md`](briefs/task-02.md) | Pre-call reservation & settlement for both LLM USD cost and solver units (`1.0`, `1.5`, `0.25`); thread-safe under 8 concurrent workers (0 overdrafts under race stress); exact arithmetic verification (`<= 1e-12`) of uncached vs. cached vs. output vs. thinking token pricing from `pricing.toml`; negative tests prove fail-closed `BudgetExhaustedError` before exceeding cap and reject unreserved/negative/NaN charges; `RunProvenance` writes canonical `config.json`, `ledger.jsonl`, `provenance.json` (git SHA, dirty flag, seed, problem spec SHA-256, model ID, pricing SHA-256, env snapshot). |
| **Task 03** | Shared gate harness & honesty firewall | `Task 01` | [`task-03.md`](briefs/task-03.md) | Shared `GateReport`, `GateCheck` (`FIXED`/`CALIBRATE`/`REPORT`), `GateVerdict` (`PASS`/`PASS WITH DIFFICULTY`/`FAIL`), and `ExecutionMode` (`MOCK_MECHANICS`/`LIVE_LLM_MEASURED`/`REPLAY`) models; paired bootstrap 95% CI + IQR + median/mean stats verified on known distributions; `write_gate_report` writes parity-guaranteed JSON + Markdown; `tests/unit/test_claims_grep.py` proves negative detection of unsupported live claims in mock mode, softened `SAS_WINS` verdicts, fake `RESSIM` passes, and JSON/MD metric drift. |

### Phase 1 — Typed State & Deterministic Merge Gate

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 04** | MVCC `TypedStateStore`, `StatePatch`, conflict detection, `revert()`, `bisect()` | `Task 01` | [`task-04.md`](briefs/task-04.md) | Frozen Pydantic `ModelState` with canonical SHA-256 hash (`allow_nan=False`); `StatePatch` forbids prose/extra fields; thread-safe MVCC `TypedStateStore` detects concurrent overlapping edits (`CONFLICT_KEY_OVERLAP` with structured diff payload) under a deterministic `threading.Barrier(2)` race; auto-merges disjoint concurrent edits only when gate passes; immutable DAG persisted to `commits.jsonl`; `revert()` restores exact state hash via append-only commit; `bisect()` locates first invariant-breaking commit in $O(\log N)$ steps deterministically. |
| **Task 05** | Deterministic `MergeGate` engine | `Task 02`, `Task 04` | [`task-05.md`](briefs/task-05.md) | Static checks reject `SILENT_PARAM_DROP`, `INVARIANT_PHYSICAL_BOUNDS`, `INVARIANT_NON_FINITE`, `SCHEMA_VALIDATION_ERROR` at `0.0` solver units; dynamic checks reserve & bill `1.0` solver unit to `BudgetLedger` before independent replay, rejecting `INVARIANT_MASS_BALANCE` (`>= 1e-4`), `INVARIANT_ENERGY_BALANCE` (`>= 1e-4`), `STALE_BASE_COMMIT`, `CLAIM_MISMATCH` (fabricated or stale-cache metrics), and `BUDGET_EXHAUSTED` (fail-closed); every rejection is compact structured JSON (`<= 512` bytes, zero prose); all decisions logged to `gate_audit.jsonl`. |

### Phase 2 — Sensitivity Engine & Credit Scheduler

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 06** | `EngineeringEnv` contract & Tiered Sensitivity Engine (T1/T2) | `Task 02`, `Task 04`, `Task 05` | [`task-06.md`](briefs/task-06.md) | Defines domain-agnostic `EngineeringEnv` ABC (`src/swarmbench/envs/base.py`); Tier-1 adjoint engine calls `evaluate_adjoint` (`1.5` SU billed) and verifies exact gradients against 3-step central finite differences (`< 1e-6` relative error) on a coupled nonlinear analytic test fixture; Tier-2 black-box engine (`coarse_fd` + `sobol_screening`) bills every perturbation (`0.25` SU each) to `BudgetLedger`, achieves `< 1e-6` FD check against proxy analytic gradient, and passes negative test proving zero calls to `evaluate_adjoint` when `exact_adjoint_enabled=False`. |
| **Task 07** | Sensitivity-Guided `CreditScheduler` | `Task 02`, `Task 06` | [`task-07.md`](briefs/task-07.md) | Deterministic marginal-gain-per-credit scoring combining normalized sensitivity norm, unresolved invariant severity, and diminishing-returns decay; dynamically shifts remaining USD + solver credits so concentrated high-sensitivity half receives `>= 70%` of solver units; cleanly transitions branches to `CONVERGED`, `PLATEAUED` (`< 1%` gain over 2 consecutive rounds), or `TERMINATED_VIOLATIONS` (`>= 3` consecutive gate rejections); negative test proves sum of allocated branch caps never exceeds `BudgetLedger` remaining balance. |

### Phase 3 — Dual-Track Environments & Chaos Suite

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 08** | Track 2 `netflow` coupled nonlinear network + exact adjoint + coarse proxy | `Task 02`, `Task 04`, `Task 05`, `Task 06` | [`task-08.md`](briefs/task-08.md) | 20-node, 32-edge, 4-subnetwork nonlinear coupled hydraulic-thermal network with temperature-dependent viscosity and smooth check valves; Newton forward solve `< 50 ms` (`r_mass < 1e-10`, `r_energy < 1e-10`), exact discrete adjoint `< 100 ms`, 4-supernode coarse proxy `< 20 ms`; exact discrete adjoint matches 3-step central finite differences `< 1e-6` relative error across all 40 parameters/controls on all 5 seeds (`101..105`); non-trivial cross-subnet coupling verified (`off-diagonal Hessian > 0`); 2–3 seeded silent-failure defects per instance (`SILENT_UNIT_SCALE_DROP`, `REVERSED_CHECK_VALVE`, `STALE_ALIAS_OVERRIDE`, `INVERTED_HEATER_POLARITY`); fail-closed independent oracle scoring (`0` on any invariant violation). |
| **Task 09** | Track 1 `ressim` fast multi-well adapter + 4-scenario Adversarial Chaos Suite | `Task 04`, `Task 05`, `Task 06`, `Task 08` | [`task-09.md`](briefs/task-09.md) | Optional `ResSimEnv(EngineeringEnv)` wrapping `15x15x1` multi-well channelized waterflood (`< 2 s` forward solve, `material_balance_max_rel < 1e-4`), wired to `ressim.run_case` and `ressim.compute_gradient(..., on_unverified="error")` with `5x5x1` coarse proxy (`0.25` SU) and 3 Volve/SPE10-modeled traps; clean `RESSIM_NOT_INSTALLED` skip guard verified under mocked `ImportError`; 4-scenario × 5-trial (20-trial) deterministic `ChaosSuite` proves `0 / 20` corrupted commits under MVCC+`MergeGate` vs. measurable non-zero clobber/corruption rate on unguarded mutable workspace. |

### Phase 4 — LLM Harness & Four Experimental Arms

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 10** | Provider-agnostic LLM client + deterministic mock/replay harness | `Task 01`, `Task 02` | [`task-10.md`](briefs/task-10.md) | Thin `httpx` adapters for OpenAI, Anthropic, and Google Gemini with strict TLS, explicit timeouts, and zero unbilled retries; every call bills system prompts + tool schemas + messages + output + thinking tokens via conservative pre-call `BudgetLedger` reservation and actual settlement; LCP-based KV-cache accounting in mock mode yields exact cached vs. uncached cost parity; arm-agnostic deterministic `MockPolicyEngine` (zero arm-name branching); `--mode replay` reproduces saved `ledger.jsonl` traces bit-for-bit at `$0`; negative tests prove fail-closed `BudgetExhaustedError` before dispatch and catch unbilled token leaks. |
| **Task 11** | Baseline arms: Arm A (`SAS`) & Arm B (`MAS-Prose`) | `Task 02`, `Task 04`, `Task 06`, `Task 08`, `Task 10` | [`task-11.md`](briefs/task-11.md) | Shared `ArmRunner` + tool dispatcher; Arm A (`SAS`) runs in one continuous thread with full prefix KV-cache reuse, full tool access (`forward`, `adjoint` when enabled, `coarse`, `read`, `edit`, `revert_local`), and zero artificial throttling; Arm B (`MAS-Prose`) runs orchestrator + 4 parallel workers over an unguarded mutable workspace with English prose handoffs, flat `budget/4` splits, and billed LLM-as-judge acceptance; integration tests verify KV-cache hit rate of `SAS` exceeds `MAS-Prose`, zero budget overdrafts, and reproducible mock execution. |
| **Task 12** | Proposed arms: Arm C (`MAS-TypedGate`) & Arm D (`MAS-Guided` T1/T2) | `Task 05`, `Task 06`, `Task 07`, `Task 08`, `Task 10`, `Task 11` | [`task-12.md`](briefs/task-12.md) | Arm C (`MAS-TypedGate`) runs 4 parallel workers emitting compact typed `StatePatch` diffs (zero prose peer handoffs) into `TypedStateStore` gated by billed `MergeGate` with flat equal credit splits; Arm D (`MAS-Guided`) integrates `SensitivityEngine` + `CreditScheduler` in both `T1` (exact adjoint) and `T2` (black-box, `exact_adjoint_enabled=False`) modes; integration tests verify `0` invariant-violating commits on `main`, `>= 60%` coordination token reduction vs. `MAS-Prose`, `0` adjoint calls in `T2` mode, and `0` budget overdrafts. |

### Phase 5 — Gates S1–S5 & Report Generation

| Task | Title | Depends On | Brief | Exact Acceptance Criteria |
|---|---|---|---|---|
| **Task 13** | Gates S1–S5 benchmark runners & paired bootstrap CIs | `Task 03`, `Task 09`, `Task 11`, `Task 12` | [`task-13.md`](briefs/task-13.md) | Implements `benchmarks/gates/gate_s1.py` .. `gate_s5.py` and CLI `swarmbench gate`; Gate S1 verifies zero overdrafts, exact pricing arithmetic, bit-for-bit replay, and zero unbilled calls; Gate S2 runs 20-trial Chaos Suite (`0` corrupted commits for `MAS-TypedGate`/`MAS-Guided`, verbatim `MAS-Prose` rate); Gate S3 verifies `>= 60%` coordination token reduction (`FIXED`) and `>= 70%` top-half solver targeting (`CALIBRATE`); Gate S4 runs 4 arms × 5 seeds (`101..105`) × 3 tiers (`LOW`/`MEDIUM`/`HIGH`) with paired bootstrap 95% CIs, explicit `MOCK_MECHANICS`/`LIVE_LLM_MEASURED` label, and honest `FAIL (SAS_WINS)` test; Gate S5 disables adjoints globally and evaluates `MAS-Guided-T2`; seed-isolation test confirms zero test-seed leakage. |
| **Task 14** | Report & chart generator + end-to-end `$0` mock validation | `Task 03`, `Task 13` | [`task-14.md`](briefs/task-14.md) | Implements `benchmarks/reports/charts.py` and `summary.py` + CLI `swarmbench report`; generates clean matplotlib PNG + SVG charts (`pareto_score_vs_usd`, `state_corruption_rate`, `coordination_token_share`) exclusively from `gate-s*.json` with explicit execution-mode banner; executes full `$0` mock-mode pipeline (`swarmbench gate --gate all --mode mock && swarmbench report`), writes `gate-s1..s5.{json,md}`, `SUMMARY.md`, `summary.json`, and charts; full `pytest` suite (including `test_claims_grep.py` honesty firewall), `ruff`, and `mypy --strict` pass green. |

---

## 6. Verification & Commit Discipline

Every implementation task (Tasks 01–14) MUST satisfy before updating `docs/LEDGER.md`:
1. `ruff check src benchmarks tests` — 0 errors.
2. `mypy src benchmarks` — 0 errors (`strict = true`).
3. `pytest` — all unit & integration tests (including all negative/failure tests specified in the brief) pass with 0 unexpected skips (`ressim` skips allowed *only* when `RESSIM_NOT_INSTALLED`).
4. Atomic conventional commit referencing the task ID (e.g., `feat(ledger): implement fail-closed BudgetLedger and RunProvenance (Task 02)`).
