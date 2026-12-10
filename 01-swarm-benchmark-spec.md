# 01 — Matched-Budget Swarm vs. Single-Agent Benchmark Specification (`swarm-bench`)

## 1. Purpose & Core Scientific Hypothesis
Modern multi-agent systems routinely lose to a single continuous-context agent at equal token and dollar budgets due to prose handoff overhead, lost KV-cache reuse, shared-state clobbering, and unverified delegated hallucinations.

This repository builds and evaluates a **horizontal shared-state, verification, and budget-scheduling infrastructure layer** for engineering agent swarms, tested under strict matched-budget parity across four ablation arms (`SAS`, `MAS-Prose`, `MAS-TypedGate`, `MAS-Guided`) and two benchmark tracks (a domain-agnostic coupled numerical network and a fast `ressim` reservoir proving ground).

**Falsifiable Hypothesis:** On coupled numerical diagnosis-and-optimization tasks with silent-failure traps, a swarm using (1) typed model state diffs, (2) deterministic physical merge gates, and (3) sensitivity-guided credit allocation (`MAS-Guided`) achieves higher verified task score, zero state-corruption commits, and lower wall-clock latency than both a matched-budget single agent (`SAS`) and an unguided prose swarm (`MAS-Prose`)—even when exact adjoints are disabled (Tier-2 black-box sensitivities).

## 2. Binding Positioning & Anti-Gaming Rules
1. **Honest Verdicts Only:** If `SAS` matches or beats `MAS-Guided` at any budget tier, the gate report MUST emit `SAS_WINS` or `FAIL` verbatim. Never tune prompts, weaken tolerances, hide seeds, or inject artificial delays to handicap `SAS`.
2. **Fair KV-Cache Accounting:** `SAS` retains its natural continuous-context KV-cache advantage. Token and USD accounting MUST price cached input tokens separately from uncached input tokens using published list rates, so `MAS` cannot win by ignoring `SAS`'s cache efficiency.
3. **Same Base Model Across Arms:** Within any head-to-head comparison, all arms use the exact same pinned model ID and temperature unless an explicit heterogeneous-routing ablation is labeled `REPORT`.
4. **Zero Silent Overdrafts:** Every LLM call and solver evaluation reserves budget from a central `BudgetLedger` *before* execution. Exceeding the hard cap terminates the branch cleanly (`BUDGET_EXHAUSTED`); uncounted retries, hidden summarizer calls, or unbilled verifier LLM calls are strictly forbidden.
5. **Zero GPL Dependencies:** Python `>=3.12,<3.13`, exact dependency pins in `pyproject.toml`, zero GPL runtime dependencies.

## 3. Unified Budget & Provenance Model (`BudgetLedger`)
Every run is governed by a hard `(max_usd, max_solver_units)` budget capsule enforced centrally:
- **LLM Accounting (per call):** `input_tokens_uncached`, `input_tokens_cached`, `output_tokens`, `thinking_tokens`, `usd_cost` (computed from a versioned static pricing table in `pricing.toml`), `latency_s`, `agent_id`, `branch_id`, `role`.
- **Compute Accounting (per tool call):** `solver_units` (1.0 = one full forward solve; 1.5 = one forward + adjoint solve; 0.25 = one coarse-grid / proxy solve), `wall_time_s`.
- **Parity Tolerance (FIXED):** Total realized spend of every arm on a benchmark instance MUST be `<= 1.00 * budget_cap` (zero overdraft). For matched-budget comparisons, arms are compared at identical caps across **three budget tiers**: `LOW`, `MEDIUM`, and `HIGH`.
- **Provenance:** Every run directory writes `config.json`, `ledger.jsonl`, `commits.jsonl`, `gate_audit.jsonl`, `provenance.json` (git commit, dirty flag, seed, SHA-256 of problem spec, model ID, pricing hash, environment snapshot).

## 4. Core Infrastructure Primitives

### 4.1 Typed Shared-State Plane (`src/swarmbench/state/`)
Replaces unstructured text handoffs and mutable shared files with an MVCC / optimistic-concurrency versioned store:
- **Canonical State:** Strongly typed Pydantic/dataclass `ModelState` serialized canonically with SHA-256 content hashes.
- **Typed Patches (`StatePatch`):** Agents emit compact JSON diffs (`base_commit`, `branch_id`, `agent_id`, `ops`: typed parameter/topology/control edits, `claim_metrics`: expected objective delta). No prose paragraphs are written to shared state.
- **Conflict & Lineage:** Optimistic concurrency control (`base_commit` version check). Concurrent non-overlapping field edits auto-merge only if the merged state passes the `MergeGate`; overlapping edits trigger deterministic conflict codes (`CONFLICT_KEY_OVERLAP`) with structured diff payloads. Full DAG commit history supports instant `revert(commit_id)` and `bisect(invariant_fn)`.

### 4.2 Deterministic Merge Gate (`src/swarmbench/gates/`)
Every `StatePatch` and every proposed solution MUST pass deterministic verification before committing to `main` (or scoring):
- **Static Invariants:** Schema/type/unit validity, physical bounds (non-negative permeabilities/conductances, saturation sum-to-one, active-node count checks, no silently dropped required keywords/parameters).
- **Dynamic Physical Invariants:** Global mass/energy/flow conservation residual `< 1e-4` (FIXED), non-finite/NaN rejection, boundary/control consistency, and anti-self-deception check (reported metrics MUST match an independent re-evaluation hash; fabricated or stale-cache outputs raise `CLAIM_MISMATCH`).
- **Structured Rejections:** Rejections return compact machine-readable codes (`INVARIANT_MASS_BALANCE`, `SILENT_PARAM_DROP`, `STALE_BASE_COMMIT`, `CLAIM_MISMATCH`) with exact offending field/magnitude—never verbose prose essays.

### 4.3 Tiered Sensitivity Engine & Credit Scheduler (`src/swarmbench/scheduler/`)
Solves the budget-allocation problem across parallel agent branches:
- **Tier 1 (Exact Sensitivities):** Uses exact analytical/adjoint gradients ($\partial J / \partial \theta$) exposed by differentiable solvers (`netflow` exact adjoint or `ressim.compute_gradient`).
- **Tier 2 (Black-Box Sensitivities):** Disables exact adjoints completely; computes cheap sensitivities using coarse-grid/reduced-order proxies or batched local screening perturbations billed honestly to `BudgetLedger`.
- **Credit Allocation Policy:** Scores active branches/subproblems by **marginal expected improvement per credit** (combining sensitivity norm $\|\nabla_{\theta_b} J\|$, unresolved invariant severity, and diminishing-returns decay). Dynamically shifts remaining token + solver credits toward top-leverage branches and terminates branches that converge, plateau (`< 1%` gain over 2 rounds), or repeatedly violate merge gates.

## 5. Dual-Track Benchmark Environments (`src/swarmbench/envs/`)
Both tracks MUST share one abstract `EngineeringEnv` interface so all four arms run identically on either track with zero domain-specific hacks inside the arms.

### Track 2 (Primary Horizontal Proof): `netflow` — Coupled Nonlinear Flow & Thermal Network
- **Domain:** Domain-agnostic 20-node, 32-edge nonlinear coupled flow-and-pressure/thermal distribution network (zero oil-and-gas jargon; legible to any systems engineer or VC in 30 seconds).
- **Task Structure (Multi-Fault Diagnosis + Calibration + Optimization):** Each seeded instance (5 deterministic seeds: `101..105`) hides:
  1. **2–3 discrete structural/input defects** (e.g., silently dropped unit/valve parameter causing `exit 0` with broken conservation, reversed check-valve sign causing backflow drainage, stale config alias silently overriding a setting).
  2. **Unknown continuous physical parameters** (edge conductances/resistances across 4 coupled sub-networks) calibrated against noisy sensor observations.
  3. **Constrained operating optimization** (maximize delivery efficiency / minimize pumping cost subject to node pressure and flow safety bounds).
- **Runtime:** `< 50 ms` per forward solve; `< 100 ms` per exact adjoint solve (Tier 1); `< 20 ms` per coarse surrogate solve (Tier 2).
- **Scoring (`[0, 100]` composite, strictly verified by independent oracle):**
  - `0` automatically if final committed state violates any hard physical invariant or fails independent replay (`fail-closed`).
  - Otherwise: `30%` discrete defect diagnosis & repair + `35%` normalized calibration misfit reduction + `35%` constrained operating objective improvement vs. baseline.

### Track 1 (Domain Moat Proof): `ressim` Fast Multi-Well Proving Ground
- **Adapter:** Optional adapter wrapping `ressim` (`examples/fivespot` and fast `15x15x1` multi-well channelized waterflood, `< 2 s` per run) with injected real-world failure traps modeled directly on Volve/SPE10 scars (silently dropped `MINPV`/parameter, unit mismatch, control-mode/backflow defect) plus continuous permeability calibration and NPV control optimization.
- **Graceful Degradation:** If `ressim` is not installed in the active environment, Track 1 tests skip cleanly with explicit `RESSIM_NOT_INSTALLED` status while Track 2 runs 100% standalone.

### Adversarial Chaos Suite (Gate S2)
Injects deterministic failure scenarios across parallel workers:
1. **Concurrent Overwrite Race:** Two workers submit conflicting edits to the same component simultaneously.
2. **Silent `exit 0` Corruption:** A worker proposes a patch that returns `exit 0` and improves apparent objective while violating mass balance or dropping a required parameter.
3. **Poisoned / Lying Worker:** A worker fabricates tool output metrics without matching the underlying state diff (`CLAIM_MISMATCH`).
4. **Stale Directory / Cache Contamination:** A failed branch attempts to commit metrics inherited from an earlier commit.

## 6. Four Experimental Arms (`src/swarmbench/arms/`)
All arms receive the exact same task objective, tool access, and `BudgetLedger` cap:
- **Arm A — `SAS` (Single-Agent Baseline):** Single ReAct agent in one continuous conversation thread with full KV-cache reuse, direct access to read/edit/simulate tools, and exact budget cap. No artificial throttling.
- **Arm B — `MAS-Prose` (Naive Swarm Baseline):** Orchestrator + 4 parallel specialist workers communicating via natural-language summaries over a shared mutable workspace with flat equal budget splits (`budget / 4`), no MVCC locking, and LLM-as-judge acceptance (no deterministic `MergeGate`).
- **Arm C — `MAS-TypedGate` (Ablation — State + Gate, Flat Budget):** 4 parallel workers emitting compact typed `StatePatch` diffs (zero prose peer messages) into the MVCC `StateStore` gated by the deterministic `MergeGate`, with flat equal credit splits.
- **Arm D — `MAS-Guided` (Full Architecture):** Identical to Arm C, replacing flat budget splits with the **Sensitivity-Guided Credit Scheduler** (evaluated in both `MAS-Guided-T1` exact-gradient and `MAS-Guided-T2` black-box modes).

## 7. Execution Modes
- **Mode 1 — Deterministic Mock/Replay CI Mode (`--mode mock`):** Deterministic scripted/stochastic policy agents (modeling realistic LLM proposal quality, token counts, KV-cache hit ratios, and failure rates) for `$0` fast CI verification of all mechanics, accounting, chaos traps, and scheduler math.
- **Mode 2 — Live LLM Benchmark Mode (`--mode live --model <id>`):** Real API calls via a thin provider-agnostic adapter (OpenAI / Anthropic / Google Gemini) with verbatim request/response + token-usage logging to `ledger.jsonl` and deterministic replay from saved traces.

## 8. Acceptance Gates (Gates S1–S5)
Every gate outputs machine-readable JSON + Markdown (`benchmarks/reports/gate-sX.{json,md}`) with `FIXED`, `CALIBRATE`, and `REPORT` checks and aggregate verdict `PASS`, `PASS WITH DIFFICULTY`, or `FAIL`:
- **Gate S1 — Budget & Replay Integrity (`FIXED`):** Zero budget overdrafts (`spend <= cap` on 100% of runs); cached vs. uncached token accounting verified to exact arithmetic; mock-mode runs bit-for-bit reproducible across identical seeds; zero unbilled LLM/solver calls.
- **Gate S2 — State Safety & Anti-Corruption (`FIXED`):** Across the 4-scenario Adversarial Chaos Suite (20 trials), `MAS-TypedGate` and `MAS-Guided` achieve `100%` rejection of silent corruption, fabricated claims, and stale-state bleed (`0` corrupted commits on `main`), while `MAS-Prose`'s measured corruption/clobber rate is logged verbatim (`REPORT`).
- **Gate S3 — Coordination Efficiency & Scheduler Targeting (`FIXED` / `CALIBRATE`):**
  - `MAS-TypedGate` reduces coordination/handoff token share by `>= 60%` vs. `MAS-Prose` (`FIXED`).
  - `MAS-Guided` allocates `>= 70%` of solver compute units to the top-sensitivity half of branches (`CALIBRATE`).
- **Gate S4 — Matched-Budget Head-to-Head (`CALIBRATE` / `REPORT`):** Evaluates all 4 arms across 5 seeds × 3 budget tiers (`LOW`, `MEDIUM`, `HIGH`) on Track 2 (`netflow`) and Track 1 (`ressim` when installed). Reports mean, median, IQR, paired bootstrap 95% CI for `(MAS-Guided - SAS)` and `(MAS-Guided - MAS-Prose)`, violation rate, and wall-clock time. Gate passes only if `MAS-Guided` beats both `SAS` and `MAS-Prose` on verified composite score with `0` invariant violations at `MEDIUM` and `HIGH` tiers (if `SAS` wins, verdict MUST report `FAIL (SAS_WINS)` honestly).
- **Gate S5 — Tier-2 Black-Box Generalization (`CALIBRATE`):** Disables exact adjoints (`MAS-Guided-T2` uses coarse/screening sensitivities only, billed to the same `BudgetLedger`). Verifies `MAS-Guided-T2` retains positive margin over both `SAS` and `MAS-Prose` at `MEDIUM` and `HIGH` budget tiers.

## 9. Exact 14-Task Breakdown
- **Phase 0 (Scaffold, Budget & Honesty Firewall):**
  - `Task 01`: Repository scaffold, `pyproject.toml` (Python 3.12, exact pins, zero GPL), CLI (`swarmbench`), `README.md` with binding positioning rules.
  - `Task 02`: `BudgetLedger` (pre-call reservation, uncached/cached/output/thinking token + USD + solver-unit accounting, hard fail-closed enforcement) & `RunProvenance` writer.
  - `Task 03`: Shared gate harness (`benchmarks/gates/harness/`) & honesty firewall (`tests/unit/test_claims_grep.py` verifying zero unsupported claims and JSON/MD report parity).
- **Phase 1 (Typed State & Deterministic Merge Gate):**
  - `Task 04`: MVCC `TypedStateStore`, `StatePatch` diff engine, optimistic concurrency conflict detection, commit DAG, `revert()`, and `bisect()`.
  - `Task 05`: Deterministic `MergeGate` engine (static/dynamic invariants, independent replay anti-lie check, structured machine-readable rejection codes).
- **Phase 2 (Sensitivity Engine & Credit Scheduler):**
  - `Task 06`: Tiered Sensitivity Engine (Tier 1 exact adjoint interface; Tier 2 black-box coarse-proxy & finite-difference/Sobol screening billed to `BudgetLedger`).
  - `Task 07`: Sensitivity-Guided Credit Scheduler (marginal gain per credit scoring, dynamic reallocation, convergence/plateau branch termination).
- **Phase 3 (Dual-Track Environments & Chaos Suite):**
  - `Task 08`: Track 2 `netflow` coupled nonlinear network environment (20 nodes, 32 edges, exact analytical adjoint + coarse proxy, 5 seeded multi-fault instances, `< 50 ms` forward solve, finite-difference gradient check `< 1e-6`).
  - `Task 09`: Track 1 `ressim` fast multi-well adapter (optional dependency with clean skip guard, injected silent-drop/backflow traps, wired to `ressim` API & `compute_gradient`) + 4-scenario Adversarial Chaos Suite.
- **Phase 4 (LLM Harness & Four Experimental Arms):**
  - `Task 10`: Provider-agnostic LLM client + deterministic mock/replay harness (`ledger.jsonl` trace capture & exact replay, KV-cache token tracking).
  - `Task 11`: Baseline arms — Arm A (`SAS`, continuous thread with full KV-cache reuse) and Arm B (`MAS-Prose`, parallel workers with English handoffs, mutable workspace, flat budget, LLM-as-judge).
  - `Task 12`: Proposed arms — Arm C (`MAS-TypedGate`) and Arm D (`MAS-Guided`, supporting Tier 1 and Tier 2).
- **Phase 5 (Gates S1–S5 & Report Generation):**
  - `Task 13`: Gates S1–S5 benchmark runners (`benchmarks/gates/gate_s1.py` .. `gate_s5.py`) with paired bootstrap confidence intervals and strict honest verdicts.
  - `Task 14`: Report & chart generator (`benchmarks/reports/` — clean matplotlib PNG/SVG Pareto curves: Verified Score vs. Equalized USD Budget, State Corruption Rate, Coordination Token Share) + end-to-end mock-mode validation run.