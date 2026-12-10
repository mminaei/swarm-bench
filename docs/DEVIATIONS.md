# `swarm-bench` Spec Deviations & Clarifications Log

This file records any tension, ambiguity, or architectural clarification discovered against the binding specification [`01-swarm-benchmark-spec.md`](../01-swarm-benchmark-spec.md). Nothing is substituted silently; every entry cites the exact spec section, explains the tension with evidence, and records the recommended resolution applied in the task briefs.

---

## C1 — Mock-Mode USD Accounting vs. `$0` Real API Spend & Execution-Mode Labeling

- **Spec Reference:** Section 2 (Rule 1 & 4), Section 3 (`BudgetLedger`), Section 7 (Mode 1 `--mode mock`), Section 8 (Gates S4–S5).
- **Tension / Ambiguity:** Section 7 specifies `$0` deterministic mock CI verification modeling realistic token counts and KV-cache hit ratios, while Section 3 requires strict `<= 1.00 * max_usd` parity across `LOW`/`MEDIUM`/`HIGH` budget tiers, and Section 8 defines Gate S4/S5 pass criteria on matched-budget composite scores. Without an explicit separation between *real API spend* (`$0`) and *ledger-billed simulated USD* (priced through `pricing.toml`), mock mode either cannot test USD budget caps or risks having mock-policy score margins misread as live LLM evidence.
- **Resolution (Applied in Tasks 02, 03, 10, 13, 14):**
  1. In `--mode mock`, `real_api_spend_usd = 0.0`, while `BudgetLedger` bills simulated token counts through the exact same versioned `pricing.toml` (`mock-frontier-v1` list rates, including a realistic 10x KV-cache discount) against the real `max_usd` cap.
  2. Every `GateReport`, Markdown header, and chart watermark MUST carry an explicit `execution_mode` field (`MOCK_MECHANICS`, `LIVE_LLM_MEASURED`, or `REPLAY`). The honesty firewall (`tests/unit/test_claims_grep.py`) fails if any `MOCK_MECHANICS` report or `README.md` presents mock results as live LLM proof.
  3. The mock policy engine (`Task 10`) is strictly arm-agnostic (no branching on arm name), so Gate S4/S5 verdicts in mock mode are computed honestly from real mechanics (emitting `FAIL (SAS_WINS)` if `SAS` wins) rather than rigged to pass.

---

## C2 — `EngineeringEnv` Interface Placement for Forward-Free Task Sequencing

- **Spec Reference:** Section 5 (`EngineeringEnv` interface) and Section 9 (Phase 1–3 task order: Tasks 04–05 in Phase 1, Tasks 06–07 in Phase 2, Tasks 08–09 in Phase 3).
- **Tension / Ambiguity:** Spec Section 9 lists the concrete environments (`netflow`, `ressim`) in Phase 3 (Tasks 08–09), *after* `MergeGate` (Task 05), `SensitivityEngine` (Task 06), and `CreditScheduler` (Task 07). If the abstract `EngineeringEnv` interface were deferred to Task 08, Tasks 05–07 would have to import from a later task or duplicate interfaces.
- **Resolution (Applied in Tasks 05, 06, 08, 09):**
  1. Task 05 defines the minimal `ReplayEvaluator` Protocol in `src/swarmbench/gates/protocols.py`.
  2. Task 06 defines the full domain-agnostic `EngineeringEnv` ABC (conforming to `ReplayEvaluator`) in `src/swarmbench/envs/base.py` so `SensitivityEngine` and `CreditScheduler` type-check cleanly and pass unit tests against a coupled analytic test fixture before Task 08 exists.
  3. Tasks 08 and 09 subclass `EngineeringEnv` directly with zero circular or forward imports.

---

## C3 — Fair Tool Parity for `SAS` & Global Adjoint Toggle in Gate S5

- **Spec Reference:** Section 2 (Rule 1–2), Section 6 (Four Experimental Arms), Section 8 (Gate S5).
- **Tension / Ambiguity:** Section 6 states all arms receive "the exact same task objective, tool access, and `BudgetLedger` cap," while Section 8 Gate S5 disables exact adjoints for `MAS-Guided-T2`. It is ambiguous whether `SAS` should have access to `run_adjoint` and `run_coarse` in Gate S4, and whether Gate S5 disables adjoints globally across all arms.
- **Resolution (Applied in Tasks 06, 11, 12, 13):**
  1. `SAS` receives full, identical tool access: `read_state`, `inspect_sensors`, `apply_edit`, `revert_local`, `run_forward` (`1.0` SU), `run_adjoint` (`1.5` SU when enabled), and `run_coarse` (`0.25` SU). Nothing is withheld from `SAS`.
  2. In Gate S4 (`exact_adjoint_enabled=True`), any arm whose toolset exposes `run_adjoint` (`SAS`, `MAS-Guided-T1`) may invoke it and pays `1.5` solver units honestly.
  3. In Gate S5 (`exact_adjoint_enabled=False`), exact adjoints are disabled globally at the environment boundary for *all* arms (modeling a true black-box simulator), and Gate S5 explicitly asserts `0` adjoint invocations across the entire run.

---

## C4 — Billing of `MergeGate` Replays, Orchestrator/Judge Calls, and Conservative Pre-Call Reservation

- **Spec Reference:** Section 2 (Rule 4: Zero Silent Overdrafts), Section 3 (`BudgetLedger`), Section 4.2 (`MergeGate`), Section 6 (`MAS-Prose`).
- **Tension / Ambiguity:** (a) Section 4.2 mandates independent replay verification inside `MergeGate`, but does not explicitly state whether `MergeGate` replay solves are billed to the arm's `BudgetLedger`; leaving them unbilled would allow `MAS-TypedGate`/`MAS-Guided` to get unlimited free simulator evaluations. (b) Pre-call LLM USD reservation must prevent overdrafts even though actual output/thinking token counts are only known post-call.
- **Resolution (Applied in Tasks 02, 05, 10, 11, 12):**
  1. Every `MergeGate` dynamic replay evaluation reserves and bills `1.0` solver unit (`role="merge_gate"`) from the run's central `BudgetLedger`. Only the post-run independent oracle grading call (after run termination, never visible to any agent) is unbilled.
  2. Every `MAS-Prose` orchestrator prompt, English peer handoff, and LLM-as-judge call is billed to the same central `BudgetLedger`.
  3. Every LLM call reserves the *worst-case* USD cost (`all prompt tokens uncached + max_output_tokens + max_thinking_tokens`) before dispatch and settles to actual cost (releasing unused reservation) upon completion, guaranteeing `spend <= 1.00 * max_usd` structurally even under concurrent worker threads.

---

## C5 — Concrete Default Budget Caps for `LOW`, `MEDIUM`, `HIGH` Tiers & `pricing.toml` Schema

- **Spec Reference:** Section 3 (three budget tiers `LOW`, `MEDIUM`, `HIGH`; `pricing.toml`).
- **Tension / Ambiguity:** The spec mandates three matched-budget tiers (`LOW`, `MEDIUM`, `HIGH`) and a versioned static `pricing.toml`, but leaves exact numeric USD / solver-unit caps and exact `thinking_tokens` pricing columns to implementation planning.
- **Resolution (Applied in Tasks 01, 02, 13):**
  1. `pricing.toml` defines explicit per-1M rates (`input_uncached_per_1m_usd`, `input_cached_per_1m_usd`, `output_per_1m_usd`, `thinking_per_1m_usd`) with `schema_version` and `effective_date`, hashed via SHA-256 into `provenance.json`. Thinking tokens are never billed at `$0`.
  2. Default matched-budget tier presets in `src/swarmbench/config.py` (`FIXED` defaults, overridable via config and recorded in `provenance.json`):
     - `LOW`: `max_usd = 0.08`, `max_solver_units = 24.0`
     - `MEDIUM`: `max_usd = 0.25`, `max_solver_units = 60.0`
     - `HIGH`: `max_usd = 0.60`, `max_solver_units = 120.0`
  3. Note for Track 1 (`ressim`, `< 2 s` per solve): uses the same `LOW`/`MEDIUM`/`HIGH` USD caps and optional track-specific solver-unit caps (`16.0`, `36.0`, `72.0`) if runtime budgeting requires, explicitly recorded in `GateReport` and `provenance.json`.
