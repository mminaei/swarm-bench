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

---

## C6 — Honest `MOCK_MECHANICS` Calibration Findings (Gates S3, S4, S5)

- **Spec Reference:** Section 2 (Rule 1: Honest Verdicts Only), Section 8 (Acceptance Gates S3–S5), `docs/briefs/task-13.md`, `docs/briefs/task-14.md`.
- **Observation (`--mode mock`, `mock-frontier-v1`, NetFlow seeds `101..105`):**
  1. All `FIXED` mechanics invariants across S1–S5 passed:
     - Gate S1 (`PASS`): `0` USD/SU overdrafts across `14` runs, `0` unbilled calls, `0.00e+00` Decimal pricing error, bit-for-bit replay exact at `$0.0` real API spend.
     - Gate S2 (`PASS`): `MAS-TypedGate` `0/20` corruption, `MAS-Guided` `0/20` corruption, `MAS-Prose` `20/20` corruption (`100%`) across the 4-scenario Chaos Suite.
     - Gate S3 `FIXED` checks (`PASS`): symmetric coordination token reduction = `93.5%` (`0.2867` prose vs `0.0185` typed-gate), `0` overdrafts.
     - Gate S4 & S5 `FIXED` checks (`PASS`): `0` overdrafts, `0` `MAS-Guided` invariant violations at `MEDIUM`/`HIGH`, `0` adjoint calls in Gate S5 (`exact_adjoint_enabled=False`).
  2. Honest `CALIBRATE` outcomes recorded verbatim without prompt/capability tuning:
     - **Gate S3 (`FAIL (scheduler_top_half_solver_share)`):** Measured `60.7%` (`0.607`, threshold `>= 0.70`, per-seed `{'101': 0.562, '102': 0.714, '103': 0.55, '104': 0.625, '105': 0.583}`). In `NetFlowEnv` seeds `101..105`, 3 of 4 subnets carry injected startup discrete faults so `branch_invariant_severity` legitimately funds defective low-sensitivity subnets in early rounds before `MEDIUM` USD cap (`$0.25`) terminates, whereas `CreditScheduler` unit tests on skewed clean instances achieve `>= 70%`.
     - **Gate S4 (`FAIL (SAS_WINS)`):** `(MAS-Guided-T1 - SAS)` mean = `+0.000` (`[+0.000, +0.000]`) at `MEDIUM`, `+0.000` (`[+0.000, +0.000]`) at `HIGH`, `-1.395` (`[-6.208, +2.022]`) at `LOW`; `MAS-Guided-T1` beats `MAS-Prose` at `MEDIUM` (`+39.000`) and ties at `HIGH` (`+0.000`). With full tool parity and KV-cache discounts in mock mode, continuous-context `SAS` matches or beats `MAS-Guided-T1`.
     - **Gate S5 (`FAIL (SAS_WINS)`):** `(MAS-Guided-T2 - SAS)` mean = `-6.287` (`MEDIUM`), `+2.801` (`HIGH`); `MAS-Guided-T2` vs `MAS-Prose` is `MARGINAL` (`+15.254` `MEDIUM`, `+12.622` `HIGH`).
- **Track 1 (`ressim`) CLI default:** Default `--track` on `swarmbench gate` stays `"netflow"` so CI and `test_report_generation.py` complete in ~75s (`--track ressim` and `--track both` remain available on CLI and Python API).

---

## C7 — `MAS-Guided` Round Termination: No Spec Round Ceiling; `max_steps` Retained Only as Safety Backstop

- **Spec Reference:** Section 3 (`BudgetLedger` hard `(max_usd, max_solver_units)` capsule) and Section 4.3 (Credit Scheduler converges/plateaus/terminates branches; `< 1%` gain over 2 rounds).
- **Tension / Ambiguity:** The spec defines no `max_steps`, no `max_steps // 4`, and no fixed round count for any arm. Task 12 implemented `MASGuidedArm` with `max_rounds = max(1, config.max_steps // 4)` (= 10 at the default `max_steps=40`), which terminated the live seed-101 run (`runs/single_live_s101`) at 10 rounds with 76% of USD and 48% of SU unspent and status `COMPLETED`, even though branches remained active and budget remained. That ceiling is not spec text.
- **Resolution (Applied in Task 15):**
  1. Removed the `max_steps // 4` round cap in `src/swarmbench/arms/mas_guided.py`. The run now continues while `BudgetLedger` has USD and solver-unit budget remaining and at least one branch is not terminal (`CreditScheduler.active_branches()` non-empty), stopping early for no progress **only when both hold**: (a) every branch that is or was active has been funded at least once (any branch that reaches a terminal scheduler state unfunded counts as covered so it can never deadlock the run), and (b) `2` consecutive rounds have produced no accepted patch (matching the spec §4.3 2-round plateau window; the counter resets to `0` on any accepted patch). A single-round no-accept rule prematurely killed runs such as `MAS-Guided-T2` seed 104 `MEDIUM` after round 0 before its repairable branch was funded; requiring branch coverage plus 2 consecutive no-accept rounds resolves that while preserving §3 budget + §4.3 scheduler termination. A no-progress stop with budget remaining (`remaining_usd > 0` and `remaining_solver_units >= MERGE_GATE_RESERVE_SU`) ends `COMPLETED`. `BudgetLedger` caps and `CreditScheduler` plateau/convergence/violation rules are unchanged.
  2. Retained `config.max_steps` only as a total-rounds safety backstop (never exceed `config.max_steps` rounds) per Task 15 instruction, so a pathological accept-every-round run cannot loop unbounded. This backstop is a config-level safety bound not described in spec §3/§4.3 and is recorded here rather than substituted silently.
  3. Change 2 (no redundant `run_forward`/`run_coarse` when `latest_adjoint` is already in context) needs no deviation: §4.3 already bills sensitivity centrally via `SensitivityEngine`, §6 tool parity is preserved because the constraint is gated on gradient presence in context (never on arm name), and workers without an injected gradient keep full tool access.
  4. In `src/swarmbench/scheduler/credit.py`, `CreditScheduler.record_round_outcomes` now appends `rel_objective_gain` to the §4.3 plateau window (`recent_rel_gains`) only when `gate_accepted=True`, so 2 consecutive merge-gate rejections increment `consecutive_gate_rejections` without falsely triggering `PLATEAUED` ahead of `max_consecutive_rejections = 3` (`TERMINATED_VIOLATIONS`).

---

## C8 — Uniform Budget-Driven Stopping, `max_llm_calls` Safety Backstop, Shared Turn Recovery, and `stop_reason` Reporting

- **Spec Reference:** Section 3 (`BudgetLedger` hard `(max_usd, max_solver_units)` capsule), Section 4.3 (scheduler termination), Section 6 (identical budgets and tool access across arms), `docs/briefs/task-22.md`.
- **Tension / Ambiguity:** The spec defines no step or round ceiling for any arm (see C7). Prior to Task 22, `ArmConfig.max_steps = 40` imposed asymmetric implicit ceilings across arms (`40` LLM calls for `SASArm`, `10` rounds for `MASProseArm` and `MASTypedGateArm`, and `40` rounds for `MASGuidedArm`), `SASArm` terminated immediately on `MAX_TOKENS`/empty turns on verified states while typed workers received a one-shot recovery call, and `ArmRunResult.status` (`COMPLETED` / `BUDGET_EXHAUSTED`) could not distinguish budget exhaustion, reservation refusal, explicit finish, no-progress plateau, terminal branches, un-fundable grants, or hitting a safety backstop.
- **Resolution (Applied in Task 22):**
  1. **Per-arm step/round ceilings removed by default:** `ArmConfig.max_steps`, `benchmarks/gates/runner.py::execute_arm_run`, and `swarmbench run` now default to `max_steps = None` (budget-driven termination with no per-arm step or round cap). Passing an explicit integer `max_steps` retains the prior per-arm step/round ceiling strictly for tests and backward compatibility.
  2. **Uniform safety backstop (`max_llm_calls = 400`):** Every arm now wraps its `LLMClient` in a thread-safe `BoundedLLMClient` (`src/swarmbench/arms/turns.py`) enforcing one identical per-run LLM dispatch ceiling (`ArmConfig.max_llm_calls = 400`, exposed via `--max-llm-calls`). This safety bound is non-binding in normal runs and is explicitly reported (`stop_reason = "backstop"`) if ever reached.
  3. **Budget-driven `MAS-Prose` and `MAS-TypedGate`:** Both arms now run until budget exhaustion, `NO_PROGRESS_PLATEAU_ROUNDS = 2` consecutive rounds with zero approved/committed writes (matching `MAS-Guided` C7), or the safety backstop. Per-round tranche splitting logic is unchanged.
  4. **Shared turn recovery across `SAS` and workers:** `is_empty_or_truncated` and `recovery_request` (`max_thinking_tokens = 0`, `GEMINI3_RECOVERY_THINKING_HEADROOM = 1024` on Gemini mandatory-thinking models, schema-appropriate nudge, no empty assistant turn appended) are centralized in `src/swarmbench/arms/turns.py` and invoked identically by `SASArm` and `run_typed_worker_branch`. Only a non-truncated, non-empty response without tool calls may end `SASArm` via the verified-state check.
  5. **Explicit `stop_reason` reporting:** Added `StopReason` (`"budget_spent"`, `"reservation_refused"`, `"finish"`, `"no_progress"`, `"all_branches_terminal"`, `"no_fundable_grant"`, `"backstop"`) to `ArmRunResult`, `config.json`, `swarmbench run` output, and Gate S1/S3/S4/S5 report metrics. `ArmRunResult.status` semantics are unchanged.

---

## C9 — Shared Agent-Side Context Compaction Under Fail-Closed Pre-Call Reservation & Stranded-Budget Visibility

- **Spec Reference:** Section 2 (Rule 2: Fair KV-Cache Accounting; Rule 4: Zero Silent Overdrafts), Section 3 (`BudgetLedger`), Section 6 (identical budgets across arms), `docs/briefs/task-23.md`.
- **Tension / Ambiguity:** Under C4's fail-closed pre-call reservation (`LiveLLMClient` reserves `1.20x` prompt tokens at the uncached rate to guarantee zero overdrafts even on cold-replica cache misses), `SASArm`'s growing transcript (and long-running typed-worker threads) accumulates redundant historical tool outputs containing full state snapshots and static bounds, hitting an uncached-reservation cliff with substantial real USD unspent (e.g. `~34.6%` of `$0.25` stranded on 3/5 `MEDIUM` live seeds in Task 21). Pricing live reservations optimistically at cached rates would risk silent overdrafts on provider cache misses, violating Spec §2 Rule 4.
- **Resolution (Applied in Task 23):**
  1. **C4 reservation rule unchanged:** Pre-call fail-closed reservation math and `BudgetLedger` caps remain untouched; zero overdrafts remain structurally guaranteed.
  2. **Shared agent-side history compaction (`src/swarmbench/arms/context.py`):** Added one caller-agnostic `compact_thread` and `should_compact` pair with constants fixed *a priori* (`COMPACTION_TRIGGER_TOKENS = 32_000`, `COMPACTION_KEEP_LAST_TOOL_OUTPUTS = 2`, never tuned on results), invoked identically before every LLM request by `SASArm` and `run_typed_worker_branch` (while preserving message order, roles, `tool_call_id`s, initial user payloads, all assistant `tool_calls` and `thought_signature`s, and the latest 2 tool outputs verbatim). Compaction counts (`compactions: int`) are recorded per run on `ArmRunResult`, `config.json`, CLI output, and gate metrics.
  3. **Stranded-budget visibility (`BudgetLedger` & `BudgetSnapshot`):** When `reserve_llm` refuses, `BudgetLedger` records `LLMRefusalRecord` (`last_refusal`) and exposes `stranded_usd_at_stop` and `stranded_su_at_stop` on `BudgetSnapshot` (remaining balances when a run terminates after a refusal; `0.0` otherwise), driving `stop_reason = "reservation_refused"`.

---

## C10 — Held-Out Robustness Seeds (`NETFLOW_HELDOUT_SEEDS`) & Pre-Registered Freeze Rule

- **Spec Reference:** Section 2 (Rule 1: Honest Verdicts Only), Section 5 (Track 2 `netflow` deterministic seeds `101..105`), Section 8 (Gate S4/S5 paired bootstrap decision rule), `docs/briefs/task-25.md`.
- **Tension / Ambiguity:** Spec §5 defines `101..105` as the primary `netflow` evaluation seeds. Across iterative follow-ups (Tasks 15–21), prompts and scheduler hyperparameters were diagnosed and refined against mock gates and single-replicate live runs on seeds `101..105`. Reporting live comparisons exclusively on `101..105` with single replicates (`R=1`) conflates genuine generalization with tuning-seed familiarity and single-run LLM sampling variance.
- **Resolution (Applied in Task 25):**
  1. **Primary set preserved, held-out set added:** `NETFLOW_BENCHMARK_SEEDS = (101, 102, 103, 104, 105)` remains the primary spec-mandated seed set; `NETFLOW_HELDOUT_SEEDS = (301, 302, 303, 304, 305)` (`src/swarmbench/config.py`) is added as an untouched robustness set (verified to contain 3 discrete faults each, `0.0` initial score, `100.0` repaired ground-truth score, and enforced absent as integer literals from `src/swarmbench/{arms,llm,scheduler}`).
  2. **Replicate means & pre-registered decision rule (`benchmarks/live/`):** Multi-replicate runs (`R >= 2`) aggregate within-seed replicate means first (reporting pooled within-seed replicate SD as the noise floor) and apply the Gate-S4-aligned pre-registered verdict (`MAS_BETTER`, `SAS_BETTER`, or `INCONCLUSIVE`) separately across `spec_seeds`, `heldout_seeds`, and `pooled_seeds`, with efficiency metrics reported side by side and never merged into composite score.
  3. **Freeze rule:** Once the first live evaluation executes on `NETFLOW_HELDOUT_SEEDS`, all arm prompts, tool schemas, and scheduler constants are frozen for that comparison; any subsequent algorithm or prompt change requires opening a new task and re-running every reported condition cleanly.

---

## C11 — Cross-Arm Prompt Symmetry, Role-Separated Tier-2 `run_coarse` Guidance, and Flat-Budget `MAS-TypedGate` Ablation Parity

- **Spec Reference:** Section 2 (Rules 1–4), Section 4.3 (Tier-2 Black-Box Sensitivities), Section 6 (Four Experimental Arms; Arm D identical to Arm C except guided credit scheduler), `docs/briefs/task-26.md`.
- **Tension / Ambiguity:** Pre-freeze code inspection after Task 25 identified four residual harness asymmetries across arms: (a) `_TYPED_WORKER_SYS_PROMPT` included explicit healthy discrete values omitted from `SAS_SYSTEM_PROMPT` and `MASProseArm._WORKER_SYS_PROMPT`; (b) `EnvToolBox.run_coarse` capped explicit `probe_keys` to `4` probes and omitted role-separated calibration/operating coarse gradients (`polyak_calibration_step`, `normalized_control_gradient`) that `SensitivityEngine` computed for `MAS-Guided-T2`; (c) `MASProseArm` workers retained legacy `512/256` token clamps, lacked one-shot `MAX_TOKENS` turn recovery, and omitted box-headroom projection on `adjoint_to_compact_dict`; and (d) `MASTypedGateArm` applied a `0.45` tranche multiplier to pre-call worst-case USD reservations and terminated the entire run on any Round-0 worker sub-cap hit (stranding ~`91%` of `MEDIUM` USD) while lacking `proposal_commit_priority_bucket` commit ordering and `BestVerifiedTracker` MVCC revert.
- **Resolution (Applied in Task 26, prior to any held-out live run):**
  1. Aligned discrete repair specifications symmetrically across `SAS_SYSTEM_PROMPT`, `MASProseArm._WORKER_SYS_PROMPT`, and `_TYPED_WORKER_SYS_PROMPT`, and updated `MASProseArm` workers to role-separated guidance, full `config.max_output_tokens`/`config.max_thinking_tokens`, shared one-shot truncation recovery, and box-projected `adjoint_to_compact_dict`.
  2. Extended `EnvToolBox.run_coarse` (`last_coarse_guidance`) to probe all explicitly supplied `probe_keys` when `max_probes=None` (defaulting omitted `probe_keys` to 2 controls + 2 params) and return role-separated `grad_calibration_misfit`, `grad_operating_objective`, `polyak_calibration_step`, and `normalized_control_gradient` identically across `SASArm`, `MASProseArm`, and `run_typed_worker_branch`.
  3. Granted `MASTypedGateArm` flat `1/n_w` remaining USD per round (avoiding premature `0.45` worst-case reservation termination while preserving equal flat splits), deterministic `proposal_commit_priority_bucket` commit ordering, and shared `BestVerifiedTracker` MVCC revert so Arm C vs. Arm D isolates `CreditScheduler` + `SensitivityEngine` cleanly.

---

## C12 — Track 1 Discrete Enum Domain Visibility & Task 28 Pre-Held-Out Amendment

- **Spec Reference:** Section 2 (Rule 1: Honest Verdicts Only), Section 5 (Track 1 `ressim`), Section 6 (identical tool/state information across arms), `docs/DEVIATIONS.md` C10–C11, `docs/briefs/task-28.md`.
- **Tension / Ambiguity:** Task 26 (`C11`) aligned `NetFlowEnv`'s healthy discrete literals (`unit_scale='1.0'`, `check_valve=1`, `heater_polarity=1`, `legacy_alias_lock=False`) symmetrically across all three arm system prompts, and `MockLLMClient._detect_domain_anomalies` hardcoded `ResSimEnv`'s `"SI_MPA"` string literal, masking during `$0` offline testing that `ResSimEnv` never exposed its discrete enum vocabulary (`"FIELD_PSI_MISMATCH"` vs `"SI_MPA"`) in state payloads, tool schemas, or rejection messages. During the initial Task 28 Stage 1 launch on commit `86f621a`, `13 / 14` completed runs on `spec_seeds` `101..104` scored `0.00` because live `gemini-3.8-flash` guessed undocumented unit-mode strings (`'BAR'`, `'SI'`, `'MPA'`, `'METRIC'`, `'BARA'`, `'PA'`, `'SI_PA'`, `'SI_BAR'`, `'FIELD_PSI'`), while the single run that stumbled on `'SI_MPA'` (`s103 r1 SAS`, 11th guess) immediately scored `99.91`. Stage 1 was halted immediately at `$2.084942` real API spend (`14` completed + `1` partial run across `s101..s104` only; **`0 / 5` held-out seeds `301..305` were executed live**).
- **Resolution (User-Approved Pre-Held-Out Amendment in Task 28 Phase 0b, commit `9ead6ff`):**
  1. Added optional `EngineeringEnv.discrete_domain()` (`src/swarmbench/envs/base.py`, defaulting to `{}` so `NetFlowEnv` payloads, all arm system prompts, and all `130` Task 27 `NetFlowEnv` trace replays remain `100%` byte-for-byte identical) and implemented `ResSimEnv.discrete_domain()` (`src/swarmbench/envs/ressim/adapter.py`) returning strictly sorted legal enum tuples (`("FIELD_PSI_MISMATCH", "SI_MPA")`, `(False, True)`, `("BACKFLOW_HIGH_BHP", "BHP")`) without labeling which literal is ground truth.
  2. Surfaced non-empty `discrete_domain` symmetrically in `EnvToolBox.read_state_payload` (`src/swarmbench/arms/tools.py`, sliced to `allowed_keys` for branch workers identically to `static_bounds`), zero changes to arm prompts, `BestVerifiedTracker`, `SensitivityEngine`, `CreditScheduler`, or simulator code.
  3. Preserved the `$2.084942` aborted pre-amendment attempt in `runs/live_fair_t28_halted_86f621a/` for auditability, re-froze `docs/briefs/task-28.md` prior to any held-out live run, and counted `$2.084942` inside Task 28's `$53.50` total real API spend ceiling.
