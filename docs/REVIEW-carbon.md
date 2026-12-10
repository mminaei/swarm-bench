# Carbon Scientific & Experimental-Design Audit — `swarm-bench`

- **Reviewer:** Carbon (Independent Scientific & Experimental-Design Auditor)
- **Binding Reference:** [`01-swarm-benchmark-spec.md`](../01-swarm-benchmark-spec.md)
- **Audited Artifacts:** `docs/PLAN.md`, `docs/LEDGER.md`, `docs/DEVIATIONS.md`, `docs/briefs/task-01.md` .. `docs/briefs/task-14.md`
- **Audit Axes:** (1) Budget-Parity & KV-Cache Fairness, (2) Non-Circular Mock Mode vs. Live Validity, (3) Physics & Gradient Rigor, (4) MVCC & MergeGate Soundness, (5) Statistical Rigor & Anti-Gaming, (6) Sequencing & Test-Strength Risks
- **Summary of Findings:** 12 total — **4 Blockers (`F1`–`F4`)**, **6 Majors (`F5`–`F10`)**, **2 Minors (`F11`–`F12`)**

---

## Executive Summary

Neon's 14-task decomposition establishes a clean zero-GPL Python 3.12 architecture, `Decimal`-backed token/solver accounting, explicit `MOCK_MECHANICS` vs. `LIVE_LLM_MEASURED` reporting modes, and an honesty firewall. However, deep mathematical and experimental inspection uncovered **four critical experimental-validity blockers** and **six major methodological loopholes** that would either handicap the `SAS` baseline, covertly bias `--mode mock` in favor of `MAS-Guided`, break `< 1e-9` thermal energy conservation in `netflow`, or cause `MergeGate` deadlocks and rollback bypasses in Gate S2:

1. **KV-Cache Reservation Confiscation (`F1`, Blocker):** Pricing 100% of `SAS`'s continuous prompt history at the *uncached* rate during pre-call `BudgetLedger` reservation starves `SAS` on `LOW`/`MEDIUM` tiers when 40–65% of its USD budget is still unspent—turning `SAS`'s natural continuous-context KV-cache advantage into a premature-termination penalty.
2. **Covert Mock-Mode Gradient Asymmetry (`F2`, Blocker):** `MASGuidedArm` pre-computes `SensitivityEngine` gradients in Python and injects them into worker prompts, whereas `MockLLMClient` only uses gradient updates *"if and only if gradient values appear in the conversation messages"* without actively invoking `run_adjoint` or `run_coarse` when available in `SAS`'s `tool_schemas`—condemning `SAS` to blind `0.45`-noise perturbations in `--mode mock` despite zero arm-name strings in `mock_policy.py`.
3. **Non-Telescoping Thermal Energy Residual & Newton Precision Floor (`F3`, Blocker):** `netflow`'s `energy_residual` uses unsigned `+\sum Q_heat` (breaking conservation on seeds 104–105 under `INVERTED_HEATER_POLARITY` and creating a two-branch `MergeGate` deadlock), leaves $E_{\text{in}}, E_{\text{out}}$ exposed to an $O(\varepsilon_q) \sim 10^{-5}$ upwind-smoothing mismatch that fails the `< 1e-9` `FIXED` check, and stops Newton at $\|R\|_\infty < 10^{-11}$ (too loose for `< 1e-6` central finite differences at $h = 10^{-6}, 10^{-7}$).
4. **MVCC Auto-Merge Across `revert()` Barriers & Faulty Baseline in `ChaosSuite` (`F4`, Blocker):** Because `revert()` appends a child commit without marking a rollback barrier, an in-flight worker anchored at a reverted commit auto-merges onto `main` and passes `MergeGate` (which validates claims against `base_state`), breaking Chaos Scenario 4 (`STALE_CACHE_CONTAMINATION`). Simultaneously, `ChaosSuite` initializes `main` from un-repaired `NetFlowEnv.initial_state()` (already failing conservation), making `main_invariant_ok` fail even when 100% of attacks are rejected, and `MergeGate` lacks a monotonic fault-recovery rule when `initial_state()` contains multi-branch dynamic faults (e.g. `ressim`).

All brief-level fixes (`F1`–`F12`) have been applied surgically to `docs/briefs/task-01.md`..`task-14.md`. Plan-level recommendations (without modifying `docs/PLAN.md` or `docs/LEDGER.md`) are recorded in §3 below.

---

## 1. Numbered Findings (Severity-Ranked)

### `F1` — `Blocker` (Axis 1: Budget-Parity & KV-Cache Fairness)
**Uncached Pre-Call Input Reservation & Unclamped Generation Window Confiscate `SAS`'s Continuous KV-Cache Budget**

- **Location:**
  - `docs/briefs/task-02.md` §3.3 (`BudgetLedger.reserve_llm`) & §5
  - `docs/briefs/task-10.md` §3.2 (`tokenize_deterministic`), §3.3 (`LLMClient.complete`) & §5
  - `docs/briefs/task-11.md` §3.2 (`EnvToolBox`), §3.3 (`SASArm`) & §5
- **Concrete Failure Mode / Loophole:**
  `LLMClient.complete` reserves `max_input_tokens_uncached = int(prompt_tokens * 1.05) + 16` (100% priced at `input_uncached_per_1m_usd`) plus full `max_output_tokens (1024) + max_thinking_tokens (512)`, and `BudgetLedger.reserve_llm` offers no `min_input_tokens_cached` field. When `SAS` reaches ~16,000 continuous context tokens (~90% prefix-cached at a 10x discount under `pricing.toml`), the actual turn cost on `mock-frontier-v1` / `claude-sonnet-4` is `~$0.012–$0.016`, yet `reserve_llm` demands `$0.055–$0.073` upfront. Under `LOW` (`max_usd = $0.08`), `SAS` is killed by `BudgetExhaustedError` at `$0.026–$0.045` realized spend (33–56% utilization), directly violating `01-swarm-benchmark-spec.md` §2 Rule 2 (*"`SAS` retains its natural continuous-context KV-cache advantage"*). In addition, `tokenize_deterministic`'s coarse word-splitting undercounts numeric BPE subwords by 25–40% in `--mode live` (risking post-settle overdrafts under a `1.05x` factor), and unclamped `max_output_tokens + max_thinking_tokens` wastes every arm's final `$0.015–$0.023` budget tail.
- **Surgical Fix:**
  1. Add `min_input_tokens_cached: int = 0` to `BudgetLedger.reserve_llm` (`task-02.md` §3.3) so guaranteed cached prefix tokens reserve at `input_cached_per_1m_usd`.
  2. In `task-10.md` §3.2–3.3, split identifiers/numbers into `<= 4`-char BPE-density chunks in `tokenize_deterministic`; add `LLMClient.estimate_guaranteed_cached_tokens(request) -> int` returning the exact deterministic LCP cached count in `MockLLMClient`/`ReplayLLMClient` (0% phantom over-reservation, 0% overdraft risk) and `0` with a `1.20x` uncached input buffer in `LiveLLMClient` (protecting against cold-replica cache misses); and dynamically clamp `(effective_max_output_tokens, effective_max_thinking_tokens)` to fit remaining budget whenever `remaining_usd` covers input reservation plus at least `min_viable_output_tokens = 64`.
  3. In `task-11.md` §3.2–3.3 & §5, require `EnvToolBox` to return compact JSON state summaries/deltas rather than redundant unchanged arrays, and assert non-starvation budget utilization for `SAS` on `LOW` tier.

---

### `F2` — `Blocker` (Axis 2: Non-Circular Mock Mode vs. Live Validity)
**Asymmetric Gradient Availability in `MockLLMClient` Covertly Handicaps `SAS` Unless Mock Policy Actively Invokes `run_adjoint` and `run_coarse`**

- **Location:**
  - `docs/briefs/task-10.md` §3.4 (`MockLLMClient`, `MockAgentCapability`) & §5
  - `docs/briefs/task-13.md` §3.2 (Gates S4–S5), §3.3 & §5
  - `docs/briefs/task-14.md` §3.2 (`SUMMARY.md`), §5 & §6
- **Concrete Failure Mode / Loophole:**
  In `task-12.md` §3.2, `MASGuidedArm` invokes `SensitivityEngine.compute` in Python and injects `param_gradients` directly into each active worker's prompt messages. Meanwhile, `task-10.md` §3.4 specifies that `MockLLMClient` computes low-noise gradient updates (`grad_step_noise_std = 0.12`) *"if and only if gradient values appear in the conversation messages"*, otherwise falling back to blind heuristic perturbations (`unguided_step_noise_std = 0.45`), without specifying that `MockLLMClient` actively invokes `run_adjoint` (when exposed in `request.tool_schemas`, as in Gate S4 `SAS`) or `run_coarse` directional probes (when `run_adjoint` is disabled, as in Gate S5 `SAS`). That creates a circular benchmark trap: `mock_policy.py` passes the AST grep for `"MAS-Guided"` / `"SAS"`, yet `SAS` never calls its own sensitivity tools and loses by construction! Furthermore, if `swarmbench gate --gate all --mode mock` returns a shell failure exit code whenever `CALIBRATE` head-to-head emits `FAIL (SAS_WINS)`, implementers are incentivized to tune `MockAgentCapability` hyperparameters until `MAS-Guided` wins in mock mode.
- **Surgical Fix:**
  1. In `task-10.md` §3.4 & §5, require `MockLLMClient` (identically for any caller) to invoke `run_adjoint` whenever `run_adjoint` is in `request.tool_schemas` and no fresh gradient for the current post-defect state is in `request.messages`, and to invoke `run_coarse` directional probes when `run_adjoint` is absent (`exact_adjoint_enabled=False`) and no sensitivity estimate is in `request.messages`; add `test_mock_policy_invokes_sensitivity_tools_without_harness_injection`; and explicitly forbid tuning `MockAgentCapability` to manufacture a mock `MAS-Guided` win.
  2. In `task-13.md` §3.2–3.3 & §5 and `task-14.md` §3.2 & §6, prefix Gate S4/S5 report titles/headlines and `SUMMARY.md` verdict rows with `[MOCK_MECHANICS]` vs. `[LIVE_LLM_MEASURED]`, ensure `swarmbench gate` exits `0` in `--mode mock` whenever all `FIXED` mechanics invariants pass and reports write cleanly (unless `--strict-calibrate` is passed), and state explicitly that `FAIL (SAS_WINS)` in `MOCK_MECHANICS` is a valid, honest completion result that MUST NOT be suppressed or tuned away.

---

### `F3` — `Blocker` (Axis 3: Physics & Gradient Rigor)
**Non-Telescoping `energy_residual`, Unsigned Heater Source, and `1e-11` Newton Stopping Tolerance Break Conservation and `< 1e-6` Central FD Verification in `netflow`**

- **Location:**
  - `docs/briefs/task-08.md` §3.2 (lines 70–80) & §3.3
  - `docs/briefs/task-06.md` §5 (`CoupledNonlinearTestEnv`)
- **Concrete Failure Mode / Loophole:**
  1. **Unsigned heater term deadlocks seeds 104–105:** `task-08.md` §3.2 line 72 defines nodal energy balance $R^{(T)}_i$ with signed $-\pi_{\text{heat}, i} Q_{\text{heat}, i}$ ($\pi_{\text{heat}, i} = -1$ under `INVERTED_HEATER_POLARITY` on seeds 104–105), but line 75 defines `energy_residual` with unsigned $+\sum Q_{\text{heat}}$. That turns `INVERTED_HEATER_POLARITY` into a conservation-breaking defect (`energy_residual > 0.5`), creating *two* simultaneous conservation-breaking defects across distinct sub-networks on seeds 104–105 and deadlocking single-branch `MergeGate` commits.
  2. **Boundary enthalpy flux mismatch breaks `< 1e-9` conservation:** Summing $R^{(T)}_i + c_p T_i R^{(p)}_i$ over $i = 1..19$ telescopes to the regularized upwind enthalpy flux $F^{(E)}_e = c_p(q_e^+ T_{u_e} - q_e^- T_{v_e})$, *not* unregularized $c_p q_e T_0$. Leaving $E_{\text{in}}, E_{\text{out}}$ undefined causes an $O(\varepsilon_q) \sim 10^{-5}$ mismatch at node 0 that violates `Task 08` §4's `energy_residual < 1e-9` (`FIXED`) requirement.
  3. **Newton truncation noise exceeds `< 1e-6` central FD budget:** Stopping Newton at $\|R\|_\infty < 10^{-11}$ produces objective truncation jitter $\delta J \sim \|\lambda\| \|R\| \approx 10^{-10}$; divided by $2h = 2 \times 10^{-6}$ (or $2 \times 10^{-7}$), finite-difference noise reaches $5 \times 10^{-5}$ to $5 \times 10^{-4}$, failing `< 1e-6` 3-step central FD verification on moderate-sensitivity conductances.
- **Surgical Fix:**
  1. In `task-08.md` §3.2–3.3, define exact conservative boundary enthalpy fluxes $F^{(E)}_e = c_p(q_e^+ T_{u_e} - q_e^- T_{v_e})$, $E_{\text{in}} = \sum_{e: u_e=0} F^{(E)}_e - \sum_{e: v_e=0} F^{(E)}_e$, $E_{\text{out}} = \sum_{i=1}^{19} c_p (d_i(p_i) + q_{\text{out}, i}(p_i)) T_i$, signed $Q_{\text{heat,net}} = \sum_{i=1}^{19} \pi_{\text{heat}, i} Q_{\text{heat}, i}$, and $Q_{\text{loss,tot}} = \sum_{i=1}^{19} h_{\text{loss}, i}(T_i - T_{\text{amb}})$ (yielding the exact discrete identity $E_{\text{in}} - E_{\text{out}} + Q_{\text{heat,net}} - Q_{\text{loss,tot}} \equiv -\sum_{i=1}^{19}(R^{(T)}_i + c_p T_i R^{(p)}_i)$); tighten Newton convergence to $\|R\|_\infty < 10^{-13}$ and $\|\Delta x\|_\infty < 10^{-13}$; and forbid silent input clipping inside `solve_coupled_network`.
  2. Tighten `CoupledNonlinearTestEnv`'s implicit solver residual tolerance in `task-06.md` §5 to `< 1e-13` for identical FD rigor.

---

### `F4` — `Blocker` (Axis 4: MVCC & MergeGate Soundness)
**Auto-Merge Across `revert()` Rollback Barriers, ABA Endpoint Blindness, Unhandled `CAS_MISMATCH`, Faulty `ChaosSuite` Baseline, and Multi-Fault Initial Recovery Deadlock**

- **Location:**
  - `docs/briefs/task-04.md` §3.1–3.3 (`CommitRecord`, `TypedStateStore.commit`, `revert`) & §5
  - `docs/briefs/task-05.md` §3.3 (`MergeGate.verify`) & §5
  - `docs/briefs/task-08.md` §3.5 & §5
  - `docs/briefs/task-09.md` §3.2 (`ChaosSuite`) & §5
  - `docs/briefs/task-11.md` §3.1 (`ArmRunResult.corrupted_commits`) & `docs/briefs/task-12.md` §3.1
- **Concrete Failure Mode / Loophole:**
  1. **Stale pre-revert auto-merge bypasses Gate S2 Scenario 4:** `TypedStateStore.revert(C0)` appends `C2` as a child of `C1`. When a stale worker later submits a disjoint patch anchored at `base_commit = C1` with cached `claimed_state_hash` and `claim_metrics` from rolled-back `C1`, `C1` remains an ancestor of `C2`, so `TypedStateStore.commit` auto-merges it (`is_auto_merge=True`) and `MergeGate.verify` validates both `claimed_state_hash` and `claim_metrics` against `apply_patch_pure(base_state=state(C1), patch)`—accepting the stale pre-revert contamination onto `main`!
  2. **ABA conflict blindness & uncaught `CAS_MISMATCH`:** `touched_keys_between(base_state, head_state)` compares only endpoint values (missing `A -> B -> A` intermediate edits along `base_commit -> ... -> head`), and `ConflictDetail.code` declares `"CAS_MISMATCH"` while `apply_patch_pure` raises an unhandled `PatchApplicationError` instead of `commit()` returning a structured `CONFLICT` outcome.
  3. **Faulty `ChaosSuite` initial `main`:** `ChaosSuite` runs on `NetFlowEnv(seed)` whose raw `initial_state()` *already* fails conservation (`SILENT_UNIT_SCALE_DROP`). Rejecting 100% of attacks leaves `main` at `initial_state()`, causing `score_final_oracle(main).invariants_passed` (`main_invariant_ok`) to be `False` on every trial!
  4. **Multi-fault startup deadlock & `corrupted_commits` miscount:** When an instance's `initial_state()` starts with two dynamic faults across distinct branches (e.g. `ressim` `SILENT_MINPV_DROP` + `CONTROL_BACKFLOW_DEFECT`), unconditional rejection on `candidate_state` rejects every valid single-branch repair patch; and counting an intermediate partial-repair commit on an initially 2-fault state as a `corrupted_commit` falsely penalizes legitimate monotonic repair.
- **Surgical Fix:**
  1. In `task-04.md` §3.1–3.3 & §5: Store `touched_keys: tuple[str, ...]` on `CommitRecord`; compute `main_keys` as the union of `touched_keys` across all commits along `base_commit -> ... -> head`; treat any intervening `is_revert=True` commit whose rollback target precedes `patch.base_commit` as a rollback barrier returning `CommitOutcome(status="STALE_BASE", conflict=ConflictDetail(code="STALE_BASE_COMMIT", ...))`; and return `CommitOutcome(status="CONFLICT", conflict=ConflictDetail(code="CAS_MISMATCH", ...))` on `expected_old_value` mismatch (with unit tests for both rollback-barrier rejection and `CAS_MISMATCH`).
  2. In `task-05.md` §3.3 & §5: Enforce 100% strict dynamic rejection whenever `head_state` satisfies dynamic invariants (`0` regressions ever permitted); when `head_state` itself initially violates dynamic invariants, permit monotonic fault-recovery commits iff static checks and `CLAIM_MISMATCH` pass, zero new bound violations appear, no residual worsens (`<= head_residual + 1e-12`), and at least one active bound violation clears or an above-tolerance conservation residual drops by `>= 50%` (or `< conservation_tol`). Also add `require_claim_metrics: bool = False` (enabled in strict/chaos claim checks so empty `claim_metrics={}` cannot bypass anti-lie verification).
  3. In `task-08.md` §3.5 & §5, `task-09.md` §3.2 & §5, `task-11.md` §3.1, and `task-12.md` §3.1: Verify on `netflow` seeds `101..105` that repairing `unit_scale` immediately satisfies `dynamic_bounds_ok == True`; initialize each `ChaosSuite` trial's `main` state from a clean invariant-passing baseline state; and define `corrupted_commits` precisely as commits landing on `main` that introduce or worsen any invariant violation, drop a required key, or accept fabricated claims.

---

### `F5` — `Major` (Axis 1 & Axis 3: Sub-Cap Enforcement, `MergeGate` Commit Reserve, & Tier-2 Screening Overhead)
**Missing `ScopedBudgetLedger` Sub-Cap Enforcement, Unreserved Final-Commit `MergeGate` Solver Unit, and Unbounded Tier-2 Full-FD Screening Cost**

- **Location:**
  - `docs/briefs/task-02.md` §3.3 (`BudgetLedger`) & §5
  - `docs/briefs/task-06.md` §3.2 (`SensitivityEngine`)
  - `docs/briefs/task-07.md` §3.1 (`SchedulerConfig`, `CreditScheduler.allocate_round`)
  - `docs/briefs/task-12.md` §3.1 (`MASTypedGateArm`) & §3.2 (`MASGuidedArm`)
- **Concrete Failure Mode / Loophole:**
  1. `Task 11` and `Task 12` state that workers operate within per-worker sub-caps (`tranche / 4` or `BranchGrant`), yet `BudgetLedger` (`Task 02`) provides no thread-safe sub-cap view delegating to the central ledger, and `MergeGate` (`1.0` SU) bills the root ledger directly—allowing a branch that spent 100% of its solver grant on `run_forward` to fail closed with `BUDGET_EXHAUSTED` during `MergeGate.verify` on the final tranche, or a spammy branch to burn `3.0` unbudgeted `MergeGate` solver units outside its grant.
  2. In `task-06.md` §3.2, `COARSE_FD` runs *"full per-parameter central FD when budget permits"*. Across 40 `netflow` variables, one full central FD pass bills `2 * 40 * 0.25 = 20.0` SU—consuming **83% of `LOW` (`24.0` SU)** on Round 0 and **67% of `MEDIUM` (`60.0` SU)** across two refreshes, starving `MAS-Guided-T2` workers in Gate S5.
- **Surgical Fix:**
  1. Add `BudgetLedger.scoped(sub_cap: BudgetCap) -> ScopedBudgetLedger` in `task-02.md` §3.3 & §5 enforcing the local sub-cap while delegating atomically to the root `BudgetLedger` and single `ledger.jsonl`.
  2. In `task-07.md` §3.1 and `task-12.md` §3.1–3.2, enforce each worker's tool calls *and* its `MergeGate` commit verification through its round `ScopedBudgetLedger` (setting `min_branch_solver_grant = 2.0` SU whenever `avail_su >= 2.0` so every granted branch can afford `>= 1` exploration solve + `1.0` SU `MergeGate` replay).
  3. In `task-06.md` §3.2, add `max_budget_fraction: float = 0.15` (and `full_per_param_fd: bool = False`) to `SensitivityEngine` so Tier-2 runtime screening uses `<= 15%` of remaining solver units per refresh via directional branch-subspace perturbations (`~2.25–4.5` SU), while exact proxy-gradient unit tests opt into `full_per_param_fd=True, max_budget_fraction=1.0`.

---

### `F6` — `Major` (Axis 1: Baseline Fairness & Solver Call Instrumentation)
**`SAS` Sudden-Death Handicap on Mid-Step `BudgetExhaustedError` & Potential `call_counts` Drift in `score_final_oracle` / `MAS-Prose` Telemetry**

- **Location:**
  - `docs/briefs/task-06.md` §3.1 (`EngineeringEnv.score_final_oracle`)
  - `docs/briefs/task-11.md` §3.3 (`SASArm`) & §3.4 (`MASProseArm`)
- **Concrete Failure Mode / Loophole:**
  1. `task-11.md` §3.3 says `SAS` submits *"its current/best state"* upon `BudgetExhaustedError`. If budget runs out right after an unverified exploratory `apply_edit` before `run_forward` executes, returning `current_state` causes fail-closed `0.0` oracle scoring even when `SAS` already self-verified a high-scoring valid state via billed `run_forward` calls (whereas `MAS-TypedGate`/`MAS-Guided` always return last verified `head_state`).
  2. If `EngineeringEnv.score_final_oracle` increments `_forward_call_count`, Gate S1's `sum(env_call_counts.values()) == budget_snapshot.total_solver_calls` fails on every run; and if `MAS-Prose` computes `corrupted_commits` during the run via `evaluate_forward`, `MAS-Prose` is unfairly billed `1.0` SU per write for a verification gate it is forbidden to use.
- **Surgical Fix:**
  1. In `task-06.md` §3.1, mandate that `score_final_oracle` uses an internal unbilled physics evaluation that NEVER increments `self._forward_call_count` and is NEVER exposed as an agent tool.
  2. In `task-11.md` §3.3–3.4, specify unconditionally that `SASArm` returns `best_verified_state` whenever at least one billed `run_forward`/`run_adjoint` call satisfied public invariants (else `current_state`), and that `MASProseArm` computes `corrupted_commits` strictly post-run over recorded workspace snapshots via `score_final_oracle` (zero ledger charge, zero `call_counts` increment, zero feedback to agents).

---

### `F7` — `Major` (Axis 5: Statistical Rigor & Anti-Gaming)
**Boolean `is_coordination` Asymmetry Allows Gate S3 (`>= 60%` Coordination Token Reduction) to Pass by Flag Fiat**

- **Location:**
  - `docs/briefs/task-02.md` §3.1 (`LedgerEntry`) & §3.3 (`BudgetLedger.settle_llm`)
  - `docs/briefs/task-11.md` §3.4 (`MASProseArm`)
  - `docs/briefs/task-12.md` §3.1–3.2 & §5
  - `docs/briefs/task-13.md` §3.2 (Gate S3)
- **Concrete Failure Mode / Loophole:**
  `BudgetLedger` counts `coordination_tokens` solely via a whole-call boolean `is_coordination`. `MAS-Prose` marks orchestrator, judge, *and* full worker handoff turns `is_coordination=True`, while `task-12.md` §3.1 allows `MAS-TypedGate` to mark all worker turns `is_coordination=False`, yielding `coordination_token_share == 0.0` (`100%` reduction) by boolean-tag asymmetry regardless of actual `StatePatch` and `GateRejection` JSON token volume! Gate S3 also lacks a fail-closed guard if `mean_share_prose <= 0.0`.
- **Surgical Fix:**
  1. Add `coordination_subtokens: int | None = None` to `BudgetLedger.settle_llm` and `coordination_tokens: int = 0` on `LedgerEntry` (`task-02.md` §3.1 & §3.3), defaulting to `usage.total_tokens` when `is_coordination=True` and `coordination_subtokens is None`, or recording exact validated subtoken counts on mixed worker turns.
  2. Measure coordination tokens symmetrically across `MAS-Prose`, `MAS-TypedGate`, and `MAS-Guided` (`task-11.md` §3.4, `task-12.md` §3.1–3.2 & §5, `task-13.md` §3.2): 100% of dedicated `orchestrator`/`judge` calls PLUS exact tokenized inter-agent/shared-state handoff payloads on worker turns (prose briefs + worker prose summaries in `MAS-Prose`; JSON branch dispatch/sensitivity headers + serialized `StatePatch` + `GateRejection`/`ConflictDetail` payloads in `MAS-TypedGate`/`MAS-Guided`). Assert `typed.coordination_token_share > 0.0` and fail closed if `prose.coordination_token_share <= 0.0`.

---

### `F8` — `Major` (Axis 5: Statistical Rigor & Anti-Gaming)
**Gate S4/S5 Verdict Rule Ignores Paired Bootstrap CIs (`PASS WITH DIFFICULTY`), Risks Seed Misalignment, Omits Default Track-1 Status, and Lacks Held-Out Seed Generalization Check**

- **Location:**
  - `docs/briefs/task-03.md` §3.2 (`stats.py`) & §3.4 (`claims.py`)
  - `docs/briefs/task-08.md` §3.5 (`instances.py`)
  - `docs/briefs/task-09.md` §3.1 (`instances.py`)
  - `docs/briefs/task-13.md` §3.1, §3.2 (Gates S4–S5) & §5
- **Concrete Failure Mode / Loophole:**
  1. `Task 13` awards an unqualified `PASS` on Gate S4/S5 `CALIBRATE` checks whenever `mean(MAS-Guided) > mean(SAS)` (even by `+0.01` driven by 1 outlier seed when the 95% paired bootstrap CI spans negative values), leaving `Task 03`'s `CheckStatus.MARGINAL` / `GateVerdict.PASS_WITH_DIFFICULTY` unused.
  2. `paired_bootstrap_ci(x, y)` takes unkeyed positional sequences, risking silent seed-order misalignment across parallel runs.
  3. `Task 13` defaults `track="netflow"` instead of `"both"`, omitting Track 1 (`ressim` or `RESSIM_NOT_INSTALLED`) on default gate runs, and `Task 03`'s `run_honesty_firewall` checks `gate-s*.md` parity but does not verify `SUMMARY.md` / `summary.json` parity against `gate-s1..s5.json`.
  4. `Task 13`'s seed-isolation test only greps for literal `(101..105)` strings without blocking private env-attribute introspection or running an out-of-sample held-out seed (`seed=9001`), which also requires `Task 08`/`09` `instances.py` to support arbitrary integer seeds procedurally.
- **Surgical Fix:**
  1. In `task-03.md` §3.2 & §3.4, add `paired_bootstrap_ci_by_seed(x_by_seed, y_by_seed, ...)` validating identical seed key sets aligned in sorted seed order, and extend `run_honesty_firewall` to verify `SUMMARY.md` and `summary.json` verdict + `execution_mode` parity against all `gate-s*.json` reports when present.
  2. In `task-08.md` §3.5 and `task-09.md` §3.1, require procedural deterministic instance generation from `np.random.default_rng(seed)` for any integer `seed` (`101..105` and `201..205` remain the frozen benchmark evaluation sets).
  3. In `task-13.md` §3.1–3.2 & §5, default `track="both"` on S4/S5 (evaluating Track 1 fail-closed when `ressim` is installed or recording `SKIPPED` with `RESSIM_NOT_INSTALLED`); grade `CALIBRATE` head-to-head checks as `FAIL` (`SAS_WINS` vs `SAS`) when `mean_diff <= 0.0`, `MARGINAL` (`PASS WITH DIFFICULTY`) when `mean_diff > 0.0` and `ci_low <= 0.0`, and `PASS` only when `mean_diff > 0.0` and `ci_low > 0.0`; and extend `test_seed_isolation...` with AST checks forbidding private ground-truth attribute access plus a functional run on unseen held-out `seed=9001`.

---

### `F9` — `Major` (Axis 6: Sequencing & Forward-Dependency Risk)
**`Task 09` (`ChaosSuite`) Omits Direct `Task 02`/`Task 07` Dependencies and Risks Divergent `MutableWorkspace` Duplication with `Task 11`**

- **Location:**
  - `docs/briefs/task-04.md` §2 & §3.4
  - `docs/briefs/task-09.md` Header & §3.2 (`ChaosSuite`)
  - `docs/briefs/task-11.md` §3.4 (`MASProseArm`)
- **Concrete Failure Mode / Loophole:**
  `ChaosSuite` (`Task 09`) evaluates `MAS-Prose` (`MutableWorkspace`), `MAS-TypedGate` (`TypedStateStore` + `MergeGate`), and `MAS-Guided` (`TypedStateStore` + `MergeGate` + `CreditScheduler`), yet `task-09.md` omits `Task 02` (`BudgetLedger`) and `Task 07` (`CreditScheduler`) from its `Dependencies` header. In addition, both `Task 09` and `Task 11` define an unguarded `MutableWorkspace`; if implemented separately, Gate S2 (`ChaosSuite`) tests a throwaway stub rather than the actual `MutableWorkspace` used by `MAS-Prose`.
- **Surgical Fix:**
  1. Define the shared lock-free `MutableWorkspace` baseline container once in `Task 04` (`src/swarmbench/state/mutable.py`, re-exported from `swarmbench.state`)—which both `Task 09` and `Task 11` already depend on!
  2. Add `Task 02` and `Task 07` to `task-09.md`'s `Dependencies` header, wire `ChaosSuite` to `swarmbench.state.MutableWorkspace`, `TypedStateStore`, `MergeGate`, and `CreditScheduler`, and require `MASProseArm` in `task-11.md` §3.4 to import `MutableWorkspace` from `swarmbench.state`. (See §3 below for the corresponding `T07 -> T09` recommendation on `docs/PLAN.md`.)

---

### `F10` — `Major` (Axis 6: Test-Strength & Non-Vacuity Risks)
**Acceptance Tests Across Tasks 02, 06, 08, 11, 12, and 13 Can Pass Vacuously Without Hitting Caps, Verifying Dimensionless Coupling, Triggering Worker Gate Rejections, or Exercising Cached Pricing**

- **Location:**
  - `docs/briefs/task-02.md` §5 (`test_concurrent_workers_zero_overdraft_stress`)
  - `docs/briefs/task-06.md` §3.2 & §5 (`verify_gradient_central_fd`, tests 1 & 7)
  - `docs/briefs/task-08.md` §4 & §5 (`test_nontrivial_cross_subnet_coupling_breaks_1d_separability`)
  - `docs/briefs/task-11.md` §5 (test 6)
  - `docs/briefs/task-12.md` §5 (add worker gate-rejection test & strengthen test 7)
  - `docs/briefs/task-13.md` §3.2 (Gate S1 `exact_cached_pricing_arithmetic`)
- **Concrete Failure Mode / Loophole:**
  1. `Task 02` test 4 can pass if 8 threads submit tiny charges whose sum stays below `BudgetCap`, never exercising concurrent `BudgetExhaustedError` contention.
  2. `Task 06` `verify_gradient_central_fd` checks `min_{h} rel_err_k(h) < 1e-6` without requiring consistency at a second step size or non-zero active gradients, and test 7 does not assert all 4 allowed `0.25`-SU evaluations ran before hitting the `1.0`-SU cap.
  3. `Task 08` test 4 checks unnormalized $|\partial^2 J / \partial g_{S_a} \partial g_{S_b}| > 10^{-3}$ (scale-dependent) without checking normalized block Hessian ratio or thermal-to-hydraulic coupling ($\partial q / \partial T \ne 0$).
  4. `Task 11` test 6 and `Task 12` test 7 do not assert `total_llm_calls >= 1` before `BUDGET_EXHAUSTED`, and `Task 12` lacks an integration test proving `gate_audit.jsonl` actually records `>= 1` rejected slipping patch (`accepted == False`) during an arm run while keeping `main` clean.
  5. `Task 13` Gate S1 `exact_cached_pricing_arithmetic` does not assert `total_tokens_cached > 0`, permitting a vacuous pass with zero cached tokens.
- **Surgical Fix:**
  Strengthen each cited test: require `>= 3x` cap demand + `>= 1` `BudgetExhaustedError` + `>= 70%` cap utilization in `Task 02` test 4; require non-zero active gradient check, `< 1e-5` consistency at `>= 2` step sizes alongside `< 1e-6` best-step accuracy, and `spent_solver_units == 1.0` in `Task 06`; require dimensionless off-diagonal Hessian block ratio $\|H_{ab}\|_F / \sqrt{\|H_{aa}\|_F \|H_{bb}\|_F} \ge 0.05$ across `>= 3` subnet pairs plus explicit $\partial q / \partial T \ne 0$ verification in `Task 08`; require `total_llm_calls >= 1` in `Task 11`/`12` tiny-budget tests plus `test_proposed_arms_reject_slipping_worker_patches_and_keep_main_clean` in `Task 12`; and assert `total_tokens_cached > 0` on `SAS` in `Task 13` Gate S1.

---

### `F11` — `Minor` (Axis 6: Test Hygiene)
**`Task 01` Runtime License Check Could False-Positive on `matplotlib`'s `"GPL-compatible"` PSF License Prose**

- **Location:** `docs/briefs/task-01.md` §5 (`test_no_gpl_runtime_dependencies`)
- **Concrete Failure Mode / Loophole:** `matplotlib`'s PSF-based license text contains the substring `"GPL-compatible"`; a naive case-insensitive substring check excluding only `"Not GPL"` risks false-failing on `matplotlib` or misparsing SPDX `OR` dual-license expressions.
- **Surgical Fix:** Update `task-01.md` §5 test 3 to strip `"gpl-compatible"` / `"not gpl"` phrases and evaluate SPDX `OR` expressions (accepting dual licenses with a permissive `MIT`/`BSD`/`Apache-2.0`/`PSF-2.0`/`MPL-2.0` branch while flagging any mandatory `GPL`/`LGPL`/`AGPL` license).

---

### `F12` — `Minor` (Axis 4: Schema & Pydantic Hygiene)
**Mutable Dict Default on `GateDecision` & Unchecked Duplicate Keys Within a Single `StatePatch`**

- **Location:**
  - `docs/briefs/task-04.md` §3.1 (`StatePatch`)
  - `docs/briefs/task-05.md` §3.1 (`GateDecision`)
- **Concrete Failure Mode / Loophole:** `GateDecision` uses `verified_metrics: dict[str, float] = {}` instead of `Field(default_factory=dict)`, and `StatePatch.ops` does not forbid duplicate/contradictory `PatchOp`s targeting the same `qualified_key()` inside one patch.
- **Surgical Fix:** Use `Field(default_factory=dict)` on `GateDecision.verified_metrics` in `task-05.md` §3.1, and validate uniqueness of `op.qualified_key()` across `StatePatch.ops` in `task-04.md` §3.1 & §5.

---

## 2. Applied Edits Table (`docs/briefs/task-01.md` .. `task-14.md`)

| Patched Brief File | Finding ID(s) | One-Line Summary of Applied Surgical Change |
|---|---|---|
| `docs/briefs/task-01.md` | `F11` | Hardened `test_no_gpl_runtime_dependencies` against `"GPL-compatible"` prose and SPDX `OR` dual-license false positives. |
| `docs/briefs/task-02.md` | `F1`, `F5`, `F7`, `F10` | Added `min_input_tokens_cached` to `reserve_llm`, `ScopedBudgetLedger` sub-caps, `coordination_subtokens`, and non-vacuous `>= 3x` contention assertions. |
| `docs/briefs/task-03.md` | `F8` | Added seed-key-aligned `paired_bootstrap_ci_by_seed` and extended `run_honesty_firewall` to verify `SUMMARY.md`/`summary.json` parity against `gate-s*.json`. |
| `docs/briefs/task-04.md` | `F4`, `F9`, `F12` | Added path-accumulated `touched_keys`, `revert()` rollback-barrier `STALE_BASE` enforcement, clean `CAS_MISMATCH` handling, unique patch-op keys, and shared `MutableWorkspace`. |
| `docs/briefs/task-05.md` | `F4`, `F12` | Added monotonic initial fault-recovery dynamic rule (keeping clean-head 100% strict), `require_claim_metrics` guard against empty claims, and `Field(default_factory=dict)`. |
| `docs/briefs/task-06.md` | `F3`, `F5`, `F6`, `F10` | Enforced zero `_forward_call_count` mutation in `score_final_oracle`, `max_budget_fraction=0.15` cap on Tier-2 runtime screening, `< 1e-13` fixture solve tol, and non-vacuous FD/cap checks. |
| `docs/briefs/task-07.md` | `F5` | Raised `min_branch_solver_grant` to `2.0` SU when `avail_su >= 2.0` so every granted branch affords exploration plus `1.0` SU `MergeGate` commit verification. |
| `docs/briefs/task-08.md` | `F3`, `F4`, `F8`, `F10` | Defined exact upwind boundary enthalpy fluxes & signed `Q_heat,net`, `< 1e-13` Newton tol, procedural arbitrary-seed generation, `dynamic_bounds_ok` post-unit-repair check, and normalized Hessian/thermal coupling tests. |
| `docs/briefs/task-09.md` | `F4`, `F8`, `F9` | Added `Task 02`/`Task 07` dependencies, procedural arbitrary-seed `ressim` generation, clean invariant-passing `ChaosSuite` initial `main` baseline, and shared `MutableWorkspace` wiring. |
| `docs/briefs/task-10.md` | `F1`, `F2` | Added subword BPE-density tokenization, deterministic cached-prefix reservation + output/thinking budget clamping, and active `run_adjoint`/`run_coarse` tool invocation in `MockLLMClient`. |
| `docs/briefs/task-11.md` | `F1`, `F4`, `F6`, `F7`, `F9`, `F10` | Enforced compact tool outputs, unambiguous `best_verified_state` return on `SAS` budget exhaustion, shared `MutableWorkspace` + post-run unbilled `corrupted_commits`, symmetric coordination subtokens, and non-vacuous cap tests. |
| `docs/briefs/task-12.md` | `F4`, `F5`, `F7`, `F10` | Routed worker exploration & `MergeGate` commits through `ScopedBudgetLedger`, symmetric non-zero coordination payload subtokens, precise `corrupted_commits` semantics, and slipping-worker rejection integration test. |
| `docs/briefs/task-13.md` | `F2`, `F7`, `F8`, `F10` | Added CI-gated `PASS` vs `PASS WITH DIFFICULTY` (`MARGINAL` when `ci_low <= 0`), default `track="both"`, `[MOCK_MECHANICS]` headlines & honest mock exit handling, non-zero cached-token check, and held-out `seed=9001` isolation test. |
| `docs/briefs/task-14.md` | `F2` | Stamped explicit `[MOCK_MECHANICS]` / `[LIVE_LLM_MEASURED]` tags in `SUMMARY.md` headlines/verdict rows and documented preservation of honest `FAIL (SAS_WINS)` mock outcomes. |

---

## 3. Plan-Level & Deviation-Log Recommendations (Non-Brief Files Untouched)

Per review bounds, `01-swarm-benchmark-spec.md`, `docs/PLAN.md`, and `docs/LEDGER.md` were not modified. Orchestrators executing the implementation run should note two minor plan/deviation alignments already enforced inside the patched briefs:
1. **`docs/PLAN.md` §3 & §5 (`Task 09` DAG Edge):** Schedule `Task 09` after `Task 07` (`T07 -> T09`), matching the patched `Dependencies` header in `docs/briefs/task-09.md` (`F9`), so `ChaosSuite` integrates the real `CreditScheduler` directly.
2. **`docs/DEVIATIONS.md` C4.3 (Pre-Call Reservation Formula):** The patched briefs (`F1`) refine C4.3 from 100%-uncached worst-case prompt reservation to guaranteed-cached-prefix reservation in deterministic mock/replay (and `1.20x` BPE-buffered uncached input in live mode) plus dynamic output/thinking token clamping near budget exhaustion—preserving strict `0` overdrafts while protecting `SAS`'s KV-cache budget parity.

---

## 4. Verdict

**Verdict:** `approve with fixes`

All 12 brief-level fixes (`F1`–`F12`) are applied directly in `docs/briefs/task-01.md` through `docs/briefs/task-14.md` and mapped 1-to-1 in §2 above. The plan is scientifically sound and ready for implementation.
