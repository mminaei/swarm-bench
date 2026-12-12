# Implementation Brief — Task 22: Uniform Budget-Driven Stopping, Stop Reasons, and Turn Recovery

- **Phase:** Fairness programme (see `docs/briefs/fairness-programme.md`), findings F1 and F2
- **Branch:** `task-22` from `main` `488b85e`
- **Dependencies:** Task 15 (C7 budget-driven rounds for `MAS-Guided`), Task 16 (truncation visibility + worker recovery substep), Task 18 (Gemini-3 recovery headroom)
- **Spec References:** §3 (`BudgetLedger` is the termination capsule), §6 (identical budgets and tool access), §4.3 (scheduler termination)

---

## 1. Verified Diagnosis

1. **Different ceilings per arm (F1).** The spec defines no step or round ceiling (see C7). Today:
   - `SASArm.run` loops `for _step in range(config.max_steps)` (`src/swarmbench/arms/sas.py` L157) → at most 40 LLM calls.
   - `MASProseArm.run` (`mas_prose.py` L260) and `MASTypedGateArm.run` (`mas_typed_gate.py` L615) use `max_rounds = max(1, config.max_steps // 4)` → 10 rounds.
   - `MASGuidedArm.run` is budget-driven with a `round_idx < config.max_steps` backstop → up to 40 rounds of several calls each.
   - Fitting the live t21 `SAS` per-step cost (`runs/live_5seed_t21/s10*/SAS/traces.jsonl`), 40 calls cost `$0.341–0.354`, i.e. the step cap would bind at `HIGH` (`$0.60`) with ~42% of USD unreachable. It never bound at `MEDIUM` (max 25 calls).
2. **Truncation ends `SAS` but not workers (F2).** In `sas.py` L188–202, a response without tool calls ends the run whenever the current state is already verified, regardless of `finish_reason`. A `MAX_TOKENS` truncation therefore terminates `SAS`, while `run_typed_worker_branch` (`mas_typed_gate.py` L288–293) treats an empty/truncated response as a recovery case (one extra call, `max_thinking_tokens=0`, `GEMINI3_RECOVERY_THINKING_HEADROOM` on Gemini-3). No `SAS` truncation occurred in t20/t21, but runs are longer at `HIGH`.
3. **No recorded stop reason.** `ArmRunResult.status` is only `COMPLETED` / `BUDGET_EXHAUSTED`, so reports cannot show *why* each arm stopped (budget, reservation refusal, finish, plateau, all branches terminal, backstop).

---

## 2. Scope of Fixes

### Fix 1 — One uniform safety backstop, no per-arm step/round ceilings
- `ArmConfig`: change `max_steps: int = 40` to `max_steps: int | None = None` and add `max_llm_calls: int = 400`.
  - `max_steps=None` (new default) means **no per-arm step/round cap**. An explicit integer keeps today's per-arm meaning, so existing tests that pass `max_steps` keep working unchanged.
  - `max_llm_calls` is the **only** default ceiling, identical for every arm, counted as LLM dispatches made by that run. It must be non-binding in normal runs; hitting it is reported (Fix 3), never silent.
- `SASArm`: loop until `finish`, budget exhaustion, the existing "verified state + genuine no-tool response" stop, or the backstop.
- `MASProseArm`, `MASTypedGateArm`: replace the fixed round count with a budget-driven loop using the **same stop rule as `MAS-Guided` (C7)**: stop on budget exhaustion, on `NO_PROGRESS_PLATEAU_ROUNDS` (= 2) consecutive rounds with no accepted/approved write, or on the backstop. Per-round tranche logic is unchanged.
- `MASGuidedArm`: replace `round_idx < config.max_steps` with the uniform backstop when `max_steps is None`.
- `benchmarks/gates/runner.py::execute_arm_run` and the `swarmbench` CLI: default `max_steps=None`.

### Fix 2 — Same truncation-recovery rule for `SAS` and workers
- Move the shared pieces into `src/swarmbench/arms/turns.py`: `is_empty_or_truncated(resp)` and `recovery_request(req, model_id)` (thinking `0`, Gemini-3 headroom via `is_gemini_mandatory_thinking_model`, generic nudge text).
- `run_typed_worker_branch` and `SASArm` both call these helpers. In `SAS`: an empty/`MAX_TOKENS` response triggers exactly one recovery call (no empty assistant message appended); only a non-truncated, non-empty response without tool calls may end the run via the existing verified-state check.

### Fix 3 — `stop_reason` on every result
- Add `stop_reason: str` to `ArmRunResult` with values: `"budget_spent"`, `"reservation_refused"`, `"finish"`, `"no_progress"`, `"all_branches_terminal"`, `"no_fundable_grant"`, `"backstop"`. Populate in all five arms. Persist it in `config.json`/run summaries. `status` semantics are unchanged.

---

## 3. Binding Fairness Rules

- Standing rules in `docs/briefs/fairness-programme.md` apply.
- Do not change any arm's decision logic beyond the loop bound, the recovery helper, and `stop_reason` bookkeeping.
- Record **DEVIATIONS C8**: spec defines no step/round ceiling for any arm; per-arm ceilings removed; one uniform `max_llm_calls` safety backstop retained and reported when hit; explicit `max_steps` retained only for tests/back-compat.

---

## 4. Tests & Verification

1. New `tests/integration/test_task22_uniform_stopping.py`:
   - (i) `SAS` under a generous mock cap makes more than 40 LLM calls and stops with `stop_reason` in {`finish`, `budget_spent`, `reservation_refused`, `no_progress`}; zero overdraft.
   - (ii) `MAS-Prose` and `MAS-TypedGate` run more than 10 rounds under a generous cap and stop on budget or 2 no-progress rounds.
   - (iii) With `max_llm_calls=N` small, every arm stops at ≤ N dispatches with `stop_reason="backstop"`.
   - (iv) `SAS` given a scripted `MAX_TOKENS` empty response makes exactly one recovery call with `max_thinking_tokens=0` and continues; a genuine empty `STOP` response on a verified state still ends the run.
   - (v) `stop_reason` is populated for all five arms.
2. **$0 regression check:** replay all 10 runs in `runs/live_5seed_t21` with the new code (`max_steps=None`). Because no t21 run was bound by a step cap or truncation-on-SAS, all 10 must reproduce `final_state_hash`, composite, and `spent_usd` exactly. Any divergence is a STOP and report.
3. Full `pytest -q`, `ruff`, `mypy --strict src`; if an existing test depends on the implicit 40-step default, STOP and report.
4. Mock gates: `swarmbench gate --gate all --mode mock --out runs/task22_gates/reports --work-dir runs/task22_gates/work`. All `FIXED` checks must PASS. `CALIBRATE` verdicts are expected to move (e.g. `SAS` and Prose/TypedGate run longer at `HIGH`); record every verdict and metric verbatim against Task 21, including a per-arm `stop_reason` distribution.
5. No live LLM spend in this task.

## 5. Close
`docs/LEDGER.md` Task 22 row; commit on `task-22`; do not push or merge.
