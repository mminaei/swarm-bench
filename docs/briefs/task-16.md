# Implementation Brief — Task 16: Fix the `MAX_TOKENS` Truncation Chain

- **Phase:** Phase 5 follow-up (post Task 15)
- **Branch:** `task-16` (branched from `task-15` tip `34ee8d7`)
- **Dependencies:** `Task 10` (provider-agnostic LLM client & replay), `Task 12` (`MAS-TypedGate` & `MAS-Guided`), `Task 07` (`CreditScheduler`), `Task 15` (budget-driven rounds & gradient-gated worker tools)
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Binding Positioning & Anti-Gaming Rules), §3 (`BudgetLedger`), §4.3 (`CreditScheduler`), §6 (Four Experimental Arms — token/budget parity)
- **Live Evidence:** `runs/single_live_s101_t15` (`LIVE_LLM_MEASURED`, `gemini-3.8-flash`, `netflow`, seed 101, `MEDIUM` `$0.25 / 60.0 SU`, `max_steps=40`, `temperature=0.0`, `max_output_tokens=1024`, `max_thinking_tokens=512`)

---

## 1. Verified Diagnosis (Carbon Investigation from `runs/single_live_s101_t15`)

In the Task 15 live seed-101 rematch (`runs/single_live_s101_t15`), `SAS` scored `54.7734` (`$0.0847062` / `14.25 SU`, `3/3` defects repaired) while `MAS-Guided-T1` scored `25.9505` (`$0.0209115` / `9.0 SU`, `2/3` defects repaired, `0` coarse calls). All 3 empty `tool_calls` in `MAS-Guided-T1` (`seq=4, 5, 6` in `runs/single_live_s101_t15/MAS-Guided-T1/traces.jsonl`) came from `worker-subnet-0` in Rounds 1, 2, and 3:

| Round (`seq`) | `call_id` | `promptTokenCount` | `thoughtsTokenCount` | `candidatesTokenCount` | `thoughts + candidates` | `maxOutputTokens` | `finishReason` | `tool_calls` |
|---|---|---|---|---|---|---|---|---|
| R1 (`seq=4`) | `FIAba8jZG-6gz7IPrvjQyAI` | 1206 | 741 | 26 | 767 | 768 | `MAX_TOKENS` | `[]` |
| R2 (`seq=5`) | `HYAba43oNsPXz7IPweSdqAE` | 2071 | 734 | 30 | 764 | 768 | `MAX_TOKENS` | `[]` |
| R3 (`seq=6`) | `JIAba8q1BYK0qtsPkavpuAI` | 2935 | 736 | 28 | 764 | 768 | `MAX_TOKENS` | `[]` |

### Root-Cause Chain (Verified via Replay Hash Match & Raw Provider Payloads)

1. **Asymmetric worker token clamp (`768` vs `SAS`'s `1536`):** Although `config.json` sets `max_output_tokens=1024` and `max_thinking_tokens=512` (passed uncut by `SASArm` in `src/swarmbench/arms/sas.py` as `1024 + 512 = 1536`), `run_typed_worker_branch` (`src/swarmbench/arms/mas_typed_gate.py`) clamped every worker request to `min(512, config.max_output_tokens) + min(256, config.max_thinking_tokens) = 768`.
2. **Gemini soft `thinkingBudget` vs. hard shared `maxOutputTokens`:** `LiveLLMClient._build_request` (`src/swarmbench/llm/providers.py`) sent `maxOutputTokens=768` and `thinkingConfig={"thinkingBudget": 256}`. In Gemini's `generateContent` API, `thinkingBudget` is a soft target (even pre-Task-15 `worker-subnet-2` used `281`, `407`, and `427` thinking tokens under `thinkingBudget=256`), whereas `maxOutputTokens` is a hard ceiling over `thoughtsTokenCount + candidatesTokenCount`. On `subnet-0` (where `discrete.legacy_alias_lock_s0=True` masks `controls.pump_0` to an exact `0.0` gradient under `src/swarmbench/envs/netflow/physics.py`, and Task 15 removed `run_forward`/`run_coarse` in favor of a single-shot direct `propose_patch`), `gemini-3.8-flash` used `734–741` thinking tokens, leaving only `26–30` tokens for a `propose_patch` `functionCall` that requires `124–236` tokens. Gemini hit `MAX_TOKENS` mid-`functionCall` and dropped the incomplete `parts` (`content: {}`).
3. **Silent truncation parsing:** `LiveLLMClient._parse_gemini` (`src/swarmbench/llm/providers.py`) ignored `candidates[0].finishReason`, returning `LLMResponse(content="", tool_calls=())` with no truncation marker on the response object or trace record.
4. **Aggravator A — No substep-1 recovery and poisoned history:** On empty `resp.tool_calls` at substep 0, `run_typed_worker_branch` appended an empty `assistant` message (`{"role": "model", "parts": [{"text": ""}]}`) to `thread_messages` and immediately `break`ed out of the 2-substep loop instead of recovering in substep 1.
5. **Aggravator B — `0.0 SU` no-patch cost distortion in `CreditScheduler`:** Because a `patch=None` turn spends `0.0 SU` at `MergeGate`, `subnet-0`'s `avg_cost` stayed pinned at `min_cost_floor = 0.25` (4×–8× smaller than patch-producing branches spending `1.0–2.0 SU`), causing `CreditScheduler` (`sharpening_beta = 2.5`) to fund `subnet-0` exclusively in Rounds 2 and 3 while unrepaired `invariant_severity = 0.4` blocked `PLATEAUED`, until `NO_PROGRESS_PLATEAU_ROUNDS = 2` halted the run after Round 3.

---

## 2. Scope of Fixes

### Fix 1 — Token Window Parity (`src/swarmbench/arms/mas_typed_gate.py`)
- Remove the `min(512, config.max_output_tokens)` and `min(256, config.max_thinking_tokens)` clamps in `run_typed_worker_branch`.
- Worker requests use `config.max_output_tokens` and `config.max_thinking_tokens` (identical treatment to `SASArm`), except on Fix 2's recovery substep where `max_thinking_tokens = 0`.
- `BudgetLedger` pre-call reservation, `_clamp_generation_window`, and budget caps are unchanged.

### Fix 2 — Truncation Visibility and Substep-1 Recovery (`src/swarmbench/llm/{models,providers,client,replay}.py`, `src/swarmbench/arms/mas_typed_gate.py`)
- Add optional `finish_reason: str | None = None` to `LLMResponse` (`src/swarmbench/llm/models.py`).
- Populate `finish_reason` in `LiveLLMClient._parse_gemini` from `candidates[0].get("finishReason")` (and in `_parse_openai` / `_parse_anthropic` from `choices[0].get("finish_reason")` / `raw.get("stop_reason")` for consistency). Do not alter `_build_request`.
- Surface `"finish_reason": response.finish_reason` into each trace line written by `LLMClient._write_trace_line` (`src/swarmbench/llm/client.py`) and restore it in `ReplayLLMClient._dispatch` (`src/swarmbench/llm/replay.py`).
- In `run_typed_worker_branch`, when substep 0 returns an empty or `MAX_TOKENS`-truncated response without tool calls (`not resp.tool_calls and (resp.finish_reason == "MAX_TOKENS" or not resp.content.strip())`), do not append an empty assistant message and do not `break`: use substep 1 for one recovery call with a brief generic nudge (`_TYPED_RECOVERY_NUDGE`) and `max_thinking_tokens = 0` (without duplicating the full `turn_payload` already in `thread_messages`). If the recovery call also returns empty, end the turn cleanly as before (`patch = None`).

### Fix 3 — Scheduler No-Patch Cost Accounting (`src/swarmbench/scheduler/credit.py`)
- Guard the `SensitivityReport` type-only import under `TYPE_CHECKING` so `swarmbench.scheduler` can be imported cleanly in any order.
- Track `cost_rounds: int = 0` and `last_avg_cost: float` on `BranchLedgerState`.
- In `CreditScheduler.record_round_outcomes`, increment `st.cost_rounds` only when `solver_units_spent > 0.0` (turns that actually spent at the merge gate/solver); `0.0 SU` no-patch turns are no-ops for cost-averaging purposes while still incrementing `st.rounds_allocated`.
- Compute `avg_cost` via `CreditScheduler.branch_avg_cost(branch_id)`:
  - When `st.cost_rounds > 0`: `max(st.total_solver_units_spent / st.cost_rounds, cfg.min_cost_floor)`.
  - When `st.cost_rounds == 0` and `st.rounds_allocated == 0` (unfunded branch): `cfg.min_cost_floor`.
  - When `st.cost_rounds == 0` and `st.rounds_allocated > 0` (funded branch with only `0.0 SU` no-patch turns): `max(st.last_avg_cost, peer_floor)` where `peer_floor` is the max active billed peer `avg_cost` (or `max(1.0, cfg.min_cost_floor)` if no peer has billed yet).
- Do not change plateau, severity, or sharpening rules.

---

## 3. Binding Fairness Rules

- No changes to `SASArm`, `BudgetLedger` caps, `pricing.toml`, conservation tolerances, or gate criteria.
- No benchmark seed literals (`101..105`, `201..205`) in `src/swarmbench/{arms,llm,scheduler}`.
- No existing test modified or weakened.
- Gate S3 measures the scheduler: report any change in `scheduler_top_half_solver_share` verbatim; do not tune toward it.
- Honest verdicts only for both `MOCK_MECHANICS` and `LIVE_LLM_MEASURED` runs.

---

## 4. Tests & Verification Plan

1. New tests in `tests/integration/test_task16_truncation_chain.py` (zero existing test files modified):
   - **(i) Parity:** worker request carries `config.max_output_tokens` and `config.max_thinking_tokens` with no clamp.
   - **(ii) Truncation visibility & recovery:** Gemini `MAX_TOKENS` empty response surfaces `finish_reason="MAX_TOKENS"` on `LLMResponse` and in `traces.jsonl`; worker recovers in substep 1 with `max_thinking_tokens=0`, no empty assistant message, a valid `propose_patch` produced, and double-empty fallback verified.
   - **(iii) Scheduler accounting:** repeated `0.0 SU` no-patch turns never decrease a branch's `avg_cost` or raise its funding share against a patch-producing branch (covering both prior merge-gate history and zero prior merge-gate history).
2. Full `pytest -q` green, `ruff check src benchmarks tests` clean, `mypy --strict src` clean.
3. Mock gates S1–S5 run via `swarmbench gate --gate all --mode mock --out runs/task16_gates/reports --work-dir runs/task16_gates/work`; all `FIXED` checks `PASS` and all verdicts recorded verbatim.
4. Live seed-101 rematch (`SAS` and `MAS-Guided-T1`) mirrored identically into `runs/single_live_s101_t16` (`gemini-3.8-flash`, `netflow`, seed 101, `MEDIUM`, `max_steps=40`, `temperature=0.0`), reporting verbatim scores, spends, rounds, defects repaired, and `worker-subnet-0`'s thinking tokens and patch landing outcome.
5. Update `docs/LEDGER.md` with Task 16 row and commit locally on branch `task-16` (do NOT push).
