# Implementation Brief — Task 23: Shared Context Compaction Under Fail-Closed Reservation + Stranded-Budget Metric

- **Phase:** Fairness programme, finding F3
- **Branch:** `task-23` from `main` after Task 22 is merged
- **Dependencies:** Task 22 (`stop_reason`), C4 (worst-case pre-call reservation)
- **Spec References:** §2 Rule 4 (zero silent overdrafts), §3 (`BudgetLedger`), §6 (identical budgets)

---

## 1. Verified Diagnosis

1. `LLMClient.complete` reserves the worst case before every call (C4): `LiveLLMClient` inherits the base estimate `(int(len(prefix_tokens) * 1.20) + 32, 0)`, i.e. **all prompt tokens priced uncached**.
2. `SAS` keeps one growing transcript, and **every** tool output embeds `toolbox.read_state_payload(current_state)`: all params, controls, discrete flags, and all static bounds (`sas.py` L210–295). The reserved prompt estimate grows by ≈ 4.9k tokens per step (t21 fit, all 5 seeds).
3. Consequence (t21 s101): actual cost of the 25th call was `$0.0079` (2,259 uncached + 82,141 cached tokens), but the reservation needed ≈ `$0.096`; the client clamped that call to 0 thinking / 1010 output tokens, then refused the next call with `$0.0865` (34.6% of `$0.25`) unspent. Same on s102 and s103 (all three `BUDGET_EXHAUSTED` at `$0.159–0.164`). Projection at `HIGH` (after Task 22 removes the step cap): refusal at ≈ step 45–46 with ≈ `$0.20` stranded.
4. Typed workers in `MAS-Guided` also keep per-branch histories across rounds (`thread_histories[branch_id]`), reaching 10k–21k cached tokens by rounds 16–17 in t20, so the same mechanism applies at smaller scale.
5. **The reservation rule itself is not the bug.** Making it cache-aware would allow an overdraft of ≈ `$0.054` on a cache miss of ~80k tokens, violating Rule 4. The fair fix is agent-side context management that any production agent performs, applied identically to every arm that keeps a thread.

---

## 2. Scope of Fixes

### Fix 1 — One shared compaction function and one trigger rule
- New `src/swarmbench/arms/context.py`:
  - `compact_thread(messages, *, keep_last_tool_outputs=COMPACTION_KEEP_LAST_TOOL_OUTPUTS) -> list[ChatMessage]` replaces the **content** of older `role="tool"` messages with a compact stub `{"elided": true, "tool": <name>, "state_hash": <hash if present>}`.
  - It must preserve message order, roles, `tool_call_id`s, every assistant message and its `tool_calls` (including `thought_signature`), the initial user payload, and the latest `keep_last_tool_outputs` tool outputs verbatim.
  - `should_compact(prefix_tokens) -> bool` returns true when estimated prompt tokens exceed `COMPACTION_TRIGGER_TOKENS`.
- Constants are fixed **a priori** and documented, not tuned on results: `COMPACTION_TRIGGER_TOKENS = 32_000`, `COMPACTION_KEEP_LAST_TOOL_OUTPUTS = 2`.
- `SASArm` and `run_typed_worker_branch` call the same two functions before each LLM request. `MAS-Prose` threads are already fresh per round and need no change.
- Count compactions per run and expose `compactions: int` on `ArmRunResult`.

### Fix 2 — Stranded-budget visibility
- `BudgetLedger`: when `reserve_llm` refuses, record the refusal (requested USD, available USD, agent/branch). Expose `last_refusal` and `stranded_usd_at_stop` / `stranded_su_at_stop` on `BudgetSnapshot` (remaining budget when the run ended after a refusal; `0.0` otherwise). Caps, reservation math, and settlement are unchanged.
- `stop_reason="reservation_refused"` (Task 22) is set from this record.

---

## 3. Binding Fairness Rules

- Standing rules in `docs/briefs/fairness-programme.md` apply.
- C4 reservation rule unchanged; no cache-aware estimate in `LiveLLMClient`.
- The compaction function and trigger are byte-identical for every caller; no arm-name branching.
- Record **DEVIATIONS C9**: context compaction is agent-side history management; C4 unchanged; constants fixed a priori; compaction counts reported per run.

---

## 4. Tests & Verification

1. New `tests/integration/test_task23_context_compaction.py`:
   - (i) `compact_thread` keeps structure, all assistant `tool_calls` and thought signatures, the initial payload, and the last 2 tool outputs verbatim; older tool contents become stubs.
   - (ii) `SASArm` and `run_typed_worker_branch` invoke the same `compact_thread` / `should_compact` objects (assert identity via monkeypatch spies).
   - (iii) Mock `SAS` at `HIGH`: with compaction, the run makes more LLM calls before any refusal than with compaction disabled, with zero overdraft (report the numbers; do not tune constants to them).
   - (iv) `BudgetLedger` records a refusal and `stranded_usd_at_stop` equals remaining USD at stop; zero-overdraft assertions unchanged.
2. Full `pytest -q`, `ruff`, `mypy --strict src`.
3. Mock gates run into `runs/task23_gates/`; `FIXED` checks PASS; all verdicts recorded verbatim with compaction counts and stranded budget per arm.
4. **$0 replay note:** t21 `SAS` replays will diverge after the first compaction (expected, requests change). `MAS-Guided` t21 replays must still match where no worker thread crossed the trigger; report exactly which runs diverge and why.
5. **One live smoke run only** (cost ≤ `$0.25`): `SAS`, `gemini-3.8-flash`, `netflow`, seed 101, `MEDIUM`, `temperature=0.0`, into `runs/smoke_t23_sas_s101`. Purpose: confirm Gemini accepts compacted histories (no thought-signature errors) and that the cached-input share recovers after a compaction. Report compactions, cached share before/after, `stop_reason`, stranded budget, and composite (n=1, informational only, not evidence).

## 5. Close
`docs/LEDGER.md` Task 23 row; commit on `task-23`; do not push or merge.
