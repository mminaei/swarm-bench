# Implementation Brief — Task 15: MAS-Guided Budget-Driven Rounds and No Redundant Sensitivity Calls

- **Phase:** Phase 5 follow-up (post Task 14)
- **Dependencies:** `Task 12` (`MAS-TypedGate` & `MAS-Guided`), `Task 07` (`CreditScheduler`), `Task 10` (mock/replay harness)
- **Spec References:** `01-swarm-benchmark-spec.md` §3 (BudgetLedger), §4.3 (Tiered Sensitivity Engine & Credit Scheduler), §6 (Four Experimental Arms), §2 (Binding Positioning & Anti-Gaming Rules)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C3, C4, and C7 (added by this task, see §7 below)
- **Live Evidence:** `runs/single_live_s101` (Gemini `gemini-3.8-flash`, seed 101, `netflow`, `MEDIUM` $0.25 / 60 SU, `max_steps=40`, `temperature=0.0`)

---

## 1. Problem Statement (Measured, Live Run)

Live comparison `runs/single_live_s101` (`LIVE_LLM_MEASURED`):

| Arm | Composite | USD spent | SU spent | inv_viol |
|---|---|---|---|---|
| `SAS` | 56.06 | ~$0.067 | 12.0 | 0 |
| `MAS-Guided-T1` | 42.44 | $0.0601 of $0.25 | 31.25 of 60.0 | 0 |

`MAS-Guided-T1` did **not** fail on invariants or budget. It stopped at `max_rounds = 10` with status `COMPLETED`, `scalar_objective` 22.385 vs SAS ~23.92, because:

(a) `src/swarmbench/arms/mas_guided.py` (~L105) caps rounds at `config.max_steps // 4` (= 10 at `max_steps=40`), leaving 76% of USD and 48% of SU unspent.
(b) In `run_typed_worker_branch` (`src/swarmbench/arms/mas_typed_gate.py`, ~L123), workers get 2 substeps per round and repeatedly spent both on `run_forward` + `run_coarse` even though the exact adjoint gradient (`latest_adjoint`) was already injected, exiting with `patch = None`. Those `None` rounds log `rel_objective_gain = 0.0` into `CreditScheduler` and burn plateau patience. The highest-leverage branch (`subnet-0`) never received one continuous update the entire run.

---

## 2. Spec Check — Does the Spec Define the Round Cap?

Searched `01-swarm-benchmark-spec.md` for `max_steps`, `max_rounds`, and round ceilings:

- **No result.** The spec never defines `max_steps`, `max_steps // 4`, or any fixed round count.
- §3 defines termination by the hard `(max_usd, max_solver_units)` `BudgetLedger` capsule (zero overdraft, `spend <= 1.00 * cap`).
- §4.3 defines branch termination via `CreditScheduler`: converge, plateau (`< 1%` gain over 2 rounds), or repeatedly violate merge gates, plus dynamic reallocation toward top-leverage branches.
- §6 requires identical `BudgetLedger` caps and tool access across arms; it does not prescribe a round ceiling for `MAS-Guided`.

**Conclusion:** The `max_steps // 4 = 10` ceiling in `mas_guided.py:105` is an implementation choice from Task 12, not spec text. Removing it in favour of budget + scheduler-driven termination moves the code *toward* §3/§4.3. The retained backstop "never exceed `config.max_steps` rounds total" is a config-level safety bound not described in spec §3/§4.3; it is retained per this task's instruction and recorded as clarification C7 in `docs/DEVIATIONS.md`.

Change 2 is likewise not a spec departure: §4.3 already bills sensitivity centrally via `SensitivityEngine`, and §6 fairness is preserved because the constraint is conditioned on *gradient presence in context* (`latest_adjoint` / `directional_gradients`), never on arm name. Workers without an injected gradient retain full `run_forward`/`run_coarse` access, `SAS` is untouched, and the mock policy stays arm-agnostic.

---

## 3. Change 1 — Rounds Follow Budget, Not a Round Ceiling (`mas_guided.py` only)

**File:** `src/swarmbench/arms/mas_guided.py`

Remove:

```python
max_rounds = max(1, config.max_steps // 4)
for round_idx in range(max_rounds):
```

Replace with a `while` loop that continues **while ALL of these hold**:

1. `BudgetLedger` has USD and solver-unit budget remaining (`snapshot().remaining_usd > 0` and `snapshot().remaining_solver_units > 0`).
2. At least one branch is not in a terminal state (`CreditScheduler.active_branches()` is non-empty; terminal = `CONVERGED` / `PLATEAUED` / `TERMINATED_VIOLATIONS` / `BUDGET_EXHAUSTED`).
3. The previous round produced at least one accepted patch (a proposal with `patch is not None` whose `commit_branch_proposals_deterministically` outcome is accepted). The first round is always allowed.

**Termination backstop:** never exceed `config.max_steps` rounds total (`round_idx < config.max_steps`).

Unchanged and still enforced exactly as now:

- `BudgetLedger` caps (`max_usd`, `max_solver_units`) and pre-call reservation.
- `CreditScheduler` plateau/convergence/violation rules (`plateau_rel_gain_tol`, `plateau_patience`, `max_consecutive_rejections`).
- Sensitivity recompute cadence, grant allocation (`allocate_round`), and `record_round_outcomes`.

If `allocate_round` returns no grants while branches remain active, status becomes `BUDGET_EXHAUSTED` and the loop breaks (existing behaviour). Budget exhaustion inside a round (`BudgetExhaustedError`, `gate_exhausted`, or worker `exhausted`) still breaks with `BUDGET_EXHAUSTED`.

Scope guard: `MAS-TypedGate` keeps its own flat-split loop; `SAS` and `MAS-Prose` are untouched.

---

## 4. Change 2 — No Redundant Sensitivity Calls When Gradient Is Already in Context

**File:** `src/swarmbench/arms/mas_typed_gate.py` — shared worker path `run_typed_worker_branch` and its prompt `_TYPED_WORKER_SYS_PROMPT`.

### 4.1 Condition (never on arm name)

```python
has_injected_gradient = last_adj is not None and bool(last_adj.get("grad_scalar_objective"))
# also true when directional_gradients / last_coarse_grad is present for the branch
```

`last_adj` is seeded at the top of `run_typed_worker_branch` from `injected_grad` filtered to `branch_qualified_keys(branch)`. This is the exact adjoint gradient (`latest_adjoint`) injected by `MAS-Guided`; for `MAS-TypedGate` (`injected_grad=None`) it starts as `None`, so those workers keep full access. After a worker itself obtains a gradient via `run_adjoint`/`run_coarse` in substep 0, substep 1 also counts as gradient-present.

### 4.2 Prompt (conditional instruction)

- When `has_injected_gradient` is true, the system prompt for that turn appends a direct-path instruction, e.g.: *"You already have an injected adjoint gradient in `latest_adjoint.grad_scalar_objective` for your branch keys. Do NOT call `run_forward` or `run_coarse` to obtain sensitivity. Emit `propose_patch` directly: move each continuous key along its gradient (positive gradient = ascent on `scalar_objective J`), respecting `static_bounds`."*
- When false, the original prompt is used unchanged and the worker may call `run_forward`/`run_coarse`/`run_adjoint` as before.

### 4.3 Tool-schema filtering (per-turn, gradient-gated)

- When `has_injected_gradient` is true, `run_forward` and `run_coarse` are removed from `tool_schemas` for that LLM request (`propose_patch`, `read_state`, `finish`, and `run_adjoint` handling follow existing rules; the filter targets exactly the two tools named in the task). Workers without a gradient receive the unfiltered schema set.
- Defence in depth: if a live model still emits `run_forward`/`run_coarse` while a gradient is present (e.g. a replayed or provider-ignored schema), the executor does **not** call `EnvToolBox.run_forward`/`run_coarse` and does not bill SU. It returns a tool message stating the gradient is already available and the worker should emit `propose_patch`, then continues to the next substep so the worker still has a direct path to patch within the same round.

### 4.4 Mock policy

`src/swarmbench/llm/mock_policy.py` is **not** branched on arm name and stays arm-agnostic. Its existing logic already satisfies the contract — `_parse_engineering_context` extracts `latest_adjoint`/`directional_gradients`, computes `adj_fresh`/`coarse_fresh`, and only calls `run_adjoint`/`run_coarse` when no fresh gradient exists (`mock_policy.py` ~L383–L418); otherwise it builds `grad_map` and emits `propose_patch`/`apply_edit` directly. No mock-policy change is required beyond what the worker-path filtering already guarantees; the unit tests pin this behaviour end-to-end through `run_typed_worker_branch`.

### 4.5 What does NOT change

- `EnvToolBox.run_forward` / `run_coarse` implementations and their SU costs (1.0 / 0.25).
- `MergeGate` (physics and bounds only; no objective-regression rejection added — a regressive patch such as `c000005` in the diagnosis remains scheduler signal via `rel_objective_gain`, not a gate violation).
- No subnet special-casing by name or identity; filtering uses only `allowed_keys` intersection already present in the worker.
- `SAS` arm untouched.

---

## 5. Binding Fairness Rules (override convenience)

- No changes to the `SAS` arm, `BudgetLedger` caps, `pricing.toml`, tolerances, or gate criteria.
- No special-casing any subnet by name or identity.
- No typo auto-correction for malformed discrete keys; that friction is realistic and stays.
- `MergeGate` stays physics and bounds only. Do NOT add objective-regression rejection.
- Honest verdicts only: report every result verbatim, including if `MAS-Guided` still loses.

---

## 6. Tests Pinning the New Behaviour

New tests (mock mode, `NetFlowEnv`, no live spend):

1. **(i) Budget-driven rounds:** a guided run continues past 10 rounds while budget remains and stops on budget exhaustion. Pin `round count > 10` under a generous cap and `BUDGET_EXHAUSTED` (or budget-bound stop) under a tight cap; assert `spent <= cap` and zero overdraft.
2. **(ii) Gradient-present worker:** a worker with an injected gradient emits `propose_patch` without calling `run_coarse` or `run_forward` (assert via `env.call_counts` / ledger solver ops for that branch and a non-`None` patch).
3. **(iii) Gradient-absent worker:** a worker without a gradient can still call `run_forward`/`run_coarse` (assert the tools remain in schema and/or are executed when the policy requests them).

Existing suite must pass unweakened; `ruff check` and `mypy --strict` clean.

---

## 7. Deviation Record

Added `docs/DEVIATIONS.md` **C7** citing spec §3 and §4.3: the spec defines no round ceiling; the `max_steps // 4` cap is removed, and `config.max_steps` is retained only as a total-rounds safety backstop per this task's instruction. Change 2 needs no deviation entry (see §2).

---

## 8. Verification Plan

1. `pytest` full suite passes; `ruff` and `mypy` strict clean. No test weakened or deleted.
2. Mock gates S1–S5 run and verdicts recorded verbatim in the task report, changed or not.
3. Live seed-101 comparison re-run (`SAS` vs `MAS-Guided-T1`) mirroring `runs/single_live_s101` exactly (same model `gemini-3.8-flash`, same caps $0.25 / 60 SU, seed 101, `netflow`, `MEDIUM`, `temperature=0.0`, `max_steps=40`). Report both scores, both spends, and final objectives verbatim. If the live run cannot start, stop and say why; do not substitute mock results.
4. `docs/LEDGER.md` Task 15 row updated. Commit on branch `task-15`. Do NOT push.
