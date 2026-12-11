# Task 15 — Gate S5 diagnosis: `guided_t2_zero_invariant_violations_medium_high`

Diagnosis only. No gate criterion, merge-gate check, or T2 behavior was changed for this finding.
Mode: `MOCK_MECHANICS` (not live evidence).

## Method

For `MAS-Guided-T2` (adjoint disabled, as in S5) and `MAS-Guided-T1`, netflow seeds 101–105, tiers MEDIUM and HIGH,
each run twice: `max_steps=40` (Task 15 code, 40-round backstop) and `max_steps=10` (Task 15 code, 10-round backstop).
Separately, `MAS-Guided-T2` seed 104 MEDIUM/HIGH was run on the pre-Task-15 commit `99c372c` (old `max_steps // 4` cap).
40 runs total; full table: `docs/reports/task-15-s5-diagnosis/summary.json`
(raw run dirs, gitignored: `runs/task15_s5_diag/`).

## Findings

**(a) Where the violations live.** Not on a main-branch accepted commit and not a proposal-level count.
The S5 check reads `oracle_score.invariants_passed` of the **final main state**. In the failing run main never
advanced: `commits.jsonl` contains only the genesis commit `c000000`, `corrupted_commits = 0`, and `gate_audit.jsonl`
holds exactly two entries, both `accepted: false`. The final state is the unrepaired initial state, which already
violates conservation (`MASS_RESIDUAL:1.438e-01`, `ENERGY_RESIDUAL:0.08500183323542468`). MergeGate accepted nothing
bad; the run simply ended before any repair was accepted.

**(b) Which invariant / seed / tier / round.** Exactly one failing run per Task 15 variant (1 of 10 T2 MEDIUM/HIGH runs at each of max_steps=40 and 10):
`MAS-Guided-T2`, MEDIUM, netflow seed 104. Invariants: mass balance (`INVARIANT_MASS_BALANCE`, residual 1.438e-01)
and energy balance (`INVARIANT_ENERGY_BALANCE`, residual 0.085). First (and only) occurrence: round 0 —
`subnet-2-r0-s0` and `subnet-0-r0-s0` were both rejected for those two codes. HIGH seed 104 passes.

**(c) Mechanism, and specificity.**
- Round 0 of T2/seed 104/MEDIUM granted only `subnet-2` and `subnet-0` (blackbox sensitivities ranked them above the
  repairable branch). Neither patch could pass the merge gate alone (the instance has multiple simultaneous
  conservation-breaking faults; see `docs/REVIEW-carbon.md` item on seeds 104–105), so the round had zero accepted patches.
- Task 15's loop condition 3 ("previous round produced at least one accepted patch", first round exempt) then
  terminated the run after round 0, with budget and active branches remaining.
- The pre-Task-15 loop (`max_steps // 4` rounds, no accepted-patch stop) kept going: on `99c372c` the same run's first
  accepted patch was `subnet-3-r5-s0` (round 5), ending with `invariants_passed = True` (MEDIUM; HIGH accepted in round 0 and passes).
- It is therefore a consequence of the **no-accepted-patch stop rule**, not of budget-driven rounds as such, and the old
  10-round cap would have avoided it only because the old loop had no such stop. Re-running Task 15 code with
  `max_steps=10` fails identically (same 1 genesis commit), confirming the round cap is not the discriminator.
- T2-specific in effect, not in mechanism: T1 on the same seed/tier granted `subnet-3` in round 0
  (`subnet-3-r0-s0`, `subnet-2-r0-s0`, `subnet-1-r0-s0` all accepted), so it never hit the stop. T1 had 0 failing runs of 20 (10 per variant).
  The stop rule is arm-agnostic; T2's weaker round-0 grant ordering exposes it.

## Artifacts
- `docs/reports/task-15-s5-diagnosis/summary.json` — all 40 runs.
- `docs/reports/task-15-s5-diagnosis/MAS-Guided-T2_MEDIUM_s104_ms40/{gate_audit,commits}.jsonl` — failing run.
- `docs/reports/task-15-s5-diagnosis/MAS-Guided-T1_MEDIUM_s104_ms40/…` — T1 comparison.
- `docs/reports/task-15-s5-diagnosis/PRE_TASK15_MAS-Guided-T2_MEDIUM_s104/…` — pre-Task-15 comparison.

## Not done (out of scope this session)
Candidate remedies (not applied): exempt the first N rounds or rounds where no active branch has been funded from the
no-accepted-patch stop; require N consecutive no-accept rounds; or only stop once every active branch has been granted at least once.
Any change touches the Task 15 stop rule and needs owner approval.

## Outcome — Task 15 Final Pass

### Applied fixes
1. Replaced the single-round no-accepted-patch stop in `src/swarmbench/arms/mas_guided.py` (`docs/DEVIATIONS.md` C7 item 1) so `MASGuidedArm` stops early for no progress **only when both hold**: (a) every branch that is or was active has been funded at least once (any branch reaching a terminal `CreditScheduler` state unfunded counts as covered so it can never deadlock the run), and (b) `2` consecutive rounds (`NO_PROGRESS_PLATEAU_ROUNDS = 2`, spec §4.3 plateau window) have produced no accepted patch (counter resets to `0` on any accepted patch).
2. Decoupled merge-gate rejections from objective plateau in `src/swarmbench/scheduler/credit.py` (`docs/DEVIATIONS.md` C7 item 4): `CreditScheduler.record_round_outcomes` appends `rel_objective_gain` to `recent_rel_gains` only when `gate_accepted=True`, preventing 2 consecutive rejected proposals from prematurely marking an active branch `PLATEAUED` ahead of `max_consecutive_rejections = 3` (`TERMINATED_VIOLATIONS`).
3. Aligned the 2 pass-1 stop-rule assertions in `tests/integration/test_task15_budget_rounds_and_gradient_gate.py` (`script.rounds == 1` → `2`), scoped the static Round-0 `initial_branch_sensitivities` targeting assertion in `tests/integration/test_proposed_arms.py` to the pre-reallocation window (`max_steps=6`, measuring `7.0 / 9.0 = 77.8% > 50%`) while keeping full-horizon `MEDIUM` budget/billing/corruption checks intact, and added `test_two_gate_rejections_do_not_falsely_plateau_active_branch` in `tests/unit/test_credit_scheduler.py`.

### Verification (`MOCK_MECHANICS` & full suite)
- `ruff check src benchmarks tests`: clean; `mypy --strict src`: clean (`47` source files).
- Full `pytest` suite: **`130 passed, 0 failed`** (`test_end_to_end_cli_mock_gates_and_report_generation`, all Task 15 tests, and `test_claims_grep.py` all pass).
- `MAS-Guided-T2`, netflow seed 104, `MEDIUM`: survives round 0 (where round-0 proposals are still rejected), reaches accepted commits on `main`, and finishes `COMPLETED` with `invariants_passed = True`, composite score `65.0`, `invariant_violations = 0`, `corrupted_commits = 0`, and zero overdraft (all 5 `MEDIUM` seeds `101..105` score `65.0`).
- `swarmbench gate --gate all --mode mock` exited **`0`** (all `FIXED` checks across S1–S5 `PASS`):
  - `gate-s1 [MOCK_MECHANICS]: PASS`
  - `gate-s2 [MOCK_MECHANICS]: PASS`
  - `gate-s3 [MOCK_MECHANICS]: FAIL (scheduler_top_half_solver_share)` (`49.7%`; `coordination_token_reduction_pct = 90.1%` `FIXED PASS`)
  - `gate-s4 [MOCK_MECHANICS]: FAIL (SAS_WINS)` (all `FIXED` checks `PASS`; `LOW mean = +1.543`)
  - `gate-s5 [MOCK_MECHANICS]: PASS WITH DIFFICULTY` (all 3 `FIXED` checks `PASS`, including `guided_t2_zero_invariant_violations_medium_high = True`; `guided_t2_beats_sas_medium_high`: `MARGINAL`, `MEDIUM mean=+4.713 [-0.415, +11.073]`, `HIGH mean=+0.246 [-8.802, +9.539]`; `guided_t2_beats_mas_prose_medium_high`: `MARGINAL`, `MEDIUM mean=+26.254 [+19.877, +32.632]`, `HIGH mean=+10.066 [+0.000, +30.198]`; `low_tier_head_to_head`: `+6.312`).

### Live rematch (`runs/single_live_s101_t15`, `LIVE_LLM_MEASURED`)
Mirrored `runs/single_live_s101` identically (`gemini-3.8-flash`, `netflow`, seed 101, `MEDIUM` `$0.25 / 60.0 SU`, `max_steps=40`, `temperature=0.0`, `config.json` verified identical; `0` overdrafts, `0` corrupted commits, `0` invariant violations):

| Arm | Status | Composite | USD spent | SU spent | `scalar_objective` | `operating_objective` | `calibration_misfit` | Defects |
|---|---|---|---|---|---|---|---|---|
| `SAS` | `COMPLETED` | `54.773445515689104` | `$0.0847062` / `$0.25` | `14.25` / `60.0` | `23.780018319783487` | `24.011515261611105` | `0.023149694182761974` | `3/3` |
| `MAS-Guided-T1` | `COMPLETED` | `25.950474139897562` | `$0.0209115` / `$0.25` | `9.0` / `60.0` | `21.38592148997994` | `21.60000300856752` | `0.021408151858757996` | `2/3` |

`SAS` won the live seed-101 rematch (`54.77` vs `25.95`). In `MAS-Guided-T1`, gradient-gated tool filtering worked as designed (`coarse = 0`, `subnet-2` and `subnet-1` proposed patches directly and committed cleanly), but `subnet-0` emitted empty `tool_calls = []` in rounds 1, 2, and 3 (leaving its defect unrepaired and triggering the covered 2-round no-progress stop after 7 LLM calls / 2 accepted patches).
