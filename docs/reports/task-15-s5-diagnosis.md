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

### Applied fix
Replaced the single-round no-accepted-patch stop in `src/swarmbench/arms/mas_guided.py` (and recorded in `docs/DEVIATIONS.md` C7) so `MASGuidedArm` stops early for no progress **only when both hold**:
1. Every branch that is or was active has been funded at least once (any branch reaching a terminal `CreditScheduler` state unfunded counts as covered so it can never deadlock the run), and
2. `2` consecutive rounds (`NO_PROGRESS_PLATEAU_ROUNDS = 2`, matching spec §4.3 plateau patience) have produced no accepted patch (counter resets to `0` on any accepted patch).

Budget exhaustion, all-branches-terminal, `config.max_steps` backstop, and `MERGE_GATE_RESERVE_SU` status reconciliation remain unchanged; a no-progress stop with budget remaining ends `COMPLETED`.

### Gate S5 & seed-104 verification (`MOCK_MECHANICS`)
- `MAS-Guided-T2`, netflow seed 104, `MEDIUM`: survives round 0 (where round-0 proposals are still rejected), runs 14 rounds with 18 accepted commits on `main`, and finishes `COMPLETED` with `invariants_passed = True`, composite score `65.0`, `invariant_violations = 0`, `corrupted_commits = 0`, and zero overdraft.
- `swarmbench gate --gate all --mode mock` exits `0` (all `FIXED` checks across S1–S5 `PASS`, including Gate S5's `guided_t2_zero_invariant_violations_medium_high = PASS`, `zero_adjoint_calls_enforced = 0`, `zero_overdraft_all_runs = True`).
- Verbatim `MOCK_MECHANICS` gate verdicts:
  - `gate-s1`: `PASS`
  - `gate-s2`: `PASS`
  - `gate-s3`: `FAIL (scheduler_top_half_solver_share)` (`49.0%`; `coordination_token_reduction_pct = 90.1%` `FIXED PASS`)
  - `gate-s4`: `FAIL (SAS_WINS)` (all `FIXED` checks `PASS`)
  - `gate-s5`: `FAIL (SAS_WINS)` (all `FIXED` checks `PASS`; `CALIBRATE` `guided_t2_beats_sas_medium_high`: `MEDIUM mean=-1.182 [-16.151, +9.841]`, `HIGH mean=+1.081 [-6.297, +9.539]`, matching the pre-Task-15 baseline verdict and improving from pre-Task-15 `MEDIUM mean=-6.287`).
- `tests/integration/test_report_generation.py::test_end_to_end_cli_mock_gates_and_report_generation` now **PASSES**, and all 3 new Task 15 Final Pass tests **PASS**.

### Remaining suite findings (blocking live rematch per green-suite guard)
Full `pytest` ran `126 passed, 3 failed` (`129` total; zero existing tests modified or weakened; `ruff check` and `mypy --strict src` clean):
1. Two Task 15 pass-1 tests in `tests/integration/test_task15_budget_rounds_and_gradient_gate.py` (`test_mas_guided_stops_on_round_with_no_accepted_patch` and `test_mas_guided_stops_when_gate_rejects_every_patch`) still assert `script.rounds == 1` for the replaced single-round stop rule (both now run `2` rounds under the 2-round rule; left unmodified per the no-existing-test-modified rule).
2. `tests/integration/test_proposed_arms.py::test_mas_guided_t1_targets_top_sensitivity_branches_and_respects_budget` fails at line 153 (`assert (11.0 / 28.0) > 0.50`, `39.3% <= 50%`). On `9f90b8a`, this test passed (`5.0 / 7.0 = 71.4%`) only because the old single-round no-accept rule aborted seed 101 `MAS-Guided-T1` `MEDIUM` after round 3 when `subnet-3` hit its second stochastic `CLAIM_MISMATCH` rejection (also marking `subnet-3` `PLATEAUED`). Under the new 2-round stop rule, round 3 alone (`consecutive_no_accept_rounds = 1 < 2`) no longer aborts the run; rounds 4–19 then execute 16 productive accepted rounds (composite score `65.0`) where gradient-gated workers spend a flat `1.0` `MergeGate` SU per proposal (`0.0` exploration SU) across the remaining active branches (`subnet-0`: `11.0` SU, `subnet-2`: `7.0` SU, `subnet-1`: `6.0` SU vs `subnet-3`: `4.0` SU), pushing cumulative initial-top-half share below `0.50`.

Per the `LIVE REMATCH (only if the suite is green)` precondition, the live seed-101 rematch (`runs/single_live_s101_t15`) was **not** executed (`$0` live API spend).
