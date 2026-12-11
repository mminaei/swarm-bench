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
