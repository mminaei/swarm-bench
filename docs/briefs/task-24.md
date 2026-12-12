# Implementation Brief — Task 24: One Shared Best-Verified-State Selection Rule

- **Phase:** Fairness programme, finding F4
- **Branch:** `task-24` from `main` after Task 23 is merged
- **Dependencies:** Task 20 (`observable_progress_score`, MVCC best-commit revert), Task 21 (zero-severity latch, `0.030` reference cap)
- **Spec References:** §2 (identical treatment), §6 (arm parity)

---

## 1. Verified Diagnosis

Both arms end by submitting the "best verified" state they observed, but with different rules:

| | `SAS` (`sas.py` L122–140) | `MAS-Guided` (`mas_guided.py` `_prog`, `_update_best_from_commit`) |
|---|---|---|
| Reference state | first verified-feasible state | first verified state, re-latched to the first **zero-severity** state |
| `ref_misfit` | uncapped | `min(max(ref_m or m, 1e-6), 0.030)` |
| Tie handling | strict `>` | `>=` with history rescan on re-latch |

The `MAS-Guided` rule was tuned during Task 21 against mock gates on seeds 101–105. Its effect on final scores relative to the `SAS` rule has never been measured for either arm.

---

## 2. Scope

### Step 1 — Measure first ($0, no code change to arms)
For each of the 10 runs in `runs/live_5seed_t21` and every `SAS` / `MAS-Guided-T1` run in a fresh mock `S4` (`MEDIUM` and `HIGH`):
- Collect every verified state each arm observed (`SAS`: replay with an instrumented `_record_verification`; `MAS-Guided`: verified commits plus `known_metrics`).
- Compute which state **each** rule would select, and its oracle composite.
- Report a table: arm × seed × rule → selected state hash, composite. This is the selection-sensitivity readout and goes into the ledger row whatever it shows.

### Step 2 — One implementation for both arms
- New `src/swarmbench/arms/selection.py` with `BestVerifiedTracker` implementing the current `MAS-Guided` rule (zero-severity latch, `0.030` cap, `>=` with rescan). This rule is adopted because it is the only one that handles a defective initial reference state; the brief records that it originated on the `MAS-Guided` side so readers can weigh that.
- `SASArm` (final pick and `revert_local`) and `MASGuidedArm` both use `BestVerifiedTracker`; delete the duplicated logic.
- Before wiring `SAS`, verify `EngineeringEnv.branch_invariant_severity` reads only observable quantities (state + `ForwardResult`, no ground truth). If it reads ground truth, STOP and report.

---

## 3. Binding Fairness Rules

- Standing rules in `docs/briefs/fairness-programme.md` apply.
- Do not choose or adjust the rule based on which arm it favours. Step 1 numbers are reported, not optimised.

---

## 4. Tests & Verification

1. New `tests/integration/test_task24_shared_selection.py`:
   - (i) Both arms call the same `BestVerifiedTracker` (spy).
   - (ii) Scripted sequences (dirty reference → clean frontier → Pareto regression) select the same state regardless of which arm drives the tracker.
   - (iii) Existing Task 20 revert test still passes unchanged.
2. Full `pytest -q`, `ruff`, `mypy --strict src`.
3. **$0 replay check on t21:** `MAS-Guided` 5/5 must reproduce exactly (pure refactor). `SAS` may diverge only where its final pick or a `revert_local` target changes; list each divergent seed with old vs new composite.
4. Mock gates into `runs/task24_gates/`; `FIXED` PASS; verdicts verbatim.
5. No live LLM spend.

## 5. Close
`docs/LEDGER.md` Task 24 row (including the Step 1 table summary); commit on `task-24`; do not push or merge.
