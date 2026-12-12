# Implementation Brief — Task 26: Fair Live Rematch at `MEDIUM` and `HIGH`

- **Phase:** Fairness programme, measurement task
- **Branch:** `task-26` from `main` after Tasks 22–25 are merged
- **Dependencies:** Tasks 22–25
- **Spec References:** §2 Rule 1, §3, §6, §8

---

## 1. Purpose

Produce the first `SAS` vs `MAS-Guided-T1` comparison that (a) gives both arms the same stopping rule, recovery rule, context handling, and selection rule, (b) uses replicates and a pre-registered decision rule, and (c) includes held-out seeds. Task 21 numbers are no longer comparable once Tasks 22–24 change arm behaviour, so `MEDIUM` is re-measured alongside `HIGH`.

## 2. Configuration

- Harness: `swarmbench live-rematch` (Task 25). No code changes in this task; if a bug is found, STOP and open a new task.
- Arms: `SAS`, `MAS-Guided-T1`. Model `gemini-3.8-flash`, track `netflow`, `temperature=0.0`, `max_steps=None`, default `max_llm_calls`.
- Seeds: spec `101–105` plus held-out `301–305`. Replicates `R = 3`.
- Tiers, in order: `MEDIUM` (`$0.25 / 60 SU`), then `HIGH` (`$0.60 / 120 SU`).
- Outputs: `runs/live_fair_t26/MEDIUM/…`, `runs/live_fair_t26/HIGH/…`.

## 3. Cost (requires explicit user approval of `--max-total-usd` before starting)

| Tier | Runs (2 arms × 10 seeds × 3 reps) | Worst case (cap × runs) | Expected (from t21 spend; HIGH extrapolated) |
|---|---|---|---|
| `MEDIUM` | 60 | `$15.00` | ≈ `$7` |
| `HIGH` | 60 | `$36.00` | ≈ `$15–25` |
| **Total** | 120 | **`$51.00`** | ≈ `$22–32` |

Cheaper options if needed: `R = 2` (−33%), or held-out seeds at `MEDIUM` only. Any reduction is stated in the report.

## 4. Run Protocol & STOP Conditions

1. Run `MEDIUM` first. Before starting `HIGH`, all must hold across every `MEDIUM` run: `0` overdrafts, `0` corrupted commits, `0` invariant violations, 100% `$0` replay parity, `0` `MAX_TOKENS` on calls with thinking off, `0` runs with `stop_reason="backstop"`. Any failure → STOP and report; do not start `HIGH`.
2. Same checks after `HIGH`.
3. Live API auth/quota errors (`401/403/429`) → STOP and report; do not substitute mock results.

## 5. Report (per tier; spec seeds, held-out seeds, pooled)

- Pre-registered verdict (`MAS_BETTER` / `SAS_BETTER` / `INCONCLUSIVE`) with mean diff, paired bootstrap CI, t-CI, sign counts.
- Per-seed table: replicate mean and range of composite for each arm, plus defect / calibration / optimisation components.
- Noise floor: pooled within-seed replicate sd per arm.
- Efficiency, side by side: USD, SU, utilisation, stranded budget at stop, completion rate, `stop_reason` distribution, LLM calls, compactions.
- `MAX_TOKENS` events with thinking/output token split, separated by thinking on/off.
- Descriptive comparison to Task 21 only (no claims, since arm behaviour changed).
- Behaviour notes for `MAS-Guided`'s absolute SU thresholds at `HIGH` (reported, not changed).

## 6. Close
`docs/LEDGER.md` Task 26 row with the verdicts verbatim; commit the ledger on `task-26` (`runs/` stays untracked); do not push or merge.
