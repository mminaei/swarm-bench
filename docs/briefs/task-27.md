# Implementation Brief — Task 27: Fair Live Rematch Across Tiers and Sensitivity Modes

- **Phase:** Fairness & completeness programme, live measurement task
- **Branch:** `task-27` from `main` after Tasks 22–26 are merged
- **Dependencies:** Tasks 22–26 (`swarmbench live-rematch`)
- **Spec References:** §1, §2 Rule 1, §3, §6, §8 (Gates S4 & S5)

---

## 1. Purpose

Produce the first live matched-budget evaluation where all compared arms share identical stopping, truncation recovery, context compaction, best-verified-state selection, discrete prompt references, and Tier-2 `run_coarse` guidance, evaluated with replicates (`R = 3`), a pre-registered decision rule, and held-out seeds (`301..305`).

## 2. Primary & Extended Live Matrices

- **Harness:** `swarmbench live-rematch` (Task 25). Zero code changes in this task; if a bug is discovered, STOP and open a new task.
- **Primary Matrix (Gate S4 — Tier-1 Exact Adjoint):**
  - Arms: `SAS`, `MAS-Guided-T1` (or full 4-arm ablation `--arms SAS MAS-Prose MAS-TypedGate MAS-Guided-T1`).
  - Model: `gemini-3.8-flash`, track `netflow`, `temperature=0.0`, `--seeds 101,102,103,104,105 --heldout`, `--replicates 3`.
  - Tiers in order: `MEDIUM` (`$0.25 / 60 SU`), then `HIGH` (`$0.60 / 120 SU`).
  - Outputs: `runs/live_fair_t27/tier1_MEDIUM/…`, `runs/live_fair_t27/tier1_HIGH/…`.
- **Extended Black-Box Matrix (Gate S5 — Tier-2 No Exact Adjoint):**
  - Command adds `--arms SAS MAS-Guided-T2 --no-exact-adjoint` across `MEDIUM` and `HIGH` into `runs/live_fair_t27/tier2_MEDIUM/…` and `runs/live_fair_t27/tier2_HIGH/…`.

## 3. Cost (requires explicit user approval of `--max-total-usd` before starting)

| Matrix | Runs (arms × 10 seeds × 3 reps) | Worst case (cap × runs) | Expected spend |
|---|---|---|---|
| Primary Tier-1 `MEDIUM` (`SAS`, `MAS-Guided-T1`) | 60 | `$15.00` | ≈ `$7` |
| Primary Tier-1 `HIGH` (`SAS`, `MAS-Guided-T1`) | 60 | `$36.00` | ≈ `$15–25` |
| **Primary Subtotal** | **120** | **`$51.00`** | **≈ `$22–32`** |
| Extended Tier-2 (`MEDIUM` + `HIGH`, `--no-exact-adjoint`) | 120 | `$51.00` | ≈ `$20–30` |

Cheaper options if desired: `--replicates 2` (−33%), or held-out seeds at `MEDIUM` only. Any scope reduction is stated verbatim in the report.

## 4. Run Protocol & STOP Conditions

1. Run `MEDIUM` first. Before starting `HIGH`, all must hold across every `MEDIUM` run: `0` overdrafts, `0` corrupted commits, `0` invariant violations, 100% `$0` replay parity, `0` `MAX_TOKENS` on calls with thinking off, and `0` runs with `stop_reason="backstop"`. Any failure → STOP and report; do not start `HIGH`.
2. Same checks after `HIGH` (and before/after Tier-2 if approved).
3. Live API auth/quota errors (`401/403/429`) → STOP and report; never substitute mock results.

## 5. Close

Record the pre-registered verdicts (`MAS_BETTER` / `SAS_BETTER` / `INCONCLUSIVE`), CIs, noise floor, efficiency metrics, and `MAX_TOKENS` audit verbatim in `docs/LEDGER.md` Task 27 row; commit on `task-27` (`runs/` stays untracked); do not push or merge.
