# Implementation Brief — Task 25: Versioned Live Harness, Replicates, Paired Statistics, Held-Out Seeds

- **Phase:** Fairness programme, findings F5, F6, F7
- **Branch:** `task-25` from `main` after Task 24 is merged
- **Dependencies:** Tasks 22–24 (`stop_reason`, compaction counts, stranded budget, shared selection), `benchmarks/gates/harness/stats.py` (`paired_bootstrap_ci_by_seed`)
- **Spec References:** §2 Rule 1 (honest verdicts), §5 (fixed benchmark seeds), §7 (execution modes), §8 (S4 decision rule)

---

## 1. Verified Diagnosis

1. **Unversioned driver (F7).** Every live rematch since Task 17 ran from agent scratch scripts (`run_task17_live.py` … `run_task21_live.py`) that are not in git, so results cannot be reproduced or reviewed from the repo.
2. **Single runs dominated by noise (F5).** `SAS` code was effectively unchanged between Tasks 20 and 21, yet per-seed composites moved `+1.14, −1.30, +1.98, −5.71, +4.00` (s101–s105) while the 5-seed mean moved `0.02` (`93.800 → 93.822`). The t21 paired gap `MAS − SAS` per seed was `−5.28, −0.94, −5.74, +0.17, +0.55`: mean `−2.248`, sd `3.03`, 95% t-CI ≈ `[−6.0, +1.5]` → not distinguishable from zero. Per-seed "winners" are not meaningful from single runs.
3. **Seed contamination (F6).** All `MAS-Guided` tuning constants and the `SAS` prompt were developed against seeds 101–105 (mock gates and live rematches). Held-out seeds `301–305` are verified usable: 3 discrete defects each, repaired ground truth `100.0`, initial state `0.0`.

---

## 2. Scope

### Fix 1 — Versioned live harness
- `benchmarks/live/rematch.py` plus CLI `swarmbench live-rematch` with arguments: `--arms`, `--tier`, `--seeds` (default spec seeds), `--heldout` (adds `NETFLOW_HELDOUT_SEEDS`), `--replicates R`, `--model`, `--temperature`, `--max-total-usd`, `--out`.
- Port the logic from the Task 21 scratch driver: always fresh runs (no reuse), `$0` replay audit of every run (`final_state_hash`, composite, `spent_usd`), `MAX_TOKENS` audit split by thinking-on/off, plus the new fields `stop_reason`, `compactions`, `stranded_usd_at_stop`, `stranded_su_at_stop`.
- Directory layout: `<out>/<tier>/s<seed>/r<k>/<arm>/`.

### Fix 2 — Cost guard
- Before any call: `worst_case = n_runs × tier max_usd`. Refuse to start unless `--max-total-usd >= worst_case`. Track cumulative actual spend and stop cleanly (no new runs) if it would exceed `--max-total-usd`.

### Fix 3 — Statistics (`benchmarks/live/stats.py`)
- Per (arm, seed): replicate mean, min/max, sd.
- Per arm: pooled within-seed replicate sd (the noise floor).
- Paired arm difference on **seed-level replicate means**: mean, median, paired bootstrap 95% CI (reuse `paired_bootstrap_ci_by_seed`), t-CI, sign counts. Report separately for spec seeds, held-out seeds, and pooled.
- Efficiency reported **side by side, never merged into one score**: USD, SU, budget utilisation (USD and SU), stranded budget, completion rate, `stop_reason` distribution, LLM calls.

### Fix 4 — Pre-registered decision rule
- Written into every summary **before** results are filled in, matching Gate S4: `MAS_BETTER` if mean diff > 0 and CI low > 0; `SAS_BETTER` if mean diff < 0 and CI high < 0; otherwise `INCONCLUSIVE`. Applied per tier and per seed set. No other headline wording permitted.

### Fix 5 — Held-out seeds
- `src/swarmbench/config.py`: `NETFLOW_HELDOUT_SEEDS: Final[tuple[int, ...]] = (301, 302, 303, 304, 305)`.
- New test (do not edit the existing seed-isolation test) asserting no `301–305` integer literals in `src/swarmbench/{arms,llm,scheduler}`.
- Record **DEVIATIONS C10**: spec §5 seeds remain the primary reported set; held-out seeds are an added robustness set never used for tuning; freeze rule — after the first held-out live run, any arm or constant change requires a new task that re-runs every reported condition.

### Fix 6 — Honest labelling
- Summaries (`summary.json`, `summary.md`) carry `execution_mode = LIVE_LLM_MEASURED`, model id, git commit, dirty flag, pricing hash, and pass `tests/unit/test_claims_grep.py`.

---

## 3. Binding Fairness Rules

- Standing rules in `docs/briefs/fairness-programme.md` apply.
- No arm code changes in this task.

---

## 4. Tests & Verification

1. `tests/unit/test_live_stats.py`: synthetic cases for each decision-rule outcome; reproduce t21 numbers (mean `−2.248`, t-CI ≈ `[−6.0, +1.5]`, `INCONCLUSIVE`).
2. `tests/integration/test_live_rematch_harness.py`: end-to-end dry run in `MOCK_MECHANICS` (2 arms × 2 seeds × 2 replicates) producing the full summary schema; cost-guard refusal and mid-run stop; `$0` replay audit exercised against an existing `runs/live_5seed_t21` run directory (skip cleanly if absent).
3. Held-out literal test; existing suite unchanged and green; `ruff`, `mypy --strict src`.
4. No live LLM spend in this task.

## 5. Close
`docs/LEDGER.md` Task 25 row; commit on `task-25`; do not push or merge.
