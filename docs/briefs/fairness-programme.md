# Fairness Programme — Tasks 22–26 (SAS vs MAS-Guided, pre-HIGH tier)

- **Goal:** make the `SAS` vs `MAS-Guided-T1` comparison fair and statistically readable before the `HIGH` tier (`$0.60 / 120.0 SU`) is run live.
- **Baseline:** `main` at `488b85e` (Task 21 merged). Live evidence: `runs/live_5seed_t21`, `runs/live_5seed_t20`.
- **Principle:** each task removes a *harness or measurement* asymmetry. No task may tune either arm's algorithm toward a better score. Mock-gate `CALIBRATE` verdicts may change as a consequence; they are reported verbatim and never tuned toward.

## Verified findings that motivate the programme

| # | Finding | Who it hurts | Evidence |
|---|---|---|---|
| F1 | Per-arm step/round ceilings differ: `SAS` ≤ `max_steps` = 40 LLM calls; `MAS-Prose`/`MAS-TypedGate` ≤ `max_steps // 4` = 10 rounds; `MAS-Guided` ≤ 40 rounds (C7). | `SAS` at `HIGH` (also Prose/TypedGate in S4) | `sas.py` L157, `mas_prose.py` L260, `mas_typed_gate.py` L615. Fitting live t21 SAS per-step cost: 40 calls ≈ `$0.34–0.35` of `$0.60` at `HIGH`. Never binding at `MEDIUM` (max 25 calls). |
| F2 | `SAS` ends its run on any no-tool-call response once its state is verified, even if the response was `MAX_TOKENS`-truncated; typed workers get a recovery substep (thinking 0, Gemini-3 headroom). | `SAS` (latent; 0 SAS truncations in t20/t21) | `sas.py` L188–202 vs `mas_typed_gate.py` L288–293. |
| F3 | Fail-closed reservation (C4) prices every prompt token as uncached. `SAS`'s single growing transcript (every tool output re-embeds full state + all static bounds) hits a reservation cliff while budget remains. | `SAS` (and MAS worker threads, smaller scale) | t21 s101: last call needed ≈ `$0.096` reserved vs `$0.094` left (forced thinking-off), next call refused with `$0.0865` (34.6%) unspent; same on s102/s103. Projected `HIGH` cliff ≈ step 45–46 with ≈ `$0.20` stranded even after F1 is fixed. |
| F4 | Best-verified-state selection differs: `SAS` uses an uncapped first-verified reference; `MAS-Guided` uses a zero-severity latch and a `0.030` reference cap tuned in Task 21. | Unknown (unmeasured) | `sas.py` L122–140 vs `mas_guided.py` `_prog` / `_update_best_from_commit`. |
| F5 | Measurement: one run per (arm, seed); same-code `SAS` per-seed swing t20→t21 up to `5.71` points (s104) while the 5-seed mean moved `0.02`. t21 paired gap `MAS − SAS = −2.248`, sd `3.03`, 95% t-CI ≈ `[−6.0, +1.5]` → inconclusive. | Both | `docs/LEDGER.md` Task 20/21 rows. |
| F6 | Evaluation seeds = tuning seeds: every `MAS-Guided` constant (`sharpening_beta 2.75`, `min_branch_solver_grant 5.0`, `0.24` cal weight, `0.030` ref cap, 50/60/120 SU thresholds) and the `SAS` prompt were developed against seeds `101–105`. | Validity of any claim | Tasks 15–21 history. Held-out seeds `301–305` verified: 3 defects each, repaired ground truth = `100.0`, initial = `0.0`. |
| F7 | Live drivers exist only as agent scratch files (`run_task17_live.py` … `run_task21_live.py`), outside git. | Reproducibility | Scratch directory listing. |

## Tasks (strict order; each branches from `main` after the previous one is merged)

| Task | Title | Fixes | Live spend |
|---|---|---|---|
| 22 | Uniform budget-driven stopping, stop reasons, and turn recovery | F1, F2 | none ($0 replay only) |
| 23 | Shared context compaction under fail-closed reservation + stranded-budget metric | F3 | one smoke run (≤ `$0.25`) |
| 24 | One shared best-verified-state selection rule | F4 | none ($0 replay only) |
| 25 | Versioned live harness, replicates, paired statistics, held-out seeds | F5, F6, F7 | none |
| 26 | Cross-arm prompt, Tier-2 `run_coarse`, and `MAS-Prose`/`MAS-TypedGate` ablation parity + report refresh | F8–F11 | none |
| 27 | Fair live rematch across tiers and sensitivity modes | — (measurement) | worst case `$51` primary (`$102` with Tier-2); needs explicit approval |

## Explicitly out of scope (and why)

- **`MAS-Guided` convergence lock-out** (a `CONVERGED` branch is never re-checked after coupled changes; t21 s103 stopped with 35 SU unused). This is `MAS-Guided`'s own termination design, not an asymmetry against `SAS`. Changing it is algorithm tuning; if wanted, it becomes a separate algorithm task evaluated on fresh held-out seeds only.
- **Tier-dependent absolute SU thresholds in `MAS-Guided`** (`<= 50`, `> 60`, `<= 120`). Report how they behave at `HIGH`; do not retune them (that would be tuning on evaluation seeds).
- **Cache-aware live reservation.** Rejected: implicit Gemini caching is not guaranteed, so a cache miss on ~80k tokens would overdraw by ~`$0.054`, violating spec Rule 4 / C4. Gemini *explicit* context caching (guaranteed cached pricing) is a possible future task, not part of this programme.

## Standing rules for every task in the programme

- No changes to `BudgetLedger` caps, `pricing.toml`, conservation tolerances, oracle scoring, `MergeGate` `1.0 SU` cost, or gate thresholds.
- No arm-name branching in `MockLLMClient`; no benchmark or held-out seed literals in `src/swarmbench/{arms,llm,scheduler}`.
- No existing test modified or weakened. If an existing test depends on behaviour a task intentionally changes, **STOP and report**; do not edit the test.
- `ruff check src benchmarks tests`, `mypy --strict src`, full `pytest -q` green before close; mock gates run and every verdict recorded verbatim.
- Close: `docs/LEDGER.md` row in the Task 21 row format, commit on the task branch, do not push or merge.
