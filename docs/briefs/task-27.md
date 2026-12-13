# Implementation Brief — Task 27: Pre-Registered Variance-Matched Live Rematch Across Tiers, Arms, and Sensitivity Modes

- **Phase:** Fairness & completeness programme, live measurement task
- **Branch:** `task-27` from `main` (`79e9fad`, after Tasks 22–26 merged)
- **Dependencies:** Tasks 22–26 (`swarmbench live-rematch`)
- **Spec References:** §1, §2 Rule 1, §3, §6, §8 (Gates S4 & S5), `docs/DEVIATIONS.md` C10–C11

---

## 1. Purpose & Pre-Registration Basis

Produce the frozen live matched-budget evaluation across all four experimental arms (`SAS`, `MAS-Prose`, `MAS-TypedGate`, `MAS-Guided`), both active budget tiers (`MEDIUM` and `HIGH`), both sensitivity modes (`Tier-1` exact adjoint and `Tier-2` `--no-exact-adjoint` black-box), and both tuning (`101..105`) and untouched held-out (`301..305`) seeds.

### Empirical Variance & Power Allocation (Fixed Pre-Launch)
From historical identical-code `SAS` live runs (`t20` vs `t21`, `df = 5`), within-seed replicate SD is `2.357` pts (`var = 5.554`), and `t21` `R = 1` paired difference SD (`MAS-Guided-T1 - SAS`, `df = 4`) is `3.035` pts (`var = 9.210`), decomposing into `sigma_seed^2 ≈ 2.303` and `sigma_rep_pair^2 ≈ 6.908` (~75% single-run sampling noise). Rather than spending uniformly across 30–60+ pt baseline gaps, runs are allocated proportionally to variance/effect-size sensitivity across four fixed-horizon stages:

| Stage | Matrix (`gemini-3.8-flash`, `netflow`, `temp=0.0`) | Seeds × Reps × Arms | Runs | `--max-total-usd` (worst-case cap) | Expected API Spend | Precision / Role |
|---|---|---|---|---|---|---|
| **Stage 1** | Tier-1 `MEDIUM` (`$0.25 / 60 SU`): `SAS`, `MAS-Guided-T1` | `10` (`101..105 + 301..305`) × `R=2` × `2` | `40` | `$10.00` | `~$4.60–$5.20` | `df=9`, `95% t-CI ≈ ±1.72 pts`, `MDE(80%) ≈ ±2.39 pts`, `df=10` ANOVA noise floor |
| **Stage 2** | Tier-1 `HIGH` (`$0.60 / 120 SU`): `SAS`, `MAS-Guided-T1` | `10` (`101..105 + 301..305`) × `R=2` × `2` | `40` | `$24.00` | `~$9.50–$11.50` | Same `df=9`, `95% t-CI ≈ ±1.72 pts` at `$0.60 / 120 SU` |
| **Stage 3a** | Tier-2 Black-Box `MEDIUM` + `HIGH` (`--no-exact-adjoint`): `SAS`, `MAS-Guided-T2` | `10` (`101..105 + 301..305`) × `R=1` × `2` × `2` tiers | `40` | `$17.00` (`$5` MED + `$12` HIGH) | `~$7.50–$9.00` | `df=9` paired across 10 seeds (>99% power for `+10..+15 pt` `HIGH` separation) |
| **Stage 3b** | 4-Arm Ablation `MEDIUM` (`$0.25 / 60 SU`): `MAS-Prose`, `MAS-TypedGate` | `5` (`101..105`) × `R=1` × `2` | `10` | `$2.50` | `~$1.90` | Pairs with Stage 1 `r1` (`101..105`) for full 4-arm ablation (>99.9% power for `+40..+62 pt` margin) |
| **Total** | **Complete Portfolio** | — | **`130`** | **`$53.50`** | **`~$23.50–$27.60`** | Covers all 4 arms, both tiers, Tier-1 & Tier-2, held-out seeds, and replicate noise floor |

## 2. Pre-Registered Decision Rule & Fixed-Horizon Stage Gates

1. **Zero code/prompt/constant edits** are permitted once Stage 1 begins (`DEVIATIONS.md` C10 freeze rule). If a harness defect is uncovered, STOP and open a new task.
2. **Pre-registered headline verdict (`classify_paired_verdict`):** Reported separately for `spec_seeds` (`101..105`), `heldout_seeds` (`301..305`), and `pooled_seeds` (`10` seeds) at `alpha = 0.05`:
   - `MAS_BETTER` iff `mean_diff > 0` AND 95% paired bootstrap `ci_low > 0`.
   - `SAS_BETTER` iff `mean_diff < 0` AND 95% paired bootstrap `ci_high < 0`.
   - `INCONCLUSIVE` whenever the 95% paired bootstrap CI includes `0.0`.
3. **No p-value peeking between stages:** Stages 1 -> 2 -> 3a -> 3b are fixed-horizon stages gated **solely** on technical guardrails after each stage:
   - `0` budget overdrafts (`overdraft_detected == False`, `spent <= cap` on 100% of runs).
   - `0` corrupted commits and `0` invariant violations on `MAS-Guided-T1`, `MAS-Guided-T2`, and `MAS-TypedGate` (unguarded `MAS-Prose` violations in Stage 3b are expected and logged verbatim).
   - `100%` `$0` trace-replay parity (`replay_verified == True` on 100% of runs).
   - `0` `MAX_TOKENS` truncations on `raw_max_thinking_tokens == 0` recovery calls (`max_tokens_thinking_off == 0`), unless restricted to final-turn USD-clamped tail calls (`effective_max_output_tokens < 1024`), which must be inspected and reported verbatim.
   - `0` runs with `stop_reason == "backstop"`.
   - Live API auth/quota errors (`401/403/429/5xx`) -> STOP and report immediately; never substitute mock outputs.

## 3. Output Layout & Close

- Outputs (gitignored under `runs/`):
  - `runs/live_fair_t27/stage1_tier1_medium/`
  - `runs/live_fair_t27/stage2_tier1_high/`
  - `runs/live_fair_t27/stage3a_tier2_blackbox/`
  - `runs/live_fair_t27/stage3b_ablation_medium/`
- Close: record all pre-registered verdicts (`MAS_BETTER` / `SAS_BETTER` / `INCONCLUSIVE`), bootstrap & Student's `t` 95% CIs, pooled within-seed SD noise floor, efficiency/compaction/stranded-USD metrics, and `MAX_TOKENS` audit verbatim in `docs/LEDGER.md` Task 27 row; commit on `task-27`.
