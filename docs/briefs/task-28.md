# Implementation Brief — Task 28: Pre-Registered Variance-Matched Live Rematch on Track 1 (`ressim`)

- **Phase:** Track 1 (`ressim`) live rematch mirroring Task 27 pre-registered design
- **Branch:** `task-28-ressim-live` from `main` (`dfd145f8cb976f3dd0ce86acbf4aab3b75613475`)
- **Frozen Code Commit:** `9ead6ff2c9a891a51d55dbe03914ec9e98a5a3d0` (re-frozen after user-approved pre-held-out `C12` amendment; zero code, prompt, tool-schema, or constant changes permitted across all live stages per `docs/DEVIATIONS.md` C10–C12; the pre-registration commit modifies only `docs/DEVIATIONS.md` and `docs/briefs/task-28.md`)
- **Simulator Version:** `ressim 0.1.0` (`differentiable-reservoir-simulator` `main` `eb343d4`, out-of-scope / unmodified; imported in `/home/mohsen/swarm-bench/.venv`, Python `3.12.16`)
- **Model & Mode:** `gemini-3.8-flash`, `temperature = 0.0`, `ExecutionMode = LIVE_LLM_MEASURED`
- **Pricing File & SHA-256:** `pricing.toml`, `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade` (`$0.75/1M` uncached input, `$0.075/1M` cached input, `$3.75/1M` output, `$3.75/1M` thinking)
- **Spec References:** §1, §2 Rule 1, §3, §5 (Track 1 `ressim`), §6, §8 (Gates S4 & S5), `docs/DEVIATIONS.md` C5, C10–C12

---

## 1. Phase 0 Compatibility Summary (`$0` Live Spend)

1. **Environment check:** `ressim 0.1.0` (`eb343d4`, post PR #34 one-pass assembly/CPRW perf merge, PR #35 signed solver-rate material-balance ledger, and PR #38 LIM-20 fix) is installed and importable in `/home/mohsen/swarm-bench/.venv` (`is_ressim_available() == True`; zero skips with `RESSIM_NOT_INSTALLED`).
2. **Offline API & gradient smoke:** Verified `generate_ressim_instance`, `ressim.run_case`, and `ressim.compute_gradient(..., on_unverified="error")` on both the `15x15x1` fine grid and the `5x5x1` coarse proxy for `RateBHPMisfitObjective` (`[PermMultiplierSpec]`) and `EconomicNPVObjective` (`[PermMultiplierSpec, WellControlSpec]`). Verified all 10 target seeds (`101..105` spec, `301..305` held-out) carry 3 discrete defects each, `0.00` initial score, and `100.00` ground-truth score.
3. **Small `swarm-bench`-side compatibility fixes committed in `6bf15e6` (zero simulator, arm prompt, or scheduler constant changes):**
   - `src/swarmbench/gates/merge_gate.py` (`_allows_initial_fault_recovery`): Guarded the monotonicity check `cand.mass_residual > head.mass_residual + 1e-12` (and `energy_residual`) with `head.mass_residual >= self._conservation_tol` so sub-tolerance Newton convergence dust (`~2e-13..6e-11 << 1e-4`, exposed after simulator PR #35) does not deadlock single-branch discrete repairs on `ResSimEnv` (e.g., seeds `102`, `302`, `304`), while still strictly rejecting any transition to `>= 1e-4`. Task 27 `NetFlowEnv` replay parity remains `100%` bit-for-bit identical.
   - `src/swarmbench/config.py` + `src/swarmbench/cli.py`: Added `RESSIM_HELDOUT_SEEDS = NETFLOW_HELDOUT_SEEDS` (`301..305`) and enabled `--heldout` on `--track ressim` in `swarmbench live-rematch` (previously gated on `args.track == "netflow"`).
   - `.gitignore` + `benchmarks/live/rematch.py`: Ignored `.vscode/` so `provenance.git_dirty == False`; added flushed per-run progress output and single transient `"HTTP transport failed"` run-level retry (never on `401/403/429/4xx/5xx`) with explicit `orphaned_retry_usd` and `total_api_spend_including_orphaned_usd` tracking enforced under `--max-total-usd`.
4. **Offline 4-arm smoke & full suite (`$0` spend):** Offline `MOCK_MECHANICS` `MEDIUM` smoke on seeds `101` & `302` executed all four arms (`SAS` `98.37/99.25`, `MAS-Guided-T1` `90.51/96.15`, `MAS-TypedGate` `53.54/30.00`, `MAS-Prose` `0.00/0.00`) plus Tier-2 (`SAS` `87.05/96.76`, `MAS-Guided-T2` `39.76/66.07`) with `0` overdrafts and `12/12` (`100%`) `$0` replay parity. Full suite after Phase 0b (`9ead6ff`): **`193 passed, 0 failed, 0 skipped`** (`tests/integration/test_task28_ressim_compatibility.py` adds 4 tests); `ruff check` and `mypy --strict src` clean.

### 1.5 Pre-Held-Out Amendment (`docs/DEVIATIONS.md` C12)

- Initial Stage 1 launch on `86f621a` was halted after `14` completed + `1` partial run across `spec_seeds` `101..104` only (`$2.084942` real API spend, archived in `runs/live_fair_t28_halted_86f621a/`; **`0 / 5` held-out seeds `301..305` executed live**) when live traces showed `13 / 14` runs scored `0.00` guessing undocumented unit-mode strings for `bhp_unit_mode` (`'BAR'`, `'SI'`, `'MPA'`, `'METRIC'`, `'BARA'`) while the single run that found `'SI_MPA'` (`s103 r1 SAS`) scored `99.91`.
- With explicit user approval, commit `9ead6ff` added optional `EngineeringEnv.discrete_domain()` (`{}` on `NetFlowEnv`, leaving all arm prompts and all 130 Task 27 `NetFlowEnv` trace replays byte-identical) returning sorted legal enum tuples on `ResSimEnv`, surfaced symmetrically in `EnvToolBox.read_state_payload`.
- **Hard cumulative spend ceiling:** Individual clean stage `--max-total-usd` caps remain `$10.00` (Stage 1), `$24.00` (Stage 2), `$17.00` (Stage 3), and `$2.50` (Stage 4), AND cumulative real API spend across (`$2.084942` pre-amendment halt + clean Stages 1–4) MUST NOT exceed `$53.50` (verified prior to every stage launch: `2.084942 + clean_real_spend_so_far + next_stage_cap <= 53.50`; Stage 4 is dropped if clean Stages 1–3 settle `> $25.00` or if `2.084942 + clean_real_spend_so_far + 2.50 > 53.50`).

---

## 2. Pre-Registered Stage Matrix & Hard Spend Caps

Track 1 (`ressim`) matched-budget tier caps (`src/swarmbench/config.py::RESSIM_BUDGET_CAPS`, `DEVIATIONS.md` C5): `MEDIUM = $0.25 / 36.0 SU`, `HIGH = $0.60 / 72.0 SU`.

| Stage | Matrix (`gemini-3.8-flash`, `ressim`, `temp=0.0`) | Seeds × Reps × Arms | Runs | Hard Cap (`--max-total-usd`) | Role / Drop Rule |
|---|---|---|---|---:|---|
| **Stage 1** | Tier-1 (`ressim.compute_gradient`) `MEDIUM` (`$0.25 / 36 SU`): `SAS`, `MAS-Guided-T1` | `10` (`101..105 + 301..305`) × `R=2` × `2` | `40` | `$10.00` | Primary `MEDIUM` paired comparison (`df=9`) + replicate noise floor |
| **Stage 2** | Tier-1 (`ressim.compute_gradient`) `HIGH` (`$0.60 / 72 SU`): `SAS`, `MAS-Guided-T1` | `10` (`101..105 + 301..305`) × `R=2` × `2` | `40` | `$24.00` | Primary `HIGH` paired comparison (`df=9`) + replicate noise floor |
| **Stage 3** | Tier-2 Black-Box (`--no-exact-adjoint`) `MEDIUM` + `HIGH`: `SAS`, `MAS-Guided-T2` | `10` (`101..105 + 301..305`) × `R=1` × `2` × `2` tiers | `40` | `$17.00` (`$5` MED + `$12` HIGH) | Black-box generalization (`0` adjoint calls allowed) |
| **Stage 4** | 4-Arm Ablation `MEDIUM` (`$0.25 / 36 SU`): `MAS-Prose`, `MAS-TypedGate` | `5` (`101..105`) × `R=1` × `2` | `10` | `$2.50` | Pairs with Stage 1 `r1` (`101..105`); **run last, dropped only if Stages 1–3 settle `> $25.00` total** |
| **Total** | **Complete Track 1 Portfolio** | — | **`130`** | **`$53.50`** | Any stage hitting its cap stops immediately; report rather than topping up |

---

## 3. Pre-Registered Decision Rule & Fixed-Horizon Stage Gates

1. **Freeze rule (`DEVIATIONS.md` C10–C11):** Zero code, prompt, tool-schema, or constant edits are permitted once Stage 1 begins. If a harness defect is uncovered, STOP and report.
2. **Pre-registered headline verdict (`classify_paired_verdict`):** Unit of analysis is paired seed-level replicate means (`candidate_arm_seed_mean - baseline_arm_seed_mean`). Reported separately for `spec_seeds` (`101..105`), `heldout_seeds` (`301..305`), and `pooled_seeds` (`10` seeds) using `10,000` paired bootstrap resamples at `alpha = 0.05` (alongside paired Student's `t` 95% CI, `df = n_seeds - 1`, and ANOVA pooled within-seed SD):
   - `MAS_BETTER` iff `n_seeds >= 2`, `mean_diff > 0`, AND 95% paired bootstrap `ci_low > 0`.
   - `SAS_BETTER` iff `n_seeds >= 2`, `mean_diff < 0`, AND 95% paired bootstrap `ci_high < 0`.
   - `INCONCLUSIVE` whenever the 95% paired bootstrap CI includes `0.0`.
3. **No p-value peeking between stages:** Stages `1 -> 2 -> 3 -> 4` are gated solely on technical integrity checks after each stage:
   - `0` budget overdrafts (`overdraft_detected == False`, `spent <= cap` on `100%` of runs).
   - `0` corrupted commits on `MAS-Guided-T1`, `MAS-Guided-T2`, and `MAS-TypedGate` (`MAS-Prose` violations in Stage 4 are expected and logged verbatim).
   - `100%` `$0` trace-replay parity (`replay_verified == True` on `100%` of runs).
   - `0` `backstop` stops (`stop_reason == "backstop"`).
   - `0` `evaluate_adjoint` calls across all Stage 3 (`--no-exact-adjoint`) runs.
   - Live API auth/quota/server errors (`401/403/429/5xx`) -> STOP and report immediately; never substitute mock outputs.

---

## 4. Output Layout & Close

- Gitignored run directories under `runs/live_fair_t28/`:
  - `runs/live_fair_t28/stage1_tier1_medium/`
  - `runs/live_fair_t28/stage2_tier1_high/`
  - `runs/live_fair_t28/stage3_tier2_blackbox/`
  - `runs/live_fair_t28/stage4_ablation_medium/` (if Stages 1–3 settle `<= $25.00`)
- Close: write `docs/reports/task-28-ressim-live.md` in Task 27's format, append `docs/LEDGER.md` Task 28 row, update `README.md` (honesty-firewall clean), and commit on `task-28-ressim-live` without pushing.
