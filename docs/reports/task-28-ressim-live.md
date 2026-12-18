# Task 28 — Pre-Registered Variance-Matched Live Rematch Report on Track 1 (`ressim`, `gemini-3.8-flash`)

- **Execution Mode:** `LIVE_LLM_MEASURED`
- **Model ID:** `gemini-3.8-flash` (`temperature = 0.0`)
- **Track:** `ressim` (`15x15x1` 5-spot channelized two-phase oil-water waterflood + `5x5x1` coarse proxy; 4 quadrant permeability multipliers, 5 well controls, 3 Volve/SPE10-modeled discrete traps)
- **Simulator Version:** `ressim 0.1.0` (`differentiable-reservoir-simulator` `main` `eb343d4`, untouched/out-of-scope)
- **Frozen Pre-Launch Git Commit:** `88cc7e058ff3584d779780688f7433b30240c504` (`task-28-ressim-live`, frozen code commit `9ead6ff2c9a891a51d55dbe03914ec9e98a5a3d0`, `git_dirty = false`, zero code/prompt/constant changes across all clean live stages per `docs/DEVIATIONS.md` C10–C12)
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade` (`pricing.toml`)
- **Brief:** `docs/briefs/task-28.md`

---

## 1. Pre-Registered Decision Rule, Phase 0 Compatibility & `C12` Amendment

- **Unit of analysis:** `paired_seed_level_replicate_means` (within-seed replicates are averaged per `(arm, seed)` first; ANOVA pooled within-seed SD is reported separately as the stochastic LLM noise floor).
- **Difference definition:** `candidate_arm_seed_mean - baseline_arm_seed_mean`.
- **Significance level:** `alpha = 0.05` (`10,000` paired bootstrap resamples + paired Student's `t` 95% CI with `df = n_seeds - 1`).
- **Allowed headline verdicts (`classify_paired_verdict`):**
  - `MAS_BETTER` iff `n_seeds >= 2`, `mean_diff > 0`, and 95% paired bootstrap `ci_low > 0`.
  - `SAS_BETTER` iff `n_seeds >= 2`, `mean_diff < 0`, and 95% paired bootstrap `ci_high < 0`.
  - `INCONCLUSIVE` otherwise (whenever the 95% paired bootstrap CI crosses `0.0`).
- **Partitioned reporting:** Every 10-seed stage reports `spec_seeds` (`101..105`), untouched `heldout_seeds` (`301..305`), and `pooled_seeds` (`10` seeds) separately.
- **Phase 0 compatibility (`6bf15e6`, `$0` spend):** Confirmed `ressim 0.1.0` (`eb343d4`) importable in `swarm-bench/.venv` (`is_ressim_available() == True`), `generate_ressim_instance`, `ressim.run_case`, and `ressim.compute_gradient(..., on_unverified="error")` working on `15x15x1` and `5x5x1` across all 10 seeds (`3` defects, `0.0` init, `100.0` ground truth). Applied minimal `swarm-bench`-side fixes: (a) guarded `MergeGate._allows_initial_fault_recovery` monotonicity check with `head.*_residual >= self._conservation_tol` so post-PR #35 sub-`1e-4` Newton dust (`~3e-13..6e-11`) no longer deadlocks multi-branch discrete repairs on seeds `102`, `302`, and `304`; (b) enabled `--heldout` (`301..305`) for `--track ressim` in `swarmbench live-rematch`; (c) ignored `.vscode/` for `git_dirty = false` and added single transient transport-timeout retry with `orphaned_retry_usd` accounting in `benchmarks/live/rematch.py`.
- **`C12` pre-held-out amendment (`9ead6ff` / `88cc7e0`, `docs/DEVIATIONS.md` C12):** Initial Stage 1 launch on `86f621a` was halted after `14` completed + `1` partial run on `spec_seeds` `101..104` only (`$2.084942` real API spend, archived in `runs/live_fair_t28_halted_86f621a/`; **`0 / 5` held-out seeds `301..305` executed**) because `ResSimEnv` never exposed its discrete enum vocabulary (`"SI_MPA"` vs `"FIELD_PSI_MISMATCH"`), causing `13 / 14` runs to score `0.00` playing string hangman while `s103 r1 SAS` scored `99.91` on its 11th guess. With explicit user approval, `EngineeringEnv.discrete_domain()` was added (`{}` on `NetFlowEnv`, leaving all arm prompts and Task 27 replays byte-identical; sorted legal enum tuples on `ResSimEnv` surfaced symmetrically via `read_state_payload`), full suite reached **`193 passed, 0 failed, 0 skipped`**, and `$2.084942` is counted inside the `$53.50` total cap.

---

## 2. Integrity, Cost & `MAX_TOKENS` Audit Summary (`129 / 130` Completed Runs on `88cc7e0`)

| Stage | Matrix | Runs | Worst-Case Cap | Settled Ledger USD | Orphaned / Aborted USD | Total Real API Spend | Overdrafts | `$0` Replay Parity | Backstop Stops | `MAX_TOKENS` (on / off) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1** | Tier-1 `MEDIUM` (`$0.25 / 36 SU`, `SAS`, `MAS-Guided-T1`, `10` seeds × `R=2`) | `40 / 40` | `$10.00` | `$2.690927` | `$0.000000` | `$2.690927` | `0` | `40 / 40` (`100%`) | `0` | `6 / 1` |
| **Stage 2** | Tier-1 `HIGH` (`$0.60 / 72 SU`, `SAS`, `MAS-Guided-T1`, `10` seeds × `R=2`) | `40 / 40` | `$24.00` | `$3.134160` | `$0.000000` | `$3.134160` | `0` | `40 / 40` (`100%`) | `0` | `11 / 2` |
| **Stage 3** | Tier-2 Black-Box `MEDIUM` + `HIGH` (`--no-exact-adjoint`, `SAS`, `MAS-Guided-T2`, `10` seeds × `R=1`) | `40 / 40` | `$17.00` | `$2.719423` | `$0.000000` | `$2.719423` (`0` adjoint calls) | `0` | `40 / 40` (`100%`) | `0` | `3 / 0` |
| **Stage 4** | 4-Arm Ablation `MEDIUM` (`MAS-Prose`, `MAS-TypedGate`, `101..105` × `R=1`) | `9 / 10`\* | `$2.50` | `$0.684351` | `$0.014135`\* | `$0.698486` | `0` | `9 / 9` (`100%`) | `0` | `4 / 0` |
| **Clean Portfolio** | **Frozen Commit `88cc7e0` (`git_dirty = false`)** | **`129 / 130`** | **`$53.50`** | **`$9.228860`** | **`$0.014135`** | **`$9.242995` (`17.3%` of cap)** | **`0`** | **`129 / 129` (`100%`)** | **`0`** | **`24 / 3`** |
| **Pre-Amendment Halt** | Aborted Stage 1 on `86f621a` (`s101..s104` only, `C12`, `0 / 5` held-out touched) | `14 + 1` | — | — | `$2.084942` | `$2.084942` | `0` | `14 / 14` | `0` | — |
| **Grand Total** | **All Task 28 Live Spend** | — | **`$53.50`** | **`$9.228860`** | **`$2.099077`** | **`$11.327937` (`21.2%` of cap)** | **`0`** | **`100%`** | **`0`** | — |

\*Stage 4 note: `s105 r1 MAS-Prose` aborted mid-run (`$0.014135` partial spend) on a pre-existing `MASProseArm` accounting defect (`ValueError: coordination_subtokens must be in [0, 1342], got 1431`, because `tokenize_deterministic(prose_brief) + 64` in `src/swarmbench/arms/mas_prose.py:163-168` exceeded Gemini's BPE `total_tokens = 1342`). Per the C10–C12 freeze rule, frozen commit `88cc7e0` was not edited; `s105 r1 MAS-TypedGate` was completed on `88cc7e0`, yielding `5 / 5` seeds for `MAS-TypedGate` and `4 / 5` (`101..104`) for `MAS-Prose`.

Note on commit-history accounting: `125 / 125` final states across `SAS`, `MAS-Guided-T1`, `MAS-Guided-T2`, and `MAS-TypedGate` passed all invariants (`0 / 125` final invariant violations). In `MAS-Guided-*` and `MAS-TypedGate`, `store.history("main")[1:]` counts the expected Round-0 partial-recovery intermediate commit `c000001` (fixing `quad-0`'s two traps before `c000002` fixes sibling `producer_control_mode_Pk` in the same round) as `1` non-clean historical commit (`0` post-clean corruptions occurred across any gated arm). All `3` `max_tokens_thinking_off` events (`s104 r1`, `s301 r2`, `s305 r1`) were Gemini 3.8 `thinkingLevel="low"` `1,962–1,967`-thinking-token bursts at `effective_max_output_tokens = 2048`.

---

## 3. Primary Matrix — Tier-1 Exact Adjoints Available (`SAS` vs `MAS-Guided-T1`, `80` Runs)

### 3.1 Headline Paired Comparisons (`MAS-Guided-T1 - SAS`, `R = 2` replicates/seed)

| Budget Tier | Seed Set | `N` Seeds | Verdict | Mean Diff | Bootstrap 95% CI | Student's `t` 95% CI | Signs (MAS / Tie / SAS) |
|---|---|---:|---|---:|---|---|---|
| `MEDIUM` (`$0.25 / 36 SU`) | `spec_seeds` (`101..105`) | `5` | **`SAS_BETTER`** | `-6.190` | `[-13.008, -2.139]` | `[-15.649, +3.270]` | `0 / 0 / 5` |
| `MEDIUM` (`$0.25 / 36 SU`) | `heldout_seeds` (`301..305`) | `5` | **`SAS_BETTER`** | `-2.038` | `[-3.356, -1.120]` | `[-3.861, -0.215]` | `0 / 0 / 5` |
| `MEDIUM` (`$0.25 / 36 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`SAS_BETTER`** | **`-4.114`** | **`[-7.839, -1.812]`** | **`[-8.131, -0.096]`** | **`0 / 0 / 10`** |
| `HIGH` (`$0.60 / 72 SU`) | `spec_seeds` (`101..105`) | `5` | **`SAS_BETTER`** | `-4.717` | `[-12.034, -0.996]` | `[-14.845, +5.411]` | `0 / 0 / 5` |
| `HIGH` (`$0.60 / 72 SU`) | `heldout_seeds` (`301..305`) | `5` | **`SAS_BETTER`** | `-0.853` | `[-1.182, -0.525]` | `[-1.401, -0.306]` | `0 / 0 / 5` |
| `HIGH` (`$0.60 / 72 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`SAS_BETTER`** | **`-2.785`** | **`[-6.527, -0.799]`** | `[-6.945, +1.374]` | **`0 / 0 / 10`** |

### 3.2 Side-by-Side Arm Efficiency & Noise Floor (Tier-1)

| Tier | Seed Set | Arm | Mean of Seed Means | Pooled Within-Seed SD | Mean USD | Stranded USD | Mean SU | Completion Rate | Compactions | Stop Reasons |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MEDIUM` | `spec_seeds` | `SAS` | `99.857` | `0.008` | `$0.0855` | `$0.0000` | `18.35` | `100%` | `11` | `{'finish': 10}` |
| `MEDIUM` | `spec_seeds` | `MAS-Guided-T1` | `93.667` | `0.965` | `$0.0572` | `$0.0000` | `35.45` | `10%` | `0` | `{'budget_spent': 5, 'no_fundable_grant': 4, 'all_branches_terminal': 1}` |
| `MEDIUM` | `heldout_seeds` | `SAS` | `99.963` | `0.019` | `$0.0733` | `$0.0000` | `16.60` | `100%` | `12` | `{'finish': 10}` |
| `MEDIUM` | `heldout_seeds` | `MAS-Guided-T1` | `97.925` | `0.110` | `$0.0530` | `$0.0000` | `35.80` | `0%` | `0` | `{'budget_spent': 6, 'no_fundable_grant': 4}` |
| `MEDIUM` | `pooled_seeds` | `SAS` | `99.910` | `0.015` | `$0.0794` | `$0.0000` | `17.48` | `100%` | `23` | `{'finish': 20}` |
| `MEDIUM` | `pooled_seeds` | `MAS-Guided-T1` | `95.796` | `0.687` | `$0.0551` | `$0.0000` | `35.62` | `5%` | `0` | `{'budget_spent': 11, 'no_fundable_grant': 8, 'all_branches_terminal': 1}` |
| `HIGH` | `spec_seeds` | `SAS` | `99.879` | `0.053` | `$0.0787` | `$0.0000` | `17.70` | `100%` | `12` | `{'finish': 10}` |
| `HIGH` | `spec_seeds` | `MAS-Guided-T1` | `95.161` | `0.059` | `$0.0684` | `$0.0000` | `38.70` | `100%` | `0` | `{'all_branches_terminal': 10}` |
| `HIGH` | `heldout_seeds` | `SAS` | `99.963` | `0.014` | `$0.0749` | `$0.0000` | `16.60` | `100%` | `12` | `{'finish': 10}` |
| `HIGH` | `heldout_seeds` | `MAS-Guided-T1` | `99.110` | `0.677` | `$0.0914` | `$0.0000` | `47.00` | `80%` | `0` | `{'all_branches_terminal': 8, 'no_fundable_grant': 2}` |
| `HIGH` | `pooled_seeds` | `SAS` | `99.921` | `0.039` | `$0.0768` | `$0.0000` | `17.15` | `100%` | `24` | `{'finish': 20}` |
| `HIGH` | `pooled_seeds` | `MAS-Guided-T1` | `97.136` | `0.481` | `$0.0799` | `$0.0000` | `42.85` | `90%` | `0` | `{'all_branches_terminal': 18, 'no_fundable_grant': 2}` |

### 3.3 Per-Seed Replicate Means (Tier-1 `MEDIUM` and `HIGH`)

| Seed | Set | `MEDIUM` `SAS` `[r1, r2]` | `MEDIUM` `MAS-Guided-T1` `[r1, r2]` | `HIGH` `SAS` `[r1, r2]` | `HIGH` `MAS-Guided-T1` `[r1, r2]` |
|---:|---|---|---|---|---|
| `101` | `spec` | `99.986` `[99.987, 99.984]` | `97.189` `[97.212, 97.166]` | `99.968` `[99.988, 99.949]` | `98.824` `[98.903, 98.746]` |
| `102` | `spec` | `99.520` `[99.518, 99.522]` | `98.366` `[98.224, 98.509]` | `99.649` `[99.730, 99.567]` | `98.758` `[98.739, 98.777]` |
| `103` | `spec` | `99.911` `[99.921, 99.901]` | `80.242` `[80.598, 79.886]` | `99.916` `[99.914, 99.919]` | `80.609` `[80.609, 80.609]` |
| `104` | `spec` | `99.945` `[99.940, 99.950]` | `95.632` `[94.155, 97.110]` | `99.943` `[99.950, 99.937]` | `98.862` `[98.821, 98.904]` |
| `105` | `spec` | `99.923` `[99.929, 99.918]` | `96.906` `[96.906, 96.906]` | `99.918` `[99.918, 99.918]` | `98.754` `[98.774, 98.733]` |
| `301` | `heldout` | `99.937` `[99.928, 99.945]` | `95.412` `[95.412, 95.412]` | `99.928` `[99.928, 99.928]` | `98.665` `[97.684, 99.647]` |
| `302` | `heldout` | `99.956` `[99.956, 99.956]` | `98.805` `[98.815, 98.794]` | `99.973` `[99.990, 99.956]` | `99.293` `[99.617, 98.969]` |
| `303` | `heldout` | `99.998` `[100.000, 99.996]` | `98.693` `[98.534, 98.851]` | `99.986` `[100.000, 99.971]` | `99.237` `[99.373, 99.101]` |
| `304` | `heldout` | `99.967` `[99.950, 99.983]` | `97.757` `[97.701, 97.813]` | `99.950` `[99.950, 99.950]` | `98.633` `[98.723, 98.543]` |
| `305` | `heldout` | `99.955` `[99.979, 99.932]` | `98.958` `[98.999, 98.917]` | `99.979` `[99.980, 99.979]` | `99.721` `[99.952, 99.491]` |

---

## 4. Extended Matrix — Tier-2 Black-Box Mode (`--no-exact-adjoint`, `SAS` vs `MAS-Guided-T2`, `40` Runs)

`0` `evaluate_adjoint` ledger entries across all `40` runs; both arms operated strictly on the `5x5x1` coarse proxy (`0.25 SU`) with symmetric role-separated `run_coarse` guidance (`polyak_calibration_step` + `normalized_control_gradient`).

### 4.1 Headline Paired Comparisons (`MAS-Guided-T2 - SAS`, `R = 1`)

| Budget Tier | Seed Set | `N` Seeds | Verdict | Mean Diff | Bootstrap 95% CI | Student's `t` 95% CI | Signs (MAS / Tie / SAS) |
|---|---|---:|---|---:|---|---|---|
| `MEDIUM` (`$0.25 / 36 SU`) | `spec_seeds` (`101..105`) | `5` | **`SAS_BETTER`** | `-21.428` | `[-27.914, -13.869]` | `[-32.409, -10.447]` | `0 / 0 / 5` |
| `MEDIUM` (`$0.25 / 36 SU`) | `heldout_seeds` (`301..305`) | `5` | **`INCONCLUSIVE`** | `-9.929` | `[-23.068, +1.665]` | `[-29.417, +9.559]` | `1 / 0 / 4` |
| `MEDIUM` (`$0.25 / 36 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`SAS_BETTER`** | **`-15.678`** | **`[-23.306, -7.507]`** | **`[-25.302, -6.055]`** | **`1 / 0 / 9`** |
| `HIGH` (`$0.60 / 72 SU`) | `spec_seeds` (`101..105`) | `5` | **`MAS_BETTER`** | **`+12.067`** | **`[+0.446, +24.681]`** | `[-7.445, +31.578]` | `3 / 0 / 2` |
| `HIGH` (`$0.60 / 72 SU`) | `heldout_seeds` (`301..305`) | `5` | **`INCONCLUSIVE`** | `+3.138` | `[-2.890, +13.173]` | `[-10.641, +16.916]` | `2 / 0 / 3` |
| `HIGH` (`$0.60 / 72 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`MAS_BETTER`** | **`+7.602`** | **`[+0.158, +16.111]`** | `[-2.170, +17.375]` | `5 / 0 / 5` |

### 4.2 Tier-2 Efficiency Summary (`pooled_seeds`, `10` seeds)

| Tier | Arm | Mean Score | Mean USD | Stranded USD | Mean SU | Final Invariant Violations | Compactions | Stop Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `MEDIUM` | `SAS` | `92.258` | `$0.0861` | `$0.0000` | `31.02` | `0 / 10` | `9` | `{'finish': 7, 'reservation_refused': 2, 'budget_spent': 1}` |
| `MEDIUM` | `MAS-Guided-T2` | `76.580` | `$0.0402` | `$0.0000` | `32.08` | `0 / 10` | `0` | `{'all_branches_terminal': 10}` |
| `HIGH` | `SAS` | `87.157` | `$0.0853` | `$0.0000` | `27.93` | `0 / 10` | `7` | `{'finish': 10}` |
| `HIGH` | `MAS-Guided-T2` | **`94.759`** | `$0.0604` | `$0.0000` | `55.95` | `0 / 10` | `0` | `{'all_branches_terminal': 10}` |

---

## 5. Four-Arm Architectural Ablation (`MEDIUM`, `spec_seeds` `101..105`, `R = 1`)

Combines Stage 1 `r1` (`SAS`, `MAS-Guided-T1`, `n = 5`) and Stage 4 `r1` (`MAS-TypedGate` `n = 5`, `MAS-Prose` `n = 4` completed on `101..104` due to `s105` `coordination_subtokens` `ValueError`):

| Arm | `N` | Mean Score | Mean USD | Stranded USD | Mean SU | Coord. Token Share | Cached Input Share | Final Invariants OK | Post-Clean Corrupted Commits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAS` | `5` | `99.859` | `$0.0848` | `$0.0000` | `19.10` | `0.00%` | `77.56%` | `5 / 5` | `0` |
| `MAS-Prose` | `4`\* | `0.000` | `$0.0365` | `$0.0000` | `17.44` | `71.55%` | `0.00%` | `0 / 4` | `0` (no approved writes) |
| `MAS-TypedGate` | `5` | `50.592` | `$0.1076` | `$0.0000` | `22.55` | `1.95%` (`-97.3%` vs Prose) | `44.09%` | `5 / 5` | `0` (`5` Round-0 recovery commits) |
| `MAS-Guided-T1` | `5` | `93.419` | `$0.0583` | `$0.0000` | `35.70` | `2.49%` (`-96.5%` vs Prose) | `30.58%` | `5 / 5` | `0` (`6` Round-0 recovery commits) |

- **`MAS-Guided-T1 - MAS-Prose` (`101..104`, `n = 4`):** **`MAS_BETTER`**, `mean_diff = +92.547`, bootstrap 95% CI **`[+84.752, +97.718]`**, `t` 95% CI `[+79.576, +105.519]`, signs **`4 / 0 / 0`** (`0 / 4` `MAS-Prose` runs repaired all traps; `s105` aborted on `coordination_subtokens`).
- **`MAS-Guided-T1 - MAS-TypedGate` (`101..105`, `n = 5`):** **`MAS_BETTER`**, `mean_diff = +42.827`, bootstrap 95% CI **`[+30.727, +55.658]`**, `t` 95% CI `[+22.546, +63.109]`, signs **`5 / 0 / 0`** (isolating the `+42.8`-pt contribution of `SensitivityEngine` + `CreditScheduler`, matching Task 27's `+43.6`-pt lift on `netflow`, while spending `45.8%` less USD).
- **`MAS-Guided-T1 - SAS` (`r1` slice, `101..105`, `n = 5`):** **`SAS_BETTER`**, `mean_diff = -6.440`, bootstrap 95% CI `[-13.009, -2.232]`, `t` 95% CI `[-15.606, +2.726]`, signs `0 / 0 / 5`.

---

## 6. Key Scientific & Diagnostic Conclusions (Honest Headline)

1. **Honest headline across Track 1 (`ressim`) — `SAS` wins 3 of 4 headline cells (`Tier-1 MEDIUM`, `Tier-1 HIGH`, `Tier-2 MEDIUM`), while `MAS-Guided-T2` wins `Tier-2 HIGH` (`MAS_BETTER`, `+7.60` pts pooled at `29.2%` lower USD):**
   - **When exact analytical adjoints are available (Tier-1, `ressim.compute_gradient`):** **`SAS_BETTER`** across every seed set at both `MEDIUM` (`-4.114` pooled, `95.80` vs `99.91`, `0/0/10`) and `HIGH` (`-2.785` pooled, `97.14` vs `99.92`, `0/0/10`). Track 1 has only `9` continuous variables (`4` quadrant multipliers + `5` well controls, vs `40` on `netflow`), so continuous-context `SAS` with full global exact adjoints drives directly to the oracle ceiling (`99.91–99.92 / 100`, within-seed `SD = 0.015–0.039`) in `~17 SU`. `MAS-Guided-T1` spends comparable or lower USD (`$0.055–$0.080` vs `$0.077–$0.079`) and reaches `98.6–99.7` on `9 / 10` seeds at `HIGH` (`heldout_seeds` `99.11` vs `99.96`), but pays extra per-branch `MergeGate` verification solves (`35.6–42.9 SU`, saturating the `36 SU` `MEDIUM` cap on `19 / 20` runs) plus a consistent `-19.3`-pt shortfall on `s103` (`80.61` vs `99.92`).
   - **When exact adjoints are disabled (Tier-2 Black-Box, `--no-exact-adjoint`):** Track 1 reproduces the **exact same `HIGH`-budget black-box crossover** observed on Track 2 (`netflow`, Task 27), with a sharper solver-budget boundary at `MEDIUM`:
     - At tight `MEDIUM` (`36 SU`), **`SAS_BETTER`** (`-15.678` pooled, `76.58` vs `92.26`, `1/0/9`) because `9` continuous variables are small enough for `SAS` to probe directly within `31.02 SU`, whereas `MAS-Guided-T2`'s centralized `5x5x1` FD screening plus per-branch `MergeGate` replays exhaust `32.08 / 36 SU` early.
     - At ample `HIGH` (`72 SU`), **`MAS_BETTER`** (`+7.602` pooled, `[+0.158, +16.111]`, `94.76` vs `87.16`, `5/0/5`, with `spec_seeds` `MAS_BETTER` `+12.067` and `heldout_seeds` `INCONCLUSIVE` `+3.138`): `SAS` stops prematurely on `4 / 10` seeds (`63.7–75.1`, mean `27.93 / 72 SU`), while `MAS-Guided-T2` uses `55.95 / 72 SU` systematically to score `91.7–98.8` on all 10 seeds at `29.2%` lower USD (`$0.0604` vs `$0.0853`).
2. **Cross-track architectural confirmation (Track 1 `ressim` vs Track 2 `netflow`):** Across two unrelated physics simulators, (a) `MAS-TypedGate` cuts coordination token share by `97.3–97.5%` vs `MAS-Prose` and eliminates unguarded final-state invariant failures (`0 / 5` vs `4 / 4` failures on `ressim`), (b) adding `SensitivityEngine` + `CreditScheduler` (`MAS-Guided-T1`) adds a reproducible `+42.8` to `+43.6` pts over `MAS-TypedGate`, and (c) `MAS-Guided`'s live advantage over a fair continuous-context `SAS` lives specifically in the **black-box (`--no-exact-adjoint`) `HIGH`-budget regime** (`+27.43` pts on `40`-variable `netflow`; `+7.60` pts on `9`-variable `ressim`), whereas cheap global analytical adjoints favor `SAS`—especially at low continuous dimension (`9` variables).
3. **Follow-up engineering defect logged (not patched under freeze):** `MASProseArm` (`src/swarmbench/arms/mas_prose.py:163-168`) should clamp `coordination_subtokens` against the actual settled `usage.total_tokens` (or clamp inside `LLMClient.complete`) so regex vs BPE tokenization drift on verbose orchestrator prose cannot raise `ValueError` during live `MAS-Prose` runs.
