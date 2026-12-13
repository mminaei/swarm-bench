# Task 27 — Pre-Registered Variance-Matched Live Rematch Report (`gemini-3.8-flash`)

- **Execution Mode:** `LIVE_LLM_MEASURED`
- **Model ID:** `gemini-3.8-flash` (`temperature = 0.0`)
- **Track:** `netflow` (20-node, 32-edge, 4-subnetwork nonlinear coupled hydraulic-thermal network)
- **Frozen Pre-Launch Git Commit:** `2f1e78121cfca6deff2cededb3f583a3f9a3a176` (`task-27`, zero code/prompt/constant changes across all 130 runs per `docs/DEVIATIONS.md` C10–C11)
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Brief:** `docs/briefs/task-27.md`

---

## 1. Pre-Registered Decision Rule & Variance-Matched Design

- **Unit of analysis:** `paired_seed_level_replicate_means` (within-seed replicates are averaged per `(arm, seed)` first to prevent pseudo-replication; ANOVA pooled within-seed SD is reported separately as the stochastic LLM noise floor).
- **Difference definition:** `candidate_arm_seed_mean - baseline_arm_seed_mean`.
- **Significance level:** `alpha = 0.05` (`10,000` paired bootstrap resamples + paired Student's `t` 95% CI with `df = n_seeds - 1`).
- **Allowed headline verdicts (`classify_paired_verdict`):**
  - `MAS_BETTER` iff `n_seeds >= 2`, `mean_diff > 0`, and 95% paired bootstrap `ci_low > 0`.
  - `SAS_BETTER` iff `n_seeds >= 2`, `mean_diff < 0`, and 95% paired bootstrap `ci_high < 0`.
  - `INCONCLUSIVE` otherwise (whenever the 95% paired bootstrap CI crosses `0.0`).
- **Partitioned reporting:** Every 10-seed stage reports `spec_seeds` (`101..105`), untouched `heldout_seeds` (`301..305`), and `pooled_seeds` (`10` seeds) separately.

---

## 2. Integrity, Cost & `MAX_TOKENS` Audit Summary (`130 / 130` Runs)

| Stage | Matrix | Runs | Worst-Case Cap | Settled Ledger USD | Total Real API Spend (incl. orphaned retry) | Overdrafts | `$0` Replay Parity | Backstop Stops | `MAX_TOKENS` (on / off) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1** | Tier-1 `MEDIUM` (`SAS`, `MAS-Guided-T1`, `10` seeds × `R=2`) | `40 / 40` | `$10.00` | `$3.185824` | `$3.185824` | `0` | `40 / 40` (`100%`) | `0` | `19 / 4` |
| **Stage 2** | Tier-1 `HIGH` (`SAS`, `MAS-Guided-T1`, `10` seeds × `R=2`) | `40 / 40` | `$24.00` | `$4.636685` | `$4.686021` (`+$0.049336` 1 HTTP timeout retry on `s301 r2`) | `0` | `40 / 40` (`100%`) | `0` | `18 / 6` |
| **Stage 3a** | Tier-2 Black-Box `MEDIUM` + `HIGH` (`--no-exact-adjoint`, `SAS`, `MAS-Guided-T2`, `10` seeds × `R=1`) | `40 / 40` | `$17.00` | `$3.284567` | `$3.284567` (`0` adjoint calls across all 40 runs) | `0` | `40 / 40` (`100%`) | `0` | `27 / 2` |
| **Stage 3b** | 4-Arm Ablation `MEDIUM` (`MAS-Prose`, `MAS-TypedGate`, `101..105` × `R=1`) | `10 / 10` | `$2.50` | `$1.541298` | `$1.541298` | `0` | `10 / 10` (`100%`) | `0` | `0 / 0` |
| **Total** | **All 4 Stages** | **`130 / 130`** | **`$53.50`** | **`$12.648374`** | **`$12.697710` (`23.7%` of cap)** | **`0`** | **`130 / 130` (`100%`)** | **`0`** | **`64 / 12`** |

---

## 3. Primary Matrix — Tier-1 Exact Adjoints Available (`SAS` vs `MAS-Guided-T1`, `80` Runs)

### 3.1 Headline Paired Comparisons (`MAS-Guided-T1 - SAS`, `R = 2` replicates/seed)

| Budget Tier | Seed Set | `N` Seeds | Verdict | Mean Diff | Bootstrap 95% CI | Student's `t` 95% CI | Signs (MAS / Tie / SAS) |
|---|---|---:|---|---:|---|---|---|
| `MEDIUM` (`$0.25 / 60 SU`) | `spec_seeds` (`101..105`) | `5` | **`INCONCLUSIVE`** | `+0.812` | `[-0.889, +3.420]` | `[-2.699, +4.324]` | `2 / 0 / 3` |
| `MEDIUM` (`$0.25 / 60 SU`) | `heldout_seeds` (`301..305`) | `5` | **`SAS_BETTER`** | `-12.190` | `[-31.052, -0.278]` | `[-37.683, +13.303]` | `1 / 0 / 4` |
| `MEDIUM` (`$0.25 / 60 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`INCONCLUSIVE`** | `-5.689` | `[-15.987, +0.718]` | `[-16.722, +5.344]` | `3 / 0 / 7` |
| `HIGH` (`$0.60 / 120 SU`) | `spec_seeds` (`101..105`) | `5` | **`INCONCLUSIVE`** | `+2.828` | `[-1.067, +6.831]` | `[-3.675, +9.332]` | `4 / 0 / 1` |
| `HIGH` (`$0.60 / 120 SU`) | `heldout_seeds` (`301..305`) | `5` | **`INCONCLUSIVE`** | `-8.554` | `[-28.647, +3.044]` | `[-36.164, +19.056]` | `2 / 0 / 3` |
| `HIGH` (`$0.60 / 120 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`INCONCLUSIVE`** | `-2.863` | `[-13.856, +4.011]` | `[-14.572, +8.847]` | `6 / 0 / 4` |

### 3.2 Side-by-Side Arm Efficiency & Noise Floor (Tier-1)

| Tier | Seed Set | Arm | Mean of Seed Means | Pooled Within-Seed SD | Mean USD | Stranded USD | Mean SU | Completion Rate | Compactions | Stop Reasons |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MEDIUM` | `spec_seeds` | `SAS` | `89.353` | `6.011` | `$0.0723` | `$0.0000` | `9.00` | `100%` | `19` | `{'finish': 10}` |
| `MEDIUM` | `spec_seeds` | `MAS-Guided-T1` | `90.165` | `1.966` | `$0.0780` | `$0.0000` | `34.00` | `100%` | `0` | `{'all_branches_terminal': 10}` |
| `MEDIUM` | `heldout_seeds` | `SAS` | `93.462` | `2.754` | `$0.0666` | `$0.0000` | `8.50` | `100%` | `16` | `{'finish': 10}` |
| `MEDIUM` | `heldout_seeds` | `MAS-Guided-T1` | `81.272` | `28.081` | `$0.1017` | `$0.0294` | `35.05` | `70%` | `2` | `{'all_branches_terminal': 7, 'reservation_refused': 3}` |
| `MEDIUM` | `pooled_seeds` | `SAS` | `91.407` | `4.675` | `$0.0694` | `$0.0000` | `8.75` | `100%` | `35` | `{'finish': 20}` |
| `MEDIUM` | `pooled_seeds` | `MAS-Guided-T1` | `85.718` | `19.905` | `$0.0899` | `$0.0147` | `34.52` | `85%` | `2` | `{'all_branches_terminal': 17, 'reservation_refused': 3}` |
| `HIGH` | `spec_seeds` | `SAS` | `89.593` | `3.935` | `$0.0633` | `$0.0000` | `7.75` | `100%` | `15` | `{'finish': 10}` |
| `HIGH` | `spec_seeds` | `MAS-Guided-T1` | `92.421` | `1.845` | `$0.1585` | `$0.0000` | `45.70` | `100%` | `15` | `{'all_branches_terminal': 10}` |
| `HIGH` | `heldout_seeds` | `SAS` | `93.598` | `2.892` | `$0.0694` | `$0.0000` | `8.45` | `100%` | `18` | `{'finish': 10}` |
| `HIGH` | `heldout_seeds` | `MAS-Guided-T1` | `85.044` | `28.879` | `$0.1726` | `$0.0000` | `49.10` | `100%` | `14` | `{'all_branches_terminal': 9, 'no_progress': 1}` |
| `HIGH` | `pooled_seeds` | `SAS` | `91.595` | `3.453` | `$0.0663` | `$0.0000` | `8.10` | `100%` | `33` | `{'finish': 20}` |
| `HIGH` | `pooled_seeds` | `MAS-Guided-T1` | `88.733` | `20.462` | `$0.1655` | `$0.0000` | `47.40` | `100%` | `29` | `{'all_branches_terminal': 19, 'no_progress': 1}` |

### 3.3 Per-Seed Replicate Means (Tier-1 `MEDIUM` and `HIGH`)

| Seed | Set | `MEDIUM` `SAS` `[r1, r2]` | `MEDIUM` `MAS-Guided-T1` `[r1, r2]` | `HIGH` `SAS` `[r1, r2]` | `HIGH` `MAS-Guided-T1` `[r1, r2]` |
|---:|---|---|---|---|---|
| `101` | `spec` | `86.429` `[80.236, 92.622]` | `92.112` `[92.110, 92.115]` | `86.764` `[81.150, 92.378]` | `95.419` `[95.171, 95.667]` |
| `102` | `spec` | `92.888` `[92.876, 92.900]` | `91.664` `[91.529, 91.798]` | `92.871` `[92.842, 92.900]` | `88.787` `[87.226, 90.348]` |
| `103` | `spec` | `92.208` `[91.701, 92.715]` | `91.761` `[91.708, 91.814]` | `91.938` `[90.374, 93.501]` | `93.321` `[93.280, 93.363]` |
| `104` | `spec` | `88.040` `[80.871, 95.210]` | `88.866` `[88.550, 89.183]` | `91.458` `[91.296, 91.620]` | `92.183` `[91.694, 92.673]` |
| `105` | `spec` | `87.198` `[86.629, 87.768]` | `86.423` `[83.334, 89.512]` | `84.933` `[82.760, 87.105]` | `92.395` `[89.994, 94.797]` |
| `301` | `heldout` | `95.847` `[95.478, 96.215]` | `91.100` `[90.746, 91.454]` | `94.195` `[92.963, 95.426]` | `94.060` `[94.021, 94.099]` |
| `302` | `heldout` | `96.266` `[94.894, 97.637]` | `90.692` `[90.684, 90.700]` | `93.722` `[90.214, 97.230]` | `96.886` `[96.881, 96.890]` |
| `303` | `heldout` | `91.000` `[89.314, 92.685]` | `94.243` `[93.935, 94.552]` | `90.906` `[89.112, 92.701]` | `95.420` `[93.760, 97.079]` |
| `304` | `heldout` | `91.691` `[89.820, 93.562]` | `86.131` `[81.856, 90.407]` | `95.498` `[95.198, 95.797]` | `93.229` `[92.565, 93.893]` |
| `305` | `heldout` | `92.504` `[89.248, 95.759]` | `44.191` `[0.000, 88.383]` | `93.669` `[91.725, 95.612]` | `45.626` `[0.000, 91.252]` |

---

## 4. Extended Matrix — Tier-2 Black-Box Mode (`--no-exact-adjoint`, `SAS` vs `MAS-Guided-T2`, `40` Runs)

`0` `evaluate_adjoint` calls across all `40` runs; both arms had symmetric discrete prompt references and un-truncated role-separated `run_coarse` (`polyak_calibration_step` + `normalized_control_gradient`).

### 4.1 Headline Paired Comparisons (`MAS-Guided-T2 - SAS`, `R = 1`)

| Budget Tier | Seed Set | `N` Seeds | Verdict | Mean Diff | Bootstrap 95% CI | Student's `t` 95% CI | Signs (MAS / Tie / SAS) |
|---|---|---:|---|---:|---|---|---|
| `MEDIUM` (`$0.25 / 60 SU`) | `spec_seeds` (`101..105`) | `5` | **`INCONCLUSIVE`** | `+0.590` | `[-23.111, +15.970]` | `[-31.652, +32.833]` | `4 / 0 / 1` |
| `MEDIUM` (`$0.25 / 60 SU`) | `heldout_seeds` (`301..305`) | `5` | **`INCONCLUSIVE`** | `+5.216` | `[-5.429, +15.098]` | `[-11.134, +21.566]` | `4 / 0 / 1` |
| `MEDIUM` (`$0.25 / 60 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`INCONCLUSIVE`** | `+2.903` | `[-9.643, +12.772]` | `[-11.091, +16.897]` | `8 / 0 / 2` |
| `HIGH` (`$0.60 / 120 SU`) | `spec_seeds` (`101..105`) | `5` | **`MAS_BETTER`** | **`+38.562`** | **`[+24.687, +51.682]`** | **`[+17.385, +59.738]`** | **`5 / 0 / 0`** |
| `HIGH` (`$0.60 / 120 SU`) | `heldout_seeds` (`301..305`) | `5` | **`MAS_BETTER`** | **`+16.291`** | **`[+4.868, +27.713]`** | `[-1.691, +34.272]` | **`5 / 0 / 0`** |
| `HIGH` (`$0.60 / 120 SU`) | `pooled_seeds` (`10` seeds) | `10` | **`MAS_BETTER`** | **`+27.426`** | **`[+16.591, +38.684]`** | **`[+13.848, +41.004]`** | **`10 / 0 / 0`** |

### 4.2 Tier-2 Efficiency Summary (`pooled_seeds`, `10` seeds)

| Tier | Arm | Mean Score | Mean USD | Stranded USD | Mean SU | Invariant Violations | Compactions | Stop Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `MEDIUM` | `SAS` | `59.562` | `$0.0678` | `$0.0000` | `21.98` | `0 / 10` | `13` | `{'finish': 10}` |
| `MEDIUM` | `MAS-Guided-T2` | `62.465` | `$0.0783` | `$0.0000` | `43.77` | `0 / 10` | `0` | `{'all_branches_terminal': 9, 'no_progress': 1}` |
| `HIGH` | `SAS` | `48.129` | `$0.0512` | `$0.0000` | `18.35` | `0 / 10` | `9` | `{'finish': 10}` |
| `HIGH` | `MAS-Guided-T2` | **`75.555`** | `$0.1312` | `$0.0000` | `63.60` | `0 / 10` | `0` | `{'all_branches_terminal': 10}` |

---

## 5. Four-Arm Architectural Ablation (`MEDIUM`, `spec_seeds` `101..105`, `R = 1`)

Combines Stage 1 `r1` (`SAS`, `MAS-Guided-T1`) and Stage 3b `r1` (`MAS-Prose`, `MAS-TypedGate`) across seeds `101..105`:

| Arm | Mean Score | Mean USD | Stranded USD | Mean SU | Coord. Token Share | Cached Input Share | Final Invariants OK | Corrupted Commits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAS` | `91.808` | `$0.0858` | `$0.0000` | `10.70` | `0.00%` | `67.86%` | `5 / 5` | `0` |
| `MAS-Prose` | `67.255` | `$0.2004` | `$0.0000` | `57.60` | `47.18%` | `1.36%` | `5 / 5` | `8` |
| `MAS-TypedGate` | `47.257` | `$0.1078` | `$0.0000` | `30.20` | `1.16%` (`-97.5%` vs Prose) | `64.16%` | `5 / 5` | `0` |
| `MAS-Guided-T1` | `90.862` | `$0.0797` | `$0.0000` | `33.80` | `1.40%` (`-97.0%` vs Prose) | `50.98%` | `5 / 5` | `0` |

- **`MAS-Guided-T1 - MAS-Prose`:** **`MAS_BETTER`**, `mean_diff = +23.607`, bootstrap 95% CI **`[+21.031, +26.025]`**, `t` 95% CI `[+19.529, +27.686]`, signs **`5 / 0 / 0`** (`60.2%` lower USD spend, `0` vs `8` corrupted commits).
- **`MAS-Guided-T1 - MAS-TypedGate`:** **`MAS_BETTER`**, `mean_diff = +43.605`, bootstrap 95% CI **`[+32.277, +54.933]`**, `t` 95% CI `[+25.350, +61.859]`, signs **`5 / 0 / 0`** (isolating the `+43.6`-pt contribution of `SensitivityEngine` + `CreditScheduler` over flat equal-budget MVCC workers).
- **`MAS-Guided-T1 - SAS` (`r1` slice):** **`INCONCLUSIVE`**, `mean_diff = -0.945`, bootstrap 95% CI `[-3.821, +1.516]`, signs `2 / 0 / 3`.

---

## 6. Key Scientific & Diagnostic Conclusions

1. **Regime boundary between Single-Agent (`SAS`) and Sensitivity-Guided Swarm (`MAS-Guided`):**
   - **When cheap 1-call analytical adjoints exist (Tier-1):** `SAS` and `MAS-Guided-T1` are **statistically tied (`INCONCLUSIVE`)** across pooled 10-seed `MEDIUM` (`91.41` vs `85.72`) and `HIGH` (`91.60` vs `88.73`), with `MAS-Guided-T1` winning `4/5` `spec_seeds` (`92.42` vs `89.59`) and `6/10` `pooled_seeds` at `HIGH` with ~50% lower within-seed replicate variance on clean seeds (`SD = 1.85` vs `3.94`), while `SAS` spends ~2.5x less USD (`$0.066` vs `$0.166`) and ~5.8x fewer solver units (`8.10` vs `47.40 SU`) via single-thread KV-cache efficiency and global visibility.
   - **When analytical adjoints are unavailable (Tier-2 Black-Box, `--no-exact-adjoint`):** `MAS-Guided-T2` **decisively outperforms `SAS` at `HIGH` (`MAS_BETTER`, `+27.43` pts pooled, `[+16.59, +38.68]`, `10/10` wins across both tuning and untouched held-out seeds!)** and leads `8/10` seeds at `MEDIUM` (`+2.90` pts, `INCONCLUSIVE`). Without full-system adjoints across 40 continuous variables, `SAS` terminates prematurely after partial manual `run_coarse` probing (`18.35 / 120 SU`), whereas `MAS-Guided-T2`'s structured sensitivity screening + branch credit allocation utilizes the solver budget systematically (`63.60 / 120 SU`).
2. **Held-out seeds (`301..305`) exposed a genuine multi-agent coupled-repair failure mode invisible on `101..105`:**
   - On held-out seed `305` (`unit_scale_s0='0.1'`, `heater_polarity_s2=-1`, `check_valve_s3=-1`), repairing `unit_scale_s0='1.0'` *before* `subnet-3` repairs `check_valve_s3=1` causes cold backflow into node 13 (`T_13 = 208.2 K`, rejected by `MergeGate` under `INVARIANT_PHYSICAL_BOUNDS`). `SAS` repairs all 3 subnets atomically in a single `apply_edit` (`92.50` / `93.67`), whereas `MAS-Guided-T1` failed `1/2` replicates at `MEDIUM` and `1/2` at `HIGH` whenever `worker-subnet-3` hit `gemini-3.8-flash` dynamic-thinking `MAX_TOKENS` (`1,962–1,967` thinking tokens even under `thinkingLevel="low"` at `2048` output cap), delaying `c000001` (`check_valve_s3=1`).
3. **Fairness Programme validation:** Task 23's shared 32k-token compaction fired `90` times across live runs (`68` on `SAS` Tier-1, `22` on `SAS` Tier-2, plus `31` on `MAS-Guided-T1`), reducing `SAS` stranded USD from `~34.6%` (`$0.0865`) in Task 21 down to **`$0.0000` across `60 / 60` `SAS` runs** with `100%` `$0` trace-replay parity across all `130` runs.
