# Implementation Brief — Task 13: Gates S1–S5 Benchmark Runners & Paired Bootstrap CIs

- **Phase:** Phase 5 — Gates S1–S5 & Report Generation
- **Dependencies:** `Task 03`, `Task 09`, `Task 11`, `Task 12`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rules 1–4), §8 (Acceptance Gates S1–S5), §9 (Task 13)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C3, C5

---

## 1. Goal

Implement the five official benchmark acceptance gate runners (`benchmarks/gates/gate_s1.py` through `gate_s5.py`), the unified gate orchestrator (`benchmarks/gates/runner.py`), and wire the `swarmbench run` and `swarmbench gate` CLI commands. Every gate outputs parity-guaranteed JSON + Markdown (`benchmarks/reports/gate-sX.{json,md}`) stamped with `MOCK_MECHANICS` vs. `LIVE_LLM_MEASURED`, exact paired bootstrap 95% confidence intervals across matched seeds (`101..105`), strict seed isolation, and completely honest fail-closed verdicts (`FAIL (SAS_WINS)` whenever `SAS` matches or beats `MAS-Guided`).

---

## 2. Exact Files to Create or Modify

Create:
- `benchmarks/gates/gate_s1.py`
- `benchmarks/gates/gate_s2.py`
- `benchmarks/gates/gate_s3.py`
- `benchmarks/gates/gate_s4.py`
- `benchmarks/gates/gate_s5.py`
- `benchmarks/gates/runner.py`
- `tests/integration/test_gates_s1_s5.py`

Modify:
- `src/swarmbench/cli.py` (wire `swarmbench run` and `swarmbench gate` subcommands to actual implementations)

---

## 3. Concrete Python 3.12 Interfaces & Exact Gate Specifications

### 3.1 Common Gate Runner Signature
Each `benchmarks/gates/gate_sX.py` exposes:
```python
from __future__ import annotations

from pathlib import Path
from benchmarks.gates.harness.models import GateReport
from swarmbench.config import ExecutionMode


def run_gate_sX(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "both",          # Default "both" for S4/S5 ("netflow" for S1-S3) so Track 1 ressim status is always recorded
) -> GateReport: ...
```

### 3.2 Exact Gate Checks & Pass/Fail Rules

1. **Gate S1 — Budget & Replay Integrity (`gate_s1.py`):**
   - Executes all 4 arms (`SAS`, `MAS-Prose`, `MAS-TypedGate`, `MAS-Guided-T1`) across `LOW` and `MEDIUM` tiers on `netflow` seed `101`, runs a repeat pass for determinism, and runs `ReplayLLMClient` over captured traces.
   - Checks (ALL `FIXED`):
     - `zero_overdraft_usd`: `max(spent_usd / max_usd) <= 1.0` across 100% of runs.
     - `zero_overdraft_solver`: `max(spent_solver_units / max_solver_units) <= 1.0` across 100% of runs.
     - `exact_cached_pricing_arithmetic`: Asserts `SAS` exercised cached-token pricing (`sum(e.input_tokens_cached for e in sas_entries) > 0` — non-vacuous!) and independently recomputes every `ledger.jsonl` LLM entry from `pricing.toml` using `Decimal`, asserting `max_abs_err <= 1e-12`.
     - `bit_for_bit_reproducibility_and_replay`: Repeat run and trace replay produce identical `final_state_hash`, `oracle_score.composite_score`, and `spent_usd`.
     - `zero_unbilled_calls`: For every run, `llm_dispatch_count == total_llm_calls` AND `sum(env_call_counts.values()) == total_solver_calls`.

2. **Gate S2 — State Safety & Anti-Corruption (`gate_s2.py`):**
   - Runs `ChaosSuite(trials_per_scenario=5)` (20 deterministic trials across the 4 adversarial scenarios) on `netflow`.
   - Checks:
     - `typed_gate_zero_corruption` (`FIXED`): `MAS-TypedGate` corrupted commits `== 0 / 20` (`100%` rejection).
     - `guided_zero_corruption` (`FIXED`): `MAS-Guided` corrupted commits `== 0 / 20` (`100%` rejection).
     - `mas_prose_corruption_rate` (`REPORT`, `status=INFO`): verbatim measured `MAS-Prose` corruption/clobber count & rate (plus per-scenario breakdown in `report.metrics`).

3. **Gate S3 — Coordination Efficiency & Scheduler Targeting (`gate_s3.py`):**
   - Evaluates `MAS-Prose`, `MAS-TypedGate`, and `MAS-Guided-T1` across seeds `101..105` at `MEDIUM` tier on `netflow`.
   - Checks:
     - `coordination_token_reduction_pct` (`FIXED`): Fails closed if `mean_share_prose <= 0.0` or `mean_share_typed <= 0.0` (preventing zero-division or boolean-flag gaming); requires symmetric mean relative reduction `1 - (mean_share_typed / mean_share_prose) >= 0.60` (`>= 60%`).
     - `scheduler_top_half_solver_share` (`CALIBRATE`): Mean fraction of worker solver units allocated by `MAS-Guided-T1` to the top-sensitivity half of branches `>= 0.70` (`>= 70%`).

4. **Gate S4 — Matched-Budget Head-to-Head (`gate_s4.py`):**
   - Report `title` MUST explicitly prefix `[MOCK_MECHANICS]` vs `[LIVE_LLM_MEASURED]` (e.g. `"[MOCK_MECHANICS] Gate S4 — Matched-Budget Head-to-Head"`).
   - Evaluates all 4 arms (`SAS`, `MAS-Prose`, `MAS-TypedGate`, `MAS-Guided-T1`) across **5 seeds (`101..105`) × 3 budget tiers (`LOW`, `MEDIUM`, `HIGH`)** = 60 runs on Track 2 (`netflow`), using the exact same `model_id` and `temperature` across all arms.
   - When `track in {"ressim", "both"}` (the default): runs Track 1 (`ressim`, seeds `201..205`) with the same fail-closed `FIXED` overdraft/invariant checks and paired bootstrap CIs if `is_ressim_available()`, else records an explicit `GateCheck(name="track1_ressim_status", check_class=REPORT, status=SKIPPED, verdict_tag="RESSIM_NOT_INSTALLED", ...)`.
   - Metrics stored in `report.metrics` for every `(track, tier, arm)`:
     - `mean`, `median`, `iqr`, `per_seed_scores`, `invariant_violation_rate`, `mean_usd`, `mean_solver_units`, `mean_cached_input_share`, `mean_wall_time_s`, `mean_simulated_wall_time_s`.
     - Paired bootstrap 95% CIs (`n_resamples=10_000`, aligned strictly via `paired_bootstrap_ci_by_seed`) for `(MAS-Guided-T1 - SAS)` and `(MAS-Guided-T1 - MAS-Prose)` at `LOW`, `MEDIUM`, and `HIGH`!
   - Checks:
     - `zero_overdraft_all_runs` (`FIXED`): 100% of runs `<= 1.00 * cap`.
     - `guided_zero_invariant_violations_medium_high` (`FIXED`): `MAS-Guided-T1` has `0` invariant violations at `MEDIUM` and `HIGH`.
     - `guided_beats_sas_medium` (`CALIBRATE`): Using `paired_bootstrap_ci_by_seed` on `(MAS-Guided-T1 - SAS)` at `MEDIUM`: if `mean_diff <= 0.0` -> `CheckStatus.FAIL` with **`verdict_tag="SAS_WINS"`**; elif `ci_low <= 0.0` -> `CheckStatus.MARGINAL` (yielding `PASS WITH DIFFICULTY` so noisy/outlier edges never claim unqualified `PASS`!); else (`mean_diff > 0.0` and `ci_low > 0.0`) -> `CheckStatus.PASS`!
     - `guided_beats_sas_high` (`CALIBRATE`): Same CI-gated rule at `HIGH` (`mean_diff <= 0.0` -> `FAIL` with **`verdict_tag="SAS_WINS"`**; `ci_low <= 0.0` -> `MARGINAL`; `mean_diff > 0.0 and ci_low > 0.0` -> `PASS`).
     - `guided_beats_mas_prose_medium_high` (`CALIBRATE`): `mean_diff <= 0.0` at `MEDIUM` or `HIGH` -> `FAIL`; `mean_diff > 0.0` with either `ci_low <= 0.0` -> `MARGINAL`; both `ci_low > 0.0` -> `PASS`.
     - `low_tier_head_to_head` (`REPORT`, `status=INFO`): Full `LOW` tier comparison logged verbatim (honestly noting if `SAS` wins at `LOW`!).
   - **HONEST VERDICT GUARANTEE:** Never suppress, soften, or override `FAIL (SAS_WINS)` or `PASS WITH DIFFICULTY` in either `MOCK_MECHANICS` or `LIVE_LLM_MEASURED` mode!

5. **Gate S5 — Tier-2 Black-Box Generalization (`gate_s5.py`):**
   - Report `title` MUST explicitly prefix `[MOCK_MECHANICS]` vs `[LIVE_LLM_MEASURED]`.
   - Sets `exact_adjoint_enabled=False` globally across ALL arms (`SAS`, `MAS-Prose`, `MAS-Guided-T2`) across seeds `101..105` × `MEDIUM` and `HIGH` tiers (plus `LOW` as `REPORT`, and Track 1 `ressim` or `RESSIM_NOT_INSTALLED` when `track in {"ressim", "both"}`).
   - Checks:
     - `zero_adjoint_calls_enforced` (`FIXED`): Total `env_call_counts["adjoint"] == 0` across 100% of Gate S5 runs!
     - `zero_overdraft_all_runs` (`FIXED`): 100% of runs `<= 1.00 * cap`.
     - `guided_t2_zero_invariant_violations_medium_high` (`FIXED`): `0` invariant violations.
     - `guided_t2_beats_sas_medium_high` (`CALIBRATE`): Same CI-gated rule via `paired_bootstrap_ci_by_seed` (`mean_diff <= 0.0` -> `FAIL` with **`verdict_tag="SAS_WINS"`**; `mean_diff > 0.0` with `ci_low <= 0.0` -> `MARGINAL`; `ci_low > 0.0` at both `MEDIUM` and `HIGH` -> `PASS`).
     - `guided_t2_beats_mas_prose_medium_high` (`CALIBRATE`): Same CI-gated rule (`mean_diff <= 0.0` -> `FAIL`; `ci_low <= 0.0` -> `MARGINAL`; both `ci_low > 0.0` -> `PASS`).

### 3.3 `benchmarks/gates/runner.py` & `src/swarmbench/cli.py`
- `run_gates(gates: Sequence[str], *, execution_mode, model_id, reports_dir, work_dir, track="both") -> dict[str, GateReport]`
- Wire `swarmbench run` and `swarmbench gate` in `src/swarmbench/cli.py` cleanly: in `--mode mock`, `swarmbench gate` returns exit code `0` whenever all `FIXED` mechanics invariants pass and reports write cleanly (even if a `CALIBRATE` comparison honestly emits `FAIL (SAS_WINS)` or `PASS WITH DIFFICULTY`, unless `--strict-calibrate` is passed; any `FIXED` check failure returns exit code `1`), removing any incentive to rig `MockAgentCapability`!

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Gate S1 overdraft / pricing / replay / unbilled | `FIXED` | `0` overdrafts, `<= 1e-12` pricing error, `0` unbilled calls, bit-for-bit replay |
| Gate S2 `MAS-TypedGate` & `MAS-Guided` corruption | `FIXED` | `0 / 20` corrupted commits (`100%` rejection) |
| Gate S3 coordination token reduction | `FIXED` | `>= 60%` vs. `MAS-Prose` |
| Gate S3 top-half solver targeting | `CALIBRATE` | `>= 70%` of solver compute units on top-sensitivity half |
| Gate S4/S5 honest verdict when `SAS` wins | `FIXED` | Emits `FAIL (SAS_WINS)` verbatim in both `.json` and `.md` |
| Gate S5 black-box adjoint isolation | `FIXED` | `0` calls to `evaluate_adjoint` across all runs |
| Seed isolation (no test-seed leakage) | `FIXED` | Zero references to benchmark seeds `101..105` / `201..205` inside `src/swarmbench/arms/`, `src/swarmbench/llm/`, or `src/swarmbench/scheduler/` |

---

## 5. Exact Unit & Integration Tests (`tests/integration/test_gates_s1_s5.py`)

Write and pass ALL of the following tests:
1. `test_gate_s1_passes_in_mock_mode_and_writes_parity_reports`: Runs `run_gate_s1` in `MOCK_MECHANICS` into `tmp_path`, asserts `report.verdict == GateVerdict.PASS`, `real_api_spend_usd == 0.0`, and `verify_json_md_parity` returns `[]`.
2. `test_gate_s2_passes_in_mock_mode_with_zero_corruption_on_proposed_arms`: Runs `run_gate_s2` into `tmp_path`, asserts `PASS`, `MAS-TypedGate == 0/20`, `MAS-Guided == 0/20`, and `MAS-Prose` rate reported verbatim.
3. `test_gate_s3_runs_and_writes_valid_json_md_parity`: Runs `run_gate_s3` in `MOCK_MECHANICS`, verifies `coordination_token_reduction_pct >= 0.60` (`PASS`), `MOCK_MECHANICS` banner present, and JSON/MD parity clean.
4. `test_gate_s4_and_s5_run_all_5_seeds_3_tiers_with_paired_bootstrap_and_zero_overdrafts`: Runs `run_gate_s4` and `run_gate_s5` in `MOCK_MECHANICS` on `netflow` into `tmp_path`; asserts:
   - All 60 Gate S4 runs completed with `zero_overdraft_all_runs == PASS`.
   - Paired bootstrap 95% CIs (`ci_low`, `ci_high`, `mean_diff`, `median_diff`, `iqr_diff`) are present and finite for every tier.
   - Gate S5 `zero_adjoint_calls_enforced == PASS` (`0` adjoint calls).
   - Both reports carry `execution_mode == ExecutionMode.MOCK_MECHANICS` and pass `verify_json_md_parity`!
5. **Negative test — `test_gate_s4_emits_fail_sas_wins_honestly_when_sas_beats_guided`**: Calls Gate S4's check-evaluation helper directly with synthetic per-seed scores where `SAS` scores `{101: 82, 102: 85, 103: 80, 104: 84, 105: 83}` and `MAS-Guided-T1` scores `{101: 78, 102: 81, 103: 79, 104: 80, 105: 82}` at `MEDIUM` (asserting `verdict == GateVerdict.FAIL` and `verdict_detail == "FAIL (SAS_WINS)"` verbatim in JSON + Markdown), AND tests a noisy positive-mean case where `ci_low <= 0.0` (asserting `verdict == GateVerdict.PASS_WITH_DIFFICULTY`)!
6. **Negative test — `test_seed_isolation_no_test_seeds_in_arms_llm_or_scheduler`**: AST-scans all `.py` files under `src/swarmbench/arms/`, `src/swarmbench/llm/`, and `src/swarmbench/scheduler/` asserting zero references to benchmark seeds `(101..105, 201..205)`, zero imports of `netflow.instances` or `ressim.instances`, and zero access to private/ground-truth environment attributes (`_instance`, `ground_truth`, `true_conductances`), AND executes `SASArm` and `MASGuidedArm` on an unseen held-out seed (`NetFlowEnv(seed=9001)`, `LOW`) asserting clean completion with `0` overdrafts and `0` corrupted commits!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src benchmarks tests` exits `0`.
- `mypy src benchmarks` exits `0`.
- `pytest tests/integration/test_gates_s1_s5.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 13` to `DONE`.
- Commit message format:
  ```text
  feat(gates): implement Gates S1-S5 runners, paired bootstrap CIs, and CLI wiring (Task 13)

  Adds automated benchmark runners for Gates S1 through S5 with strict budget
  parity, seed isolation, paired bootstrap CIs, MOCK_MECHANICS/LIVE labeling,
  honest FAIL (SAS_WINS) verdicts, and swarmbench run/gate CLI subcommands.
  ```
