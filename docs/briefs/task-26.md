# Implementation Brief — Task 26: Cross-Arm Prompt, Tier-2 `run_coarse`, and Ablation-Arm Parity + Checked-In Report Refresh

- **Phase:** Fairness & completeness programme (pre-live freeze)
- **Branch:** `task-26` stacked on `task-25`
- **Dependencies:** Tasks 22–25 (`turns.py`, `context.py`, `selection.py`, `benchmarks/live/`)
- **Spec References:** §2 (identical treatment, honest verdicts), §4.3 (Tier-2 black-box sensitivities), §6 (4-arm parity; Arm D identical to Arm C except guided credit scheduler), §8 (Gates S1–S5 & checked-in reports)

---

## 1. Verified Diagnosis

1. **Prompt information asymmetry:** `_TYPED_WORKER_SYS_PROMPT` (`mas_typed_gate.py`) explicitly listed the healthy discrete target values `(unit_scale='1.0', check_valve=1, heater_polarity=1, legacy_alias_lock=False)`, whereas `SAS_SYSTEM_PROMPT` (`sas.py`) and `_WORKER_SYS_PROMPT` (`mas_prose.py`) did not, and `_WORKER_SYS_PROMPT` still instructed `MAS-Prose` workers to ascend combined `scalar_objective` rather than role-separated Polyak calibration + normalized control gradients.
2. **Tier-2 (`run_coarse`) tool handicap in Gate S5:** `EnvToolBox.run_coarse` (`tools.py`) truncated `probe_keys` to `max_probes=4` even when an agent explicitly requested more keys, defaulted `SAS` to 4 alphabetical `controls.pump_*` keys (0 `params.*` keys), and returned only `d(scalar_objective)/dx` while discarding `calibration_misfit` and `operating_objective` differences already computed on `CoarseResult`—whereas `MAS-Guided-T2`'s `SensitivityEngine` injected role-separated `grad_calibration_misfit`, `grad_operating_objective`, `polyak_calibration_step`, and `normalized_control_gradient`.
3. **`MAS-Prose` worker truncation handicap:** `MASProseArm._run_worker_round` still clamped workers to `512` output / `256` thinking tokens (removed from typed workers in Task 16), lacked Task 22's one-shot `MAX_TOKENS`/empty-turn recovery, omitted `static_bounds`/`state` box-headroom projection on `adjoint_to_compact_dict`, and terminated the entire run whenever one worker reached its 1/4 per-round sub-cap.
4. **Confounded Arm C (`MAS-TypedGate`) vs. Arm D (`MAS-Guided`) ablation:** `MASTypedGateArm` applied its `0.45` tranche multiplier to pre-call USD reservations and terminated the entire run on the first worker sub-cap hit—stranding `~$0.2275` (`91%`) of `$0.25` at `MEDIUM` and `~$0.3933` (`66%`) of `$0.60` at `HIGH`—and lacked both `proposal_commit_priority_bucket` commit ordering and Task 24's `BestVerifiedTracker` MVCC revert.
5. **Stale checked-in reports:** `benchmarks/reports/SUMMARY.md` and `gate-s1..s5.{json,md}` were still pinned to Task 14 commit `595407a`.

---

## 2. Scope of Fixes

1. **Prompt parity:** Align discrete defect reference examples symmetrically across `SAS_SYSTEM_PROMPT`, `MASProseArm._WORKER_SYS_PROMPT`, and `_TYPED_WORKER_SYS_PROMPT`, and give `MASProseArm` workers symmetric role-separated Polyak/control guidance instructions.
2. **Tier-2 `run_coarse` parity:** Probe all explicitly requested `probe_keys` when `max_probes=None` (defaulting un-parameterized calls to a balanced 2-control + 2-param sample) and expose role-separated `grad_calibration_misfit`, `grad_operating_objective`, `polyak_calibration_step`, and `normalized_control_gradient` via `EnvToolBox.last_coarse_guidance` across `SASArm`, `MASProseArm`, and `run_typed_worker_branch`.
3. **`MAS-Prose` worker parity:** Remove `512/256` worker token clamps, wire shared one-shot `is_empty_or_truncated` / `recovery_request`, pass `static_bounds` and `state` to `adjoint_to_compact_dict`, and continue rounds while root budget supports writes.
4. **`MAS-TypedGate` ablation parity:** Grant flat `1/n_w` remaining USD per round (preventing artificial `0.45` worst-case reservation starvation while preserving flat equal budget splits), order round commits via `proposal_commit_priority_bucket`, and restore the best verified clean MVCC commit via shared `BestVerifiedTracker`.
5. **Refresh checked-in `benchmarks/reports/`:** Regenerate `gate-s1..s5.{json,md}`, `charts/*.{png,svg}`, `summary.json`, and `SUMMARY.md` in `MOCK_MECHANICS` mode and verify `run_honesty_firewall` passes cleanly. Record **DEVIATIONS C11**.

---

## 3. Verification & Close

- `tests/integration/test_task26_cross_arm_and_tier2_parity.py` verifying all four parity fixes.
- `ruff check src benchmarks tests`, `mypy --strict src`, full `pytest -q` green.
- Regenerated `benchmarks/reports/` passing `tests/unit/test_claims_grep.py` with verbatim verdicts recorded in `docs/LEDGER.md`.
- `$0.0` live LLM spend; commit on `task-26`, do not push or merge.
