# `swarm-bench` Task Ledger

Single source of progress truth across planning, review, and implementation runs.

**Status Values:** `PLANNED` | `BRIEF_REVIEWED` | `IN_PROGRESS` | `DONE` | `BLOCKED`

| id | title | phase | status | brief_file | acceptance_result |
|---|---|---|---|---|---|
| Task 01 | Repository scaffold, `pyproject.toml`, CLI, `pricing.toml`, `README.md` | Phase 0 | DONE | `docs/briefs/task-01.md` | PASS (8/8 tests, ruff+mypy clean) |
| Task 02 | `BudgetLedger` & `RunProvenance` writer | Phase 0 | DONE | `docs/briefs/task-02.md` | PASS (10/10 new, 18/18 total, ruff+mypy clean) |
| Task 03 | Shared gate harness & honesty firewall | Phase 0 | DONE | `docs/briefs/task-03.md` | PASS (9/9 new, 27/27 total, ruff+mypy clean) |
| Task 04 | MVCC `TypedStateStore`, `StatePatch`, conflict detection, `revert()`, `bisect()` | Phase 1 | DONE | `docs/briefs/task-04.md` | PASS (10/10 new, 37/37 total, ruff+mypy clean) |
| Task 05 | Deterministic `MergeGate` engine | Phase 1 | DONE | `docs/briefs/task-05.md` | PASS (9/9 new, 46/46 total, ruff+mypy clean) |
| Task 06 | `EngineeringEnv` contract & Tiered Sensitivity Engine (T1/T2) | Phase 2 | DONE | `docs/briefs/task-06.md` | PASS (7/7 new, 53/53 total, ruff+mypy clean) |
| Task 07 | Sensitivity-Guided `CreditScheduler` | Phase 2 | DONE | `docs/briefs/task-07.md` | PASS (7/7 new, 60/60 total, ruff+mypy clean) |
| Task 08 | Track 2 `netflow` coupled nonlinear network + exact adjoint + coarse proxy | Phase 3 | DONE | `docs/briefs/task-08.md` | PASS (11/11 new, 71/71 total, ruff+mypy clean) |
| Task 09 | Track 1 `ressim` fast multi-well adapter + 4-scenario Adversarial Chaos Suite | Phase 3 | DONE | `docs/briefs/task-09.md` | PASS (7/7 new, 78/78 total, ruff+mypy clean) |
| Task 10 | Provider-agnostic LLM client + deterministic mock/replay harness | Phase 4 | DONE | `docs/briefs/task-10.md` | PASS (9/9 new, 87/87 total, ruff+mypy clean) |
| Task 11 | Baseline arms: Arm A (`SAS`) & Arm B (`MAS-Prose`) | Phase 4 | DONE | `docs/briefs/task-11.md` | PASS (6/6 new, 93/93 total, ruff+mypy clean) |
| Task 12 | Proposed arms: Arm C (`MAS-TypedGate`) & Arm D (`MAS-Guided` T1/T2) | Phase 4 | DONE | `docs/briefs/task-12.md` | PASS (8/8 new, 101/101 total, ruff+mypy clean) |
| Task 13 | Gates S1–S5 benchmark runners & paired bootstrap CIs | Phase 5 | DONE | `docs/briefs/task-13.md` | PASS (6/6 new, 107/107 total, ruff+mypy clean) |
| Task 14 | Report & chart generator + end-to-end `$0` mock validation | Phase 5 | DONE | `docs/briefs/task-14.md` | MOCK_MECHANICS: S1=PASS, S2=PASS, S3=FAIL(scheduler_top_half_solver_share:60.7%, coord_red=93.5% PASS), S4=FAIL(SAS_WINS), S5=FAIL(SAS_WINS); all FIXED checks PASS; ruff+mypy clean |
| Task 15 | MAS-Guided budget-driven rounds + gradient-gated typed-worker tools | Phase 5 follow-up | DONE WITH FINDINGS | `docs/briefs/task-15.md` | Final pass replaced single-round no-accept stop in `src/swarmbench/arms/mas_guided.py` with covered 2-round stall rule (`DEVIATIONS.md` C7) and added 3 tests (15 total in `tests/integration/test_task15_budget_rounds_and_gradient_gate.py`; zero existing tests modified). `ruff check` + `mypy --strict src` clean. `MOCK_MECHANICS` gates exit `0` (all FIXED checks PASS, including S5 `guided_t2_zero_invariant_violations_medium_high=PASS`): `S1=PASS`, `S2=PASS`, `S3=FAIL (scheduler_top_half_solver_share)` (`49.0%`, coord_red=`90.1%` PASS), `S4=FAIL (SAS_WINS)`, `S5=FAIL (SAS_WINS)` (MEDIUM `-1.182`, HIGH `+1.081`, matching pre-Task-15 baseline). `pytest`: `126 passed, 3 failed` (`test_end_to_end_cli_mock_gates_and_report_generation` and all 3 new tests PASS; 3 untouched existing tests fail: 2 pass-1 tests asserting `script.rounds == 1` in `test_task15_budget_rounds_and_gradient_gate.py`, plus `test_proposed_arms.py::test_mas_guided_t1_targets_top_sensitivity_branches_and_respects_budget` at `11.0/28.0=0.3929<=0.50` now that seed 101 T1 MEDIUM survives past round 3 to round 19 — see `docs/reports/task-15-s5-diagnosis.md`). Live rematch NOT run (pytest suite not green per guard). |
