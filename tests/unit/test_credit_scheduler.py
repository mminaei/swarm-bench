from __future__ import annotations

import pytest

from swarmbench.ledger import BudgetSnapshot
from swarmbench.scheduler import (
    BranchRoundOutcome,
    BranchStatus,
    CreditScheduler,
    SchedulerConfig,
    SensitivityReport,
    SensitivityTier,
)


def _make_snapshot(*, rem_usd: float = 0.50, rem_su: float = 60.0) -> BudgetSnapshot:
    return BudgetSnapshot(
        max_usd=1.0,
        spent_usd=max(0.0, 1.0 - rem_usd),
        reserved_usd=0.0,
        remaining_usd=rem_usd,
        max_solver_units=60.0,
        spent_solver_units=max(0.0, 60.0 - rem_su),
        reserved_solver_units=0.0,
        remaining_solver_units=rem_su,
        total_llm_calls=0,
        total_solver_calls=0,
        total_tokens_uncached=0,
        total_tokens_cached=0,
        total_tokens_output=0,
        total_tokens_thinking=0,
        coordination_tokens=0,
        overdraft_detected=False,
        real_api_spend_usd=0.0,
    )


def _make_sens(norms: dict[str, float]) -> SensitivityReport:
    total = sum(norms.values())
    weights = {k: v / total for k, v in norms.items()}
    return SensitivityReport(
        tier=SensitivityTier.TIER_1_ADJOINT,
        method="exact_adjoint",
        branch_norms=norms,
        branch_normalized_weights=weights,
        param_gradients={},
        solver_units_spent=1.5,
        n_evaluations=1,
    )


def test_skewed_sensitivity_allocates_at_least_70_percent_to_top_half() -> None:
    bids = ("b0", "b1", "b2", "b3")
    scheduler = CreditScheduler(bids)
    init_sens = _make_sens({"b0": 10.0, "b1": 6.0, "b2": 1.5, "b3": 0.8})
    inv = {b: 0.0 for b in bids}

    rem_usd = 0.50
    rem_su = 60.0
    for r in range(4):
        scheduler.update_signals(init_sens, inv)
        alloc = scheduler.allocate_round(r, _make_snapshot(rem_usd=rem_usd, rem_su=rem_su))
        assert alloc.grants
        outcomes = tuple(
            BranchRoundOutcome(
                branch_id=g.branch_id,
                rel_objective_gain=0.10,
                gate_accepted=True,
                usd_spent=g.max_usd,
                solver_units_spent=g.max_solver_units,
            )
            for g in alloc.grants
        )
        rem_usd -= alloc.total_usd_granted
        rem_su -= alloc.total_solver_units_granted
        scheduler.record_round_outcomes(outcomes)

    assert scheduler.top_half_solver_share(init_sens) >= 0.70


def test_invariant_severity_boosts_branch_with_unresolved_defect() -> None:
    bids = ("b0", "b1", "b2", "b3")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"b0": 2.0, "b1": 0.5, "b2": 1.0, "b3": 0.5})
    inv = {"b0": 0.0, "b1": 0.0, "b2": 1.0, "b3": 0.0}
    scheduler.update_signals(sens, inv)

    alloc = scheduler.allocate_round(0, _make_snapshot())
    by_branch = {g.branch_id: g for g in alloc.grants}
    assert "b2" in by_branch
    assert by_branch["b2"].priority_score > by_branch["b0"].priority_score

    # Record 2 low-gain rounds on b2 while severity > 0 -> must NOT plateau
    for _ in range(2):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome(
                    branch_id="b2",
                    rel_objective_gain=0.001,
                    gate_accepted=True,
                    usd_spent=0.01,
                    solver_units_spent=2.0,
                ),
            )
        )
    assert scheduler.states()["b2"].status == BranchStatus.ACTIVE


def test_diminishing_returns_decay_shifts_budget_after_repeated_rounds() -> None:
    bids = ("b0", "b1")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"b0": 1.2, "b1": 1.0})
    inv = {"b0": 0.0, "b1": 0.0}
    scheduler.update_signals(sens, inv)

    alloc0 = scheduler.allocate_round(0, _make_snapshot())
    prio0 = {g.branch_id: g.priority_score for g in alloc0.grants}
    assert prio0["b0"] > prio0["b1"]

    for _ in range(3):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome(
                    branch_id="b0",
                    rel_objective_gain=0.05,
                    gate_accepted=True,
                    usd_spent=0.02,
                    solver_units_spent=4.0,
                ),
            )
        )
    alloc1 = scheduler.allocate_round(3, _make_snapshot())
    states = scheduler.states()
    assert states["b1"].last_priority_score > states["b0"].last_priority_score
    assert alloc1.grants[0].branch_id == "b1"


def test_plateau_termination_after_two_low_gain_rounds() -> None:
    bids = ("branch-0", "branch-1")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"branch-0": 5.0, "branch-1": 5.0})
    scheduler.update_signals(sens, {"branch-0": 0.0, "branch-1": 0.0})

    for gain in (0.008, 0.004):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome(
                    branch_id="branch-0",
                    rel_objective_gain=gain,
                    gate_accepted=True,
                    usd_spent=0.01,
                    solver_units_spent=2.0,
                ),
            )
        )
    assert scheduler.states()["branch-0"].status == BranchStatus.PLATEAUED
    alloc = scheduler.allocate_round(2, _make_snapshot())
    assert all(g.branch_id != "branch-0" for g in alloc.grants)


def test_convergence_termination_when_sensitivity_below_tolerance() -> None:
    bids = ("branch-0", "branch-1")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"branch-0": 1000.0, "branch-1": 0.5})
    scheduler.update_signals(sens, {"branch-0": 0.0, "branch-1": 0.0})
    assert scheduler.states()["branch-1"].status == BranchStatus.CONVERGED
    assert "branch-1" not in scheduler.active_branches()


def test_repeated_merge_gate_violations_terminates_rogue_branch() -> None:
    bids = ("b0", "b1", "b2", "branch-3")
    scheduler = CreditScheduler(bids, SchedulerConfig(max_consecutive_rejections=3))
    sens = _make_sens({"b0": 2.0, "b1": 2.0, "b2": 2.0, "branch-3": 3.0})
    scheduler.update_signals(sens, {b: 0.0 for b in bids})

    for _ in range(3):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome(
                    branch_id="branch-3",
                    rel_objective_gain=0.0,
                    gate_accepted=False,
                    usd_spent=0.01,
                    solver_units_spent=1.0,
                ),
            )
        )
    assert scheduler.states()["branch-3"].status == BranchStatus.TERMINATED_VIOLATIONS
    alloc = scheduler.allocate_round(3, _make_snapshot())
    assert all(g.branch_id != "branch-3" for g in alloc.grants)
    assert pytest.approx(sum(g.share for g in alloc.grants), abs=1e-12) == 1.0


def test_allocations_never_exceed_remaining_budget_even_near_zero() -> None:
    bids = ("b0", "b1", "b2", "b3")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"b0": 5.0, "b1": 4.0, "b2": 2.0, "b3": 1.0})
    scheduler.update_signals(sens, {b: 0.0 for b in bids})

    for step in range(20):
        rem_usd = 0.50 * ((0.001 / 0.50) ** (step / 19.0))
        rem_su = 20.0 - step * (19.5 / 19.0)
        alloc = scheduler.allocate_round(step, _make_snapshot(rem_usd=rem_usd, rem_su=rem_su))
        assert 0.0 <= alloc.total_usd_granted <= rem_usd + 1e-12
        assert 0.0 <= alloc.total_solver_units_granted <= rem_su + 1e-12
        for g in alloc.grants:
            assert g.max_usd > 0.0
            assert g.max_solver_units > 0.0

    empty_alloc = scheduler.allocate_round(99, _make_snapshot(rem_usd=0.001, rem_su=0.5))
    assert empty_alloc.grants == ()
    assert empty_alloc.total_usd_granted == 0.0
    assert empty_alloc.total_solver_units_granted == 0.0


def test_two_gate_rejections_do_not_falsely_plateau_active_branch() -> None:
    bids = ("branch-0", "branch-1")
    scheduler = CreditScheduler(
        bids, SchedulerConfig(max_consecutive_rejections=3, plateau_patience=2)
    )
    sens = _make_sens({"branch-0": 5.0, "branch-1": 2.0})
    scheduler.update_signals(sens, {"branch-0": 0.0, "branch-1": 0.0})

    for _ in range(2):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome(
                    branch_id="branch-0",
                    rel_objective_gain=0.0,
                    gate_accepted=False,
                    usd_spent=0.01,
                    solver_units_spent=1.0,
                ),
            )
        )
    assert scheduler.states()["branch-0"].status == BranchStatus.ACTIVE
    alloc = scheduler.allocate_round(2, _make_snapshot())
    assert any(g.branch_id == "branch-0" for g in alloc.grants)

    scheduler.record_round_outcomes(
        (
            BranchRoundOutcome(
                branch_id="branch-0",
                rel_objective_gain=0.0,
                gate_accepted=False,
                usd_spent=0.01,
                solver_units_spent=1.0,
            ),
        )
    )
    assert scheduler.states()["branch-0"].status == BranchStatus.TERMINATED_VIOLATIONS
