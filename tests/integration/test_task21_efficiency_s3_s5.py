"""Task 21: coarse surrogate stability, Tier-2 role-separated sensitivity, 0-SU reprojection,
and MAS-Guided MEDIUM solver-unit efficiency & top-half share concentration."""

from __future__ import annotations

import math

import pytest

from swarmbench.arms import ArmConfig, MASGuidedArm
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    NETFLOW_BENCHMARK_SEEDS,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.scheduler import SensitivityEngine, SensitivityTier, Tier2Method
from swarmbench.scheduler.sensitivity import reproject_sensitivity_report


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(
        cap=cap,
        pricing=_pricing(),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def test_coarse_surrogate_damped_newton_converges_without_mass_blowup() -> None:
    env = NetFlowEnv(seed=102, exact_adjoint_enabled=False)
    gt = env.repaired_ground_truth_state()
    ledger = _ledger(BudgetCap(max_usd=5.0, max_solver_units=50.0))

    # Test both initial repaired state and a high-conductance / high-pump state that
    # previously caused undamped coarse Newton divergence.
    repaired = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    high_load_controls = dict(repaired.controls)
    for k in high_load_controls:
        if k.startswith("pump_"):
            high_load_controls[k] = 2.0
    high_load = repaired.model_copy(update={"controls": high_load_controls})

    for st in (repaired, high_load, gt):
        coarse = env.evaluate_coarse(st, ledger, agent_id="t", branch_id="g", role="t")
        assert coarse.all_finite is True
        assert math.isfinite(coarse.calibration_misfit)
        assert math.isfinite(coarse.operating_objective)
        assert coarse.mass_residual < 1e-5


def test_tier2_sensitivity_produces_role_separated_guidance_within_budget_cap() -> None:
    env = NetFlowEnv(seed=101, exact_adjoint_enabled=False)
    gt = env.repaired_ground_truth_state()
    repaired = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    cap = BudgetCap(max_usd=0.25, max_solver_units=60.0)
    ledger = _ledger(cap)

    engine = SensitivityEngine(
        tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
        seed=101,
    )
    report = engine.compute(
        env,
        repaired,
        ledger,
        agent_id="sensitivity_engine",
        branch_id="global",
        known_fine_misfit=0.015,
    )
    assert report.solver_units_spent <= 0.15 * cap.max_solver_units + 1e-9
    assert report.calibration_misfit is not None
    assert report.calibration_misfit <= 0.015 + 1e-12
    assert report.operating_objective is not None
    assert len(report.polyak_calibration_step) > 0
    assert len(report.normalized_control_gradient) > 0
    assert len(report.task_branch_norms) == len(env.branches())
    assert sum(report.task_branch_weights.values()) == pytest.approx(1.0)


def test_reproject_sensitivity_report_is_zero_su_and_shrinks_step_and_norms() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    base_state = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    bounds = env.static_bounds()
    ledger = _ledger(BudgetCap(max_usd=5.0, max_solver_units=60.0))

    base_report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=101).compute(
        env,
        base_state,
        ledger,
        agent_id="sensitivity_engine",
        branch_id="global",
        ref_misfit=0.05,
    )
    su_before = ledger.snapshot().spent_solver_units

    # Advance params halfway along polyak_calibration_step and pin controls at active bounds
    new_params = dict(base_state.params)
    for qk, dp in base_report.polyak_calibration_step.items():
        pk = qk.split(".", 1)[1]
        lo, hi = bounds[qk]
        new_params[pk] = min(hi, max(lo, float(new_params[pk]) + 0.5 * dp))
    new_controls = dict(base_state.controls)
    for qk, gval in base_report.grad_operating_objective.items():
        if not qk.startswith("controls."):
            continue
        ck = qk.split(".", 1)[1]
        lo, hi = bounds[qk]
        new_controls[ck] = hi if gval >= 0.0 else lo
    moved_state = base_state.model_copy(update={"params": new_params, "controls": new_controls})

    reproj = reproject_sensitivity_report(
        base_report,
        env.branches(),
        base_state,
        moved_state,
        bounds,
        current_misfit=0.01,
        current_operating=base_report.operating_objective,
        ref_misfit=0.05,
    )
    # Zero solver units spent
    assert ledger.snapshot().spent_solver_units == pytest.approx(su_before)
    # Controls pinned at active bounds have 0.0 projected ascent gradient
    assert all(v == 0.0 for v in reproj.normalized_control_gradient.values())
    # Remaining Polyak step magnitude shrinks relative to base report
    base_p_l1 = sum(abs(v) for v in base_report.polyak_calibration_step.values())
    reproj_p_l1 = sum(abs(v) for v in reproj.polyak_calibration_step.values())
    assert reproj_p_l1 < base_p_l1
    # Task branch norms shrink as controls saturate and misfit drops
    assert sum(reproj.task_branch_norms.values()) < sum(base_report.task_branch_norms.values())


def test_mas_guided_medium_completes_within_su_budget_and_concentrates_top_half() -> None:
    cap = BudgetCap(max_usd=0.25, max_solver_units=60.0)
    su_vals: list[float] = []
    top_shares: list[float] = []
    for seed in NETFLOW_BENCHMARK_SEEDS:
        env = NetFlowEnv(seed=seed)
        ledger = _ledger(cap)
        cfg = ArmConfig(
            arm_name=ArmName.MAS_GUIDED_T1,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            budget_tier=BudgetTier.MEDIUM,
            budget_cap=cap,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            max_steps=40,
        )
        res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
            env, MockLLMClient(seed=seed, pricing=_pricing()), ledger, cfg
        )
        assert res.status == "COMPLETED"
        assert res.budget_snapshot.spent_solver_units < 45.0
        assert res.corrupted_commits == 0
        assert res.invariant_violations == 0
        su_vals.append(res.budget_snapshot.spent_solver_units)

        ranked = sorted(
            res.initial_branch_sensitivities.keys(),
            key=lambda bid: (-res.initial_branch_sensitivities[bid], bid),
        )
        top_ids = set(ranked[: math.ceil(len(ranked) / 2)])
        branch_su = {k: v for k, v in res.branch_solver_units.items() if k != "global"}
        total_su = sum(branch_su.values())
        top_shares.append(sum(branch_su.get(bid, 0.0) for bid in top_ids) / max(total_su, 1e-12))

    assert (sum(su_vals) / len(su_vals)) < 40.0
    assert (sum(top_shares) / len(top_shares)) >= 0.70
