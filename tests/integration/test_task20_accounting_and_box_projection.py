"""Task 20: Tier-1 forward reuse, box-headroom projection, task norms, MVCC best-commit revert."""

from __future__ import annotations

from typing import Any

import pytest

from swarmbench.arms import ArmConfig, MASGuidedArm
from swarmbench.arms import mas_guided as mas_guided_mod
from swarmbench.arms.mas_typed_gate import BranchProposalResult
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.scheduler import SensitivityEngine, SensitivityTier
from swarmbench.scheduler.sensitivity import compute_role_separated_adjoint_guidance
from swarmbench.state.models import PatchOp, PatchOpKind, StatePatch


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(
        cap=cap,
        pricing=_pricing(),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def test_tier1_mas_guided_reuses_adjoint_forward_without_duplicate_forward_billing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = NetFlowEnv(seed=101)
    cap = BudgetCap(max_usd=5.0, max_solver_units=30.0)
    ledger = _ledger(cap)

    def _noop_worker(**kw: Any) -> BranchProposalResult:
        return BranchProposalResult(
            branch_id=kw["branch"].branch_id,
            agent_id="fake",
            patch=None,
            cand_hash=None,
            usd_spent=0.0,
            exploration_su_spent=0.0,
            simulated_latency_s=0.0,
            exhausted=False,
        )

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _noop_worker)
    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=1,
    )
    res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env, MockLLMClient(seed=101, pricing=_pricing()), ledger, cfg
    )
    # 1 adjoint call (1.5 SU) reuses adj.forward directly; 0 duplicate scheduler forward calls
    assert res.env_call_counts["adjoint"] == 1
    assert res.env_call_counts["forward"] == 0
    assert res.budget_snapshot.spent_solver_units == pytest.approx(1.5)


def test_box_headroom_projection_zeros_pinned_boundary_controls() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    bounds = env.static_bounds()
    # Pin valve_3 at lower bound 0.1 where grad_operating_objective is strongly negative
    controls = dict(env.initial_state().controls)
    controls["valve_3"] = bounds["controls.valve_3"][0]
    state = env.initial_state().model_copy(
        update={"discrete": dict(gt.discrete), "controls": controls}
    )
    ledger = _ledger(BudgetCap(max_usd=5.0, max_solver_units=100.0))
    adj = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")
    assert adj.grad_operating_objective["controls.valve_3"] < -0.5

    _, unproj_ctrl = compute_role_separated_adjoint_guidance(
        adj.forward.calibration_misfit,
        adj.grad_calibration_misfit,
        adj.grad_operating_objective,
        bounds,
        state=None,
    )
    _, proj_ctrl = compute_role_separated_adjoint_guidance(
        adj.forward.calibration_misfit,
        adj.grad_calibration_misfit,
        adj.grad_operating_objective,
        bounds,
        state=state,
    )
    assert unproj_ctrl["controls.valve_3"] < -0.2
    assert proj_ctrl["controls.valve_3"] == 0.0
    assert max(abs(v) for v in proj_ctrl.values()) == pytest.approx(1.0)


def test_task_branch_norms_eliminate_spurious_do_dg_ranking_inversion() -> None:
    env = NetFlowEnv(seed=104)
    gt = env.repaired_ground_truth_state()
    # Set subnet-0 completely to ground truth & oracle controls, while subnet-1 has unoptimized pump
    controls = dict(gt.controls)
    controls["pump_1"] = 0.5
    state = gt.model_copy(update={"controls": controls})
    ledger = _ledger(BudgetCap(max_usd=5.0, max_solver_units=100.0))
    report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=104).compute(
        env, state, ledger, agent_id="s", branch_id="global"
    )
    assert report.forward is not None
    assert report.forward.state_hash == state.state_hash()
    # Polluted grad_scalar_objective still ranks converged subnet-0 above unoptimized subnet-1
    assert report.branch_norms["subnet-0"] > report.branch_norms["subnet-1"]
    # Box-projected task_branch_norms properly ranks unoptimized subnet-1 above converged subnet-0
    assert report.task_branch_norms["subnet-1"] > report.task_branch_norms["subnet-0"]


def test_mas_guided_reverts_to_best_verified_clean_commit_on_pareto_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = NetFlowEnv(seed=105)
    gt = env.repaired_ground_truth_state()
    cap = BudgetCap(max_usd=100.0, max_solver_units=500.0)
    ledger = _ledger(cap)
    r1_regressed = {"ran": False}

    # Round 0: repair discrete defects + move to near-optimal calibrated state (high progress)
    # Round 1: submit a strictly Pareto-regressing continuous patch (worse M and worse O)
    def _scripted_worker(**kw: Any) -> BranchProposalResult:
        branch = kw["branch"]
        ridx = kw["round_idx"]
        bid = branch.branch_id
        ops: list[PatchOp] = []
        if ridx == 0:
            for dk in branch.discrete_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_DISCRETE, key=dk, value=gt.discrete[dk]))
            for pk in branch.param_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key=pk, value=gt.params[pk]))
            for ck in branch.control_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key=ck, value=gt.controls[ck]))
        elif ridx == 1 and bid == "subnet-0":
            # Regress both params (worsens M) and pump_0 (worsens O) while staying feasible
            r1_regressed["ran"] = True
            ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=0.35))
            ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key="pump_0", value=0.1))
        patch = (
            StatePatch(
                patch_id=f"{bid}-r{ridx}",
                base_commit=kw["base_commit"],
                branch_id=bid,
                agent_id=f"worker-{bid}",
                ops=tuple(ops),
            )
            if ops
            else None
        )
        return BranchProposalResult(
            branch_id=bid,
            agent_id=f"worker-{bid}",
            patch=patch,
            cand_hash=None,
            usd_spent=0.0,
            exploration_su_spent=0.0,
            simulated_latency_s=0.0,
            exhausted=False,
        )

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _scripted_worker)
    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=2,
    )
    res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env, MockLLMClient(seed=105, pricing=_pricing()), ledger, cfg
    )
    # Without MVCC best-clean revert, Round 1's regression would leave pump_0=0.1 and g_00=0.35.
    assert r1_regressed["ran"] is True
    assert res.oracle_score.invariants_passed is True
    assert res.final_state.controls["pump_0"] == pytest.approx(gt.controls["pump_0"])
    assert res.final_state.params["g_00"] == pytest.approx(gt.params["g_00"])
    assert res.oracle_score.composite_score > 90.0
