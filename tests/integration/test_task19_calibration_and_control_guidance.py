"""Task 19: symmetric Polyak calibration & control guidance, worker finish gating, progress."""

from __future__ import annotations

import json
from typing import Any

from swarmbench.arms import ArmConfig, SASArm
from swarmbench.arms.mas_typed_gate import (
    BranchProposalResult,
    commit_branch_proposals_deterministically,
    run_typed_worker_branch,
)
from swarmbench.arms.tools import (
    adjoint_to_compact_dict,
    branch_qualified_keys,
    compute_role_separated_adjoint_guidance,
)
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
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.scheduler import SensitivityEngine, SensitivityTier
from swarmbench.state.models import PatchOp, PatchOpKind, StatePatch
from swarmbench.state.store import TypedStateStore


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(
        cap=cap,
        pricing=_pricing(),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


class _RecordingScriptedClient(LLMClient):
    """Deterministic stub client recording every dispatched LLMRequest."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__()
        self._responses = list(responses)
        self._idx = 0
        self.requests: list[LLMRequest] = []

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self.requests.append(request)
        self._dispatch_count += 1
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return LLMResponse(
            call_id=f"eof-{self._idx}",
            model_id=request.model_id,
            content="",
            tool_calls=(),
            thinking_text="",
            usage=TokenUsage(100, 0, 10, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
        )


def test_role_separated_polyak_and_control_guidance_reduces_misfit_and_raises_objective() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    state = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    bounds = env.static_bounds()
    ledger = _ledger(BudgetCap(max_usd=100.0, max_solver_units=1000.0))

    adj0 = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")
    compact = adjoint_to_compact_dict(adj0, static_bounds=bounds)
    assert "polyak_calibration_step" in compact
    assert "normalized_control_gradient" in compact
    p_step, n_ctrl = compute_role_separated_adjoint_guidance(
        adj0.forward.calibration_misfit,
        adj0.grad_calibration_misfit,
        adj0.grad_operating_objective,
        bounds,
    )
    assert compact["polyak_calibration_step"] == p_step
    assert compact["normalized_control_gradient"] == n_ctrl
    assert all(-1.0 <= v <= 1.0 for v in n_ctrl.values())

    for _ in range(4):
        adj = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")
        polyak, norm_c = compute_role_separated_adjoint_guidance(
            adj.forward.calibration_misfit,
            adj.grad_calibration_misfit,
            adj.grad_operating_objective,
            bounds,
        )
        new_params = {
            k: max(
                bounds[f"params.{k}"][0],
                min(bounds[f"params.{k}"][1], state.params[k] + polyak[f"params.{k}"]),
            )
            for k in state.params
        }
        new_controls = {
            k: max(
                bounds[f"controls.{k}"][0],
                min(
                    bounds[f"controls.{k}"][1],
                    state.controls[k]
                    + 0.25
                    * (bounds[f"controls.{k}"][1] - bounds[f"controls.{k}"][0])
                    * norm_c[f"controls.{k}"],
                ),
            )
            for k in state.controls
        }
        state = state.model_copy(update={"params": new_params, "controls": new_controls})

    score = env.score_final_oracle(state)
    assert score.invariants_passed is True
    assert score.calibration_score > 28.0
    assert score.optimization_score > 28.0


def test_tier1_sensitivity_report_injects_sliced_role_guidance_and_hides_finish() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    state = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    cap = BudgetCap(max_usd=5.0, max_solver_units=500.0)
    ledger = _ledger(cap)
    report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=101).compute(
        env, state, ledger, agent_id="s", branch_id="global"
    )
    assert report.calibration_misfit is not None
    assert report.operating_objective is not None
    assert len(report.polyak_calibration_step) == len(state.params)
    assert len(report.normalized_control_gradient) == len(state.controls)

    branch = env.branches()[0]
    allowed = branch_qualified_keys(branch)
    first_ctrl = next(k for k in sorted(allowed) if k.startswith("controls."))
    stub = _RecordingScriptedClient(
        [
            LLMResponse(
                call_id="w-0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc-0",
                        name="propose_patch",
                        arguments={"updates": {first_ctrl: 0.5}},
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 40, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            )
        ]
    )
    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=10,
    )
    res = run_typed_worker_branch(
        env=env,
        llm=stub,
        branch_ledger=_ledger(cap),
        branch=branch,
        base_commit="c0",
        base_state=state,
        round_idx=1,
        config=cfg,
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=report.param_gradients,
        injected_report=report,
    )
    assert res.patch is not None
    assert len(stub.requests) == 1
    req = stub.requests[0]
    offered = {s.name for s in req.tool_schemas}
    assert "propose_patch" in offered
    assert "run_forward" not in offered
    assert "run_coarse" not in offered
    assert "finish" not in offered

    payload: dict[str, Any] = json.loads(req.messages[-1].content)
    adj_view = payload["latest_adjoint"]
    assert set(adj_view["polyak_calibration_step"]).issubset(allowed)
    assert set(adj_view["normalized_control_gradient"]).issubset(allowed)
    assert len(adj_view["polyak_calibration_step"]) == len(branch.param_keys)
    assert len(adj_view["normalized_control_gradient"]) == len(branch.control_keys)


def test_sas_preserves_calibrated_state_even_when_uncalibrated_scalar_j_is_higher() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    uncal_opt = env.initial_state().model_copy(
        update={"discrete": dict(gt.discrete), "controls": dict(gt.controls)}
    )
    # Confirm precondition: J(g_init, u_oracle) > J(g_true, u_oracle) on seed 101
    fwd_uncal = env._run_forward_unbilled(uncal_opt)
    fwd_cal = env._run_forward_unbilled(gt)
    assert fwd_uncal.scalar_objective > fwd_cal.scalar_objective

    cap = BudgetCap(max_usd=5.0, max_solver_units=40.0)
    cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=12,
    )
    disc_updates = {f"discrete.{k}": v for k, v in gt.discrete.items()}
    ctrl_updates = {f"controls.{k}": v for k, v in gt.controls.items()}
    param_updates = {f"params.{k}": v for k, v in gt.params.items()}
    stub = _RecordingScriptedClient(
        [
            # Step 0: repair discrete + set optimal controls (still uncalibrated g_init)
            LLMResponse(
                call_id="s0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="c0",
                        name="apply_edit",
                        arguments={"updates": {**disc_updates, **ctrl_updates}},
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 50, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            # Step 1: verify uncalibrated (g_init, u_oracle) -> high scalar J
            LLMResponse(
                call_id="s1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(ToolCall(call_id="c1", name="run_forward", arguments={}),),
                thinking_text="",
                usage=TokenUsage(200, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            # Step 2: calibrate params.g -> g_true
            LLMResponse(
                call_id="s2",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="c2",
                        name="apply_edit",
                        arguments={"updates": param_updates},
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 80, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            # Step 3: verify calibrated (g_true, u_oracle) -> lower scalar J, ~140x lower misfit
            LLMResponse(
                call_id="s3",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(ToolCall(call_id="c3", name="run_forward", arguments={}),),
                thinking_text="",
                usage=TokenUsage(200, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            # Step 4: finish
            LLMResponse(
                call_id="s4",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(ToolCall(call_id="c4", name="finish", arguments={}),),
                thinking_text="",
                usage=TokenUsage(200, 0, 15, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
        ]
    )
    res = SASArm().run(env, stub, _ledger(cap), cfg)
    assert res.oracle_score.invariants_passed is True
    assert res.oracle_score.calibration_score > 34.0
    assert res.oracle_score.composite_score > 99.0


def test_commit_branch_proposals_reports_positive_rel_gain_on_calibration_improvement() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()
    base = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    fwd_base = env._run_forward_unbilled(base)

    store = TypedStateStore(base, allow_disjoint_auto_merge=True)
    known = {
        base.state_hash(): {
            "scalar_objective": fwd_base.scalar_objective,
            "calibration_misfit": fwd_base.calibration_misfit,
            "operating_objective": fwd_base.operating_objective,
        }
    }
    # Commit g_true parameters on seed 101: misfit drops ~99%, scalar_objective drops -0.24
    ops = tuple(PatchOp(op=PatchOpKind.SET_PARAM, key=k, value=v) for k, v in gt.params.items())
    patch = StatePatch(
        patch_id="cal-only-0",
        base_commit=store.head().commit_id,
        branch_id="subnet-0",
        agent_id="worker-subnet-0",
        ops=ops,
    )
    prop = BranchProposalResult(
        branch_id="subnet-0",
        agent_id="worker-subnet-0",
        patch=patch,
        cand_hash=None,
        usd_spent=0.0,
        exploration_su_spent=0.0,
        simulated_latency_s=0.0,
        exhausted=False,
    )
    cap = BudgetCap(max_usd=5.0, max_solver_units=20.0)
    outcomes, exhausted = commit_branch_proposals_deterministically(
        env=env,
        store=store,
        audit_path=None,
        proposals=[(prop, _ledger(cap))],
        known_metrics=known,
    )
    assert not exhausted
    accepted, _fb, _su, rel_gain = outcomes["subnet-0"]
    assert accepted is True
    assert rel_gain > 0.01
