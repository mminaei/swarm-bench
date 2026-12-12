"""Task 26: cross-arm prompt parity, Tier-2 run_coarse, MAS-Prose & MAS-TypedGate parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from benchmarks.gates.runner import execute_arm_run

from swarmbench.arms import (
    ArmConfig,
    EnvToolBox,
    MASProseArm,
    MASTypedGateArm,
    SASArm,
)
from swarmbench.arms import mas_typed_gate as mas_typed_gate_mod
from swarmbench.arms.mas_prose import _WORKER_SYS_PROMPT
from swarmbench.arms.mas_typed_gate import (
    _TYPED_WORKER_SYS_PROMPT,
    BranchProposalResult,
)
from swarmbench.arms.sas import SAS_SYSTEM_PROMPT
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger import BudgetLedger, TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.state.models import PatchOp, PatchOpKind, StatePatch


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=ExecutionMode.MOCK_MECHANICS)


class _RecordingScriptedClient(LLMClient):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__()
        self._client_kind = "stub"
        self._responses = list(responses)
        self._idx = 0
        self.seen_requests: list[LLMRequest] = []

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self._dispatch_count += 1
        self.seen_requests.append(request)
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def test_discrete_reference_and_role_separated_guidance_aligned_across_all_arms() -> None:
    required_literals = (
        "unit_scale='1.0'",
        "check_valve=1",
        "heater_polarity=1",
        "legacy_alias_lock=False",
        "polyak_calibration_step",
        "grad_operating_objective",
    )
    for prompt_name, prompt_text in (
        ("SAS_SYSTEM_PROMPT", SAS_SYSTEM_PROMPT),
        ("MASProseArm._WORKER_SYS_PROMPT", _WORKER_SYS_PROMPT),
        ("_TYPED_WORKER_SYS_PROMPT", _TYPED_WORKER_SYS_PROMPT),
    ):
        for lit in required_literals:
            assert lit in prompt_text, f"{prompt_name} missing symmetric reference {lit!r}"


def test_tier2_run_coarse_probes_all_requested_keys_and_emits_role_separated_guidance() -> None:
    env = NetFlowEnv(seed=101, exact_adjoint_enabled=False)
    gt = env.repaired_ground_truth_state()
    state = env.initial_state().model_copy(update={"discrete": dict(gt.discrete)})
    cap = BudgetCap(max_usd=5.0, max_solver_units=40.0)
    ledger = _ledger(cap)
    toolbox = EnvToolBox(env, ledger, agent_id="sas-agent", branch_id="main", role="sas")

    # Request 8 explicit keys (4 controls + 4 params) — must NOT truncate to 4.
    requested = [
        "controls.pump_0",
        "controls.pump_1",
        "controls.valve_0",
        "controls.valve_1",
        "params.g_00",
        "params.g_01",
        "params.g_08",
        "params.g_16",
    ]
    coarse, dgrad = toolbox.run_coarse(state, probe_keys=requested)
    assert coarse.all_finite is True
    assert set(dgrad.keys()) == set(requested)
    guidance = toolbox.last_coarse_guidance
    assert set(guidance["grad_calibration_misfit"].keys()) == set(requested)
    assert set(guidance["grad_operating_objective"].keys()) == set(requested)
    assert set(guidance["polyak_calibration_step"].keys()) == {
        k for k in requested if k.startswith("params.")
    }
    assert set(guidance["normalized_control_gradient"].keys()) == {
        k for k in requested if k.startswith("controls.")
    }

    # Verify SASArm embeds role-separated coarse guidance directly in run_coarse tool output.
    stub = _RecordingScriptedClient(
        [
            LLMResponse(
                call_id="c-0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc-0",
                        name="run_coarse",
                        arguments={"probe_keys": requested},
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 40, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
            LLMResponse(
                call_id="c-1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(ToolCall(call_id="tc-1", name="finish", arguments={}),),
                thinking_text="",
                usage=TokenUsage(300, 0, 15, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
        ]
    )
    SASArm().run(
        env,
        stub,
        _ledger(cap),
        ArmConfig(
            arm_name=ArmName.SAS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            budget_tier=BudgetTier.MEDIUM,
            budget_cap=cap,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
        ),
    )
    tool_msgs = [m for m in stub.seen_requests[1].messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0].content)
    assert len(payload["directional_gradients"]) == 8
    assert "polyak_calibration_step" in payload
    assert "normalized_control_gradient" in payload


def test_mas_prose_worker_uses_unclamped_token_limits_and_recovers_from_max_tokens() -> None:
    env = NetFlowEnv(seed=101)
    branch = env.branches()[0]
    cap = BudgetCap(max_usd=5.0, max_solver_units=40.0)
    cfg = ArmConfig(
        arm_name=ArmName.MAS_PROSE,
        model_id="gemini-3.8-flash",
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_output_tokens=1536,
        max_thinking_tokens=640,
    )
    stub = _RecordingScriptedClient(
        [
            LLMResponse(
                call_id="p-trunc",
                model_id="gemini-3.8-flash",
                content="",
                tool_calls=(),
                thinking_text="truncated thought",
                usage=TokenUsage(200, 0, 0, 640),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="MAX_TOKENS",
            ),
            LLMResponse(
                call_id="p-rec",
                model_id="gemini-3.8-flash",
                content="Repaired unit_scale_s0.",
                tool_calls=(
                    ToolCall(
                        call_id="tc-fix",
                        name="apply_edit",
                        arguments={"updates": {"discrete.unit_scale_s0": "1.0"}},
                    ),
                    ToolCall(call_id="tc-fin", name="finish", arguments={}),
                ),
                thinking_text="",
                usage=TokenUsage(240, 0, 45, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
        ]
    )
    prop = MASProseArm()._run_worker_round(
        env=env,
        llm=stub,
        worker_ledger=_ledger(cap),
        base_state=env.initial_state(),
        branch=branch,
        round_idx=0,
        prose_brief="Inspect subnet-0.",
        config=cfg,
    )
    assert len(prop.ops) == 1
    assert len(stub.seen_requests) == 2
    assert stub.seen_requests[0].max_output_tokens == 1536
    assert stub.seen_requests[0].max_thinking_tokens == 640
    assert stub.seen_requests[1].max_thinking_tokens == 0
    assert stub.seen_requests[1].max_output_tokens == 1536 + 1024


def test_mas_typed_gate_utilizes_multi_round_budget_and_reverts_on_pareto_regression(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. End-to-end mock MEDIUM run: MAS-TypedGate no longer strands 91% of $0.25 on Round 0
    res_med, _ = execute_arm_run(
        arm_name=ArmName.MAS_TYPED_GATE,
        track="netflow",
        seed=101,
        tier=BudgetTier.MEDIUM,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=tmp_path / "typed_med",
    )
    assert res_med.corrupted_commits == 0
    assert res_med.oracle_score.invariants_passed is True
    assert res_med.oracle_score.composite_score > 40.0
    assert res_med.budget_snapshot.stranded_usd_at_stop < 0.05

    # 2. Scripted 2-round Pareto regression: MAS-TypedGate reverts to best verified clean commit
    env = NetFlowEnv(seed=105)
    gt = env.repaired_ground_truth_state()
    cap = BudgetCap(max_usd=50.0, max_solver_units=200.0)

    def _scripted_worker(**kw: Any) -> BranchProposalResult:
        branch = kw["branch"]
        bid = branch.branch_id
        ridx = kw["round_idx"]
        ops: list[PatchOp] = []
        if ridx == 0:
            for dk in branch.discrete_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_DISCRETE, key=dk, value=gt.discrete[dk]))
            for pk in branch.param_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key=pk, value=gt.params[pk]))
            for ck in branch.control_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key=ck, value=gt.controls[ck]))
        elif ridx == 1 and bid == "subnet-0":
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

    monkeypatch.setattr(mas_typed_gate_mod, "run_typed_worker_branch", _scripted_worker)
    res_rev = MASTypedGateArm().run(
        env,
        MockLLMClient(seed=105, pricing=_pricing()),
        _ledger(cap),
        ArmConfig(
            arm_name=ArmName.MAS_TYPED_GATE,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            budget_tier=BudgetTier.MEDIUM,
            budget_cap=cap,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            max_steps=8,
        ),
    )
    assert res_rev.final_state_hash == gt.state_hash()
    assert res_rev.oracle_score.composite_score == pytest.approx(100.0, abs=1e-6)
