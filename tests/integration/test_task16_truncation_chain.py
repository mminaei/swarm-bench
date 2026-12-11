"""Task 16: worker token parity, MAX_TOKENS truncation visibility/recovery, and scheduler cost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from swarmbench.arms import ArmConfig
from swarmbench.arms.mas_typed_gate import run_typed_worker_branch
from swarmbench.arms.tools import branch_qualified_keys
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger, BudgetSnapshot
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import LiveLLMClient, ReplayLLMClient
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest, LLMResponse, ToolCall
from swarmbench.scheduler import (
    BranchRoundOutcome,
    CreditScheduler,
    SensitivityEngine,
    SensitivityReport,
    SensitivityTier,
)

_SEED = 101


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap, mode: ExecutionMode = ExecutionMode.MOCK_MECHANICS) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=mode)


def _worker_setup() -> tuple[NetFlowEnv, Any, dict[str, float], str]:
    env = NetFlowEnv(seed=_SEED)
    state = env.initial_state()
    big = BudgetCap(max_usd=5.0, max_solver_units=500.0)
    report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=_SEED).compute(
        env, state, _ledger(big), agent_id="s", branch_id="global"
    )
    for branch in env.branches():
        keys = sorted(
            k
            for k in branch_qualified_keys(branch)
            if k.startswith(("params.", "controls.")) and k in report.param_gradients
        )
        if keys:
            return env, branch, dict(report.param_gradients), keys[0]
    raise AssertionError("no branch with a continuous gradient key")


def _patch_args(env: NetFlowEnv, key: str) -> dict[str, Any]:
    section, name = key.split(".", 1)
    cur = getattr(env.initial_state(), section)[name]
    return {"updates": {key: float(cur) + 0.01}}


class _RecordingStubClient(LLMClient):
    """Stub LLMClient that records every LLMRequest and returns scripted LLMResponses."""

    def __init__(
        self,
        responses: list[LLMResponse],
        *,
        trace_path: Path | None = None,
    ) -> None:
        super().__init__(trace_path=trace_path)
        self._client_kind = "stub"
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self.requests.append(request)
        self._dispatch_count += 1
        idx = len(self.requests) - 1
        if idx < len(self._responses):
            return self._responses[idx]
        return LLMResponse(
            call_id=f"stub-eof-{idx}",
            model_id=request.model_id,
            content="",
            tool_calls=(),
            thinking_text="",
            usage=TokenUsage(input_tokens_uncached=100, input_tokens_cached=0, output_tokens=1),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        )


# --------------------------------------------------------------- (i) parity


def test_typed_worker_uses_config_token_limits_without_clamp() -> None:
    env, branch, grad, key = _worker_setup()
    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    config = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_output_tokens=1536,
        max_thinking_tokens=640,
    )
    stub = _RecordingStubClient(
        [
            LLMResponse(
                call_id="parity-1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc-parity",
                        name="propose_patch",
                        arguments=_patch_args(env, key),
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 80, 40),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            )
        ]
    )

    res = run_typed_worker_branch(
        env=env,
        llm=stub,
        branch_ledger=_ledger(cap),
        branch=branch,
        base_commit="c0",
        base_state=env.initial_state(),
        round_idx=0,
        config=config,
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=grad,
    )

    assert res.patch is not None
    assert len(stub.requests) == 1
    assert stub.requests[0].max_output_tokens == 1536
    assert stub.requests[0].max_thinking_tokens == 640


# ------------------------------------ (ii) truncation visibility & recovery


def test_parse_gemini_surfaces_max_tokens_finish_reason_on_response_and_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    pricing = _pricing()
    trace_path = tmp_path / "gemini_trunc.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "responseId": "gem-max-1",
                "candidates": [{"content": {}, "finishReason": "MAX_TOKENS", "index": 0}],
                "usageMetadata": {
                    "promptTokenCount": 1206,
                    "candidatesTokenCount": 26,
                    "thoughtsTokenCount": 741,
                    "totalTokenCount": 1973,
                },
            },
        )

    client = LiveLLMClient(
        pricing=pricing,
        trace_path=trace_path,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cap = BudgetCap(max_usd=1.0, max_solver_units=10.0)
    req = LLMRequest(
        model_id="gemini-3.8-flash",
        temperature=0.0,
        system_prompt="System.",
        tool_schemas=(),
        messages=(ChatMessage(role="user", content="Emit patch."),),
        max_output_tokens=1024,
        max_thinking_tokens=512,
        agent_id="worker-subnet-0",
        branch_id="subnet-0",
    )

    resp = client.complete(req, _ledger(cap, mode=ExecutionMode.LIVE_LLM_MEASURED))
    assert resp.finish_reason == "MAX_TOKENS"
    assert resp.tool_calls == ()
    assert resp.content == ""
    assert resp.usage == TokenUsage(1206, 0, 26, 741)

    lines = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln]
    assert len(lines) == 1
    assert lines[0]["finish_reason"] == "MAX_TOKENS"
    assert lines[0]["tool_calls"] == []

    # Replay restores finish_reason identically
    replay = ReplayLLMClient(traces_path=trace_path)
    r_resp = replay.complete(req, _ledger(cap, mode=ExecutionMode.REPLAY))
    assert r_resp.finish_reason == "MAX_TOKENS"
    assert r_resp.tool_calls == ()


def test_typed_worker_recovers_from_substep0_max_tokens_with_thinking_disabled(
    tmp_path: Path,
) -> None:
    env, branch, grad, key = _worker_setup()
    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    trace_path = tmp_path / "worker_recovery.jsonl"
    config = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_output_tokens=1024,
        max_thinking_tokens=512,
    )
    stub = _RecordingStubClient(
        [
            LLMResponse(
                call_id="trunc-0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(1206, 0, 26, 741),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                raw_provider_payload={
                    "candidates": [{"content": {}, "finishReason": "MAX_TOKENS", "index": 0}]
                },
                finish_reason="MAX_TOKENS",
            ),
            LLMResponse(
                call_id="recov-1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc-recov",
                        name="propose_patch",
                        arguments=_patch_args(env, key),
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(1240, 0, 120, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
        ],
        trace_path=trace_path,
    )

    thread_messages: list[ChatMessage] = []
    res = run_typed_worker_branch(
        env=env,
        llm=stub,
        branch_ledger=_ledger(cap),
        branch=branch,
        base_commit="c0",
        base_state=env.initial_state(),
        round_idx=1,
        config=config,
        thread_messages=thread_messages,
        allow_adjoint_tool=False,
        injected_grad=grad,
    )

    assert res.patch is not None
    assert len(res.patch.ops) >= 1
    assert len(stub.requests) == 2

    req0, req1 = stub.requests
    assert req0.max_output_tokens == 1024
    assert req0.max_thinking_tokens == 512
    assert req1.max_output_tokens == 1024
    assert req1.max_thinking_tokens == 0

    # No empty assistant message poisoned thread history before recovery call
    assert not any(
        m.role == "assistant" and not m.content and not m.tool_calls for m in req1.messages
    )
    assert req1.messages[-1].role == "user"
    assert "propose_patch" in req1.messages[-1].content

    trace_records = [
        json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(trace_records) == 2
    assert trace_records[0]["finish_reason"] == "MAX_TOKENS"
    assert trace_records[0]["tool_calls"] == []
    assert trace_records[1]["finish_reason"] == "STOP"
    assert trace_records[1]["tool_calls"][0]["name"] == "propose_patch"


def test_typed_worker_double_empty_recovery_ends_cleanly_with_no_patch() -> None:
    env, branch, grad, _ = _worker_setup()
    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    config = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_output_tokens=1024,
        max_thinking_tokens=512,
    )
    stub = _RecordingStubClient(
        [
            LLMResponse(
                call_id="trunc-0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(1200, 0, 26, 740),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="MAX_TOKENS",
            ),
            LLMResponse(
                call_id="empty-1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(1230, 0, 1, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
        ]
    )

    res = run_typed_worker_branch(
        env=env,
        llm=stub,
        branch_ledger=_ledger(cap),
        branch=branch,
        base_commit="c0",
        base_state=env.initial_state(),
        round_idx=1,
        config=config,
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=grad,
    )

    assert len(stub.requests) == 2
    assert stub.requests[1].max_thinking_tokens == 0
    assert res.patch is None


# ---------------------------------------------- (iii) scheduler accounting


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


def test_repeated_no_patch_turns_do_not_lower_avg_cost_or_raise_share_with_prior_history() -> None:
    bids = ("b0", "b1")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"b0": 5.0, "b1": 5.0})
    inv = {"b0": 0.5, "b1": 0.5}
    scheduler.update_signals(sens, inv)

    # Round 0: both branches produce patches spending 2.0 SU at MergeGate
    scheduler.record_round_outcomes(
        (
            BranchRoundOutcome("b0", 0.05, True, 0.01, 2.0),
            BranchRoundOutcome("b1", 0.05, True, 0.01, 2.0),
        )
    )
    alloc_base = scheduler.allocate_round(1, _make_snapshot())
    shares_base = {g.branch_id: g.share for g in alloc_base.grants}
    assert scheduler.branch_avg_cost("b0") == pytest.approx(2.0)
    assert shares_base["b0"] == pytest.approx(0.5)

    # Rounds 1..3: b0 produces repeated no-patch turns (0.0 SU) while b1 produces 2.0 SU patches
    prev_cost = scheduler.branch_avg_cost("b0")
    prev_share = shares_base["b0"]
    for r in range(1, 4):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome("b0", 0.0, True, 0.004, 0.0),
                BranchRoundOutcome("b1", 0.05, True, 0.01, 2.0),
            )
        )
        alloc = scheduler.allocate_round(r + 1, _make_snapshot())
        shares = {g.branch_id: g.share for g in alloc.grants}
        curr_cost = scheduler.branch_avg_cost("b0")
        assert curr_cost >= prev_cost
        assert curr_cost == pytest.approx(2.0)
        assert shares["b0"] <= prev_share + 1e-12
        assert shares["b0"] <= shares["b1"] + 1e-12
        prev_cost = curr_cost
        prev_share = shares["b0"]

    # An extra solo no-patch turn on b0 leaves avg_cost unchanged and strictly lowers its share
    scheduler.record_round_outcomes((BranchRoundOutcome("b0", 0.0, True, 0.004, 0.0),))
    alloc_after_solo = scheduler.allocate_round(5, _make_snapshot())
    shares_solo = {g.branch_id: g.share for g in alloc_after_solo.grants}
    assert scheduler.branch_avg_cost("b0") == pytest.approx(2.0)
    assert shares_solo["b0"] < shares_solo["b1"]


def test_repeated_no_patch_turns_without_prior_patches_do_not_boost_funding_share() -> None:
    bids = ("b0", "b1")
    scheduler = CreditScheduler(bids)
    sens = _make_sens({"b0": 5.0, "b1": 5.0})
    inv = {"b0": 0.5, "b1": 0.5}
    scheduler.update_signals(sens, inv)

    alloc0 = scheduler.allocate_round(0, _make_snapshot())
    shares0 = {g.branch_id: g.share for g in alloc0.grants}
    assert shares0["b0"] == pytest.approx(0.5)

    prev_cost = scheduler.branch_avg_cost("b0")
    for r in range(3):
        scheduler.record_round_outcomes(
            (
                BranchRoundOutcome("b0", 0.0, True, 0.004, 0.0),
                BranchRoundOutcome("b1", 0.05, True, 0.01, 2.0),
            )
        )
        alloc = scheduler.allocate_round(r + 1, _make_snapshot())
        shares = {g.branch_id: g.share for g in alloc.grants}
        curr_cost = scheduler.branch_avg_cost("b0")
        assert curr_cost >= prev_cost
        assert curr_cost >= 2.0
        assert shares["b0"] <= shares0["b0"] + 1e-12
        assert shares["b0"] <= shares["b1"] + 1e-12
        prev_cost = curr_cost
