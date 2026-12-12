"""Task 22: uniform budget-driven stopping, shared turn recovery, and stop_reason reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest
from benchmarks.gates.runner import execute_arm_run

from swarmbench.arms import (
    ArmConfig,
    MASGuidedArm,
    MASProseArm,
    MASTypedGateArm,
    SASArm,
    StopReason,
)
from swarmbench.arms.turns import (
    GEMINI3_RECOVERY_THINKING_HEADROOM,
    NO_PROGRESS_PLATEAU_ROUNDS,
    is_empty_or_truncated,
    recovery_request,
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
from swarmbench.llm import MockLLMClient, ReplayMismatchError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.scheduler import SensitivityTier, Tier2Method

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_STOP_REASONS: frozenset[str] = frozenset(get_args(StopReason))


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap, mode: ExecutionMode = ExecutionMode.MOCK_MECHANICS) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=mode)


class _RecordingScriptedClient(LLMClient):
    """Deterministic scripted LLMClient that records every dispatched LLMRequest."""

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
        if self._idx < len(self._responses):
            resp = self._responses[self._idx]
            self._idx += 1
            return resp
        return self._responses[-1]


class _NoProgressScriptedClient(LLMClient):
    """Scripted LLMClient that produces zero approved/committed writes on every round."""

    def __init__(self, *, model_id: str = DEFAULT_MOCK_MODEL_ID) -> None:
        super().__init__()
        self._client_kind = "stub"
        self._model_id = model_id
        self.seen_requests: list[LLMRequest] = []

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self._dispatch_count += 1
        self.seen_requests.append(request)
        if request.role == "orchestrator":
            return LLMResponse(
                call_id=f"orch-{self._dispatch_count}",
                model_id=self._model_id,
                content="Check branch state and report.",
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(120, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            )
        if request.role == "judge":
            return LLMResponse(
                call_id=f"judge-{self._dispatch_count}",
                model_id=self._model_id,
                content='{"approved": false, "rationale": "No change proposed."}',
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(120, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            )
        return LLMResponse(
            call_id=f"worker-{self._dispatch_count}",
            model_id=self._model_id,
            content="",
            tool_calls=(
                ToolCall(call_id=f"tc-{self._dispatch_count}", name="finish", arguments={}),
            ),
            thinking_text="",
            usage=TokenUsage(150, 0, 20, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        )


def test_sas_budget_driven_exceeds_legacy_40_step_cap() -> None:
    env = NetFlowEnv(seed=101)
    cap = BudgetCap(max_usd=5.0, max_solver_units=300.0)
    ledger = _ledger(cap)
    llm = MockLLMClient(seed=101, pricing=_pricing())
    cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.HIGH,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    assert cfg.max_steps is None
    assert cfg.max_llm_calls == 400

    res = SASArm().run(env, llm, ledger, cfg)
    assert res.llm_dispatch_count > 40
    assert res.stop_reason in {"finish", "budget_spent", "reservation_refused", "no_progress"}
    assert not res.budget_snapshot.overdraft_detected
    assert res.budget_snapshot.spent_usd <= cap.max_usd
    assert res.budget_snapshot.spent_solver_units <= cap.max_solver_units


def test_mas_prose_and_typed_gate_exceed_legacy_10_round_cap(tmp_path: Path) -> None:
    # MAS-Prose under a generous cap exceeds 10 rounds (counted via orchestrator calls).
    prose_dir = tmp_path / "prose"
    prose_cap = BudgetCap(max_usd=5.0, max_solver_units=300.0)
    prose_res, _ = execute_arm_run(
        arm_name=ArmName.MAS_PROSE,
        track="netflow",
        seed=101,
        tier=BudgetTier.HIGH,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=prose_dir,
        budget_cap=prose_cap,
    )
    orch_calls = [
        json.loads(line)
        for line in (prose_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["role"] == "orchestrator"
    ]
    assert len(orch_calls) > 10
    assert prose_res.stop_reason in {"budget_spent", "reservation_refused", "no_progress"}
    assert not prose_res.budget_snapshot.overdraft_detected
    assert prose_res.budget_snapshot.spent_usd <= prose_cap.max_usd
    assert prose_res.budget_snapshot.spent_solver_units <= prose_cap.max_solver_units

    # MAS-TypedGate under a generous cap exceeds 10 rounds (4 branches -> > 10 distinct rounds).
    typed_dir = tmp_path / "typed"
    typed_cap = BudgetCap(max_usd=25.0, max_solver_units=500.0)
    typed_res, _ = execute_arm_run(
        arm_name=ArmName.MAS_TYPED_GATE,
        track="netflow",
        seed=101,
        tier=BudgetTier.HIGH,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=typed_dir,
        budget_cap=typed_cap,
    )
    typed_worker_calls = [
        json.loads(line)
        for line in (typed_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["role"] == "worker"
    ]
    # At most 2 calls/branch/round across 4 branches -> > 80 calls guarantees > 10 rounds.
    assert len(typed_worker_calls) > 80
    assert typed_res.stop_reason in {"budget_spent", "reservation_refused", "no_progress"}
    assert not typed_res.budget_snapshot.overdraft_detected
    assert typed_res.budget_snapshot.spent_usd <= typed_cap.max_usd
    assert typed_res.budget_snapshot.spent_solver_units <= typed_cap.max_solver_units


def test_mas_prose_and_typed_gate_stop_after_two_no_progress_rounds() -> None:
    cap = BudgetCap(max_usd=5.0, max_solver_units=100.0)

    prose_client = _NoProgressScriptedClient()
    prose_cfg = ArmConfig(
        arm_name=ArmName.MAS_PROSE,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.HIGH,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    prose_res = MASProseArm().run(NetFlowEnv(seed=101), prose_client, _ledger(cap), prose_cfg)
    assert prose_res.status == "COMPLETED"
    assert prose_res.stop_reason == "no_progress"
    orch_rounds = [r for r in prose_client.seen_requests if r.role == "orchestrator"]
    assert len(orch_rounds) == NO_PROGRESS_PLATEAU_ROUNDS

    typed_client = _NoProgressScriptedClient()
    typed_cfg = ArmConfig(
        arm_name=ArmName.MAS_TYPED_GATE,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.HIGH,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    typed_res = MASTypedGateArm().run(NetFlowEnv(seed=101), typed_client, _ledger(cap), typed_cfg)
    assert typed_res.status == "COMPLETED"
    assert typed_res.stop_reason == "no_progress"
    assert len(typed_client.seen_requests) == NO_PROGRESS_PLATEAU_ROUNDS * 4


@pytest.mark.parametrize(
    "arm_name",
    [
        ArmName.SAS,
        ArmName.MAS_PROSE,
        ArmName.MAS_TYPED_GATE,
        ArmName.MAS_GUIDED_T1,
        ArmName.MAS_GUIDED_T2,
    ],
)
def test_uniform_max_llm_calls_backstop_bounds_all_five_arms(
    arm_name: ArmName, tmp_path: Path
) -> None:
    max_calls = 3
    res, _ = execute_arm_run(
        arm_name=arm_name,
        track="netflow",
        seed=101,
        tier=BudgetTier.MEDIUM,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=tmp_path / arm_name.value,
        max_steps=None,
        max_llm_calls=max_calls,
    )
    assert res.llm_dispatch_count <= max_calls
    assert res.stop_reason == "backstop"
    assert res.status == "COMPLETED"
    assert not res.budget_snapshot.overdraft_detected
    assert res.budget_snapshot.spent_usd <= res.budget_snapshot.max_usd
    assert res.budget_snapshot.spent_solver_units <= res.budget_snapshot.max_solver_units


def test_sas_truncation_recovery_and_genuine_stop() -> None:
    # (a) Scripted MAX_TOKENS empty response on a verified state triggers exactly one
    # recovery call (max_thinking_tokens=0, Gemini-3 headroom, no empty assistant turn)
    # and continues execution.
    model_id = "gemini-3.8-flash"
    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    env = NetFlowEnv(seed=102)
    cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=model_id,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    responses = [
        LLMResponse(
            call_id="sas-0",
            model_id=model_id,
            content="",
            tool_calls=(
                ToolCall(
                    call_id="c0",
                    name="apply_edit",
                    arguments={
                        "updates": {
                            "discrete.unit_scale_s0": "1.0",
                            "discrete.check_valve_s3": 1,
                            "discrete.legacy_alias_lock_s1": False,
                        }
                    },
                ),
            ),
            thinking_text="",
            usage=TokenUsage(200, 0, 50, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        LLMResponse(
            call_id="sas-1",
            model_id=model_id,
            content="",
            tool_calls=(ToolCall(call_id="c1", name="run_adjoint", arguments={}),),
            thinking_text="",
            usage=TokenUsage(200, 0, 20, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        # Truncated empty turn on a verified state — must NOT terminate SAS.
        LLMResponse(
            call_id="sas-2-trunc",
            model_id=model_id,
            content="",
            tool_calls=(),
            thinking_text="long thought...",
            usage=TokenUsage(250, 0, 0, 1024),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="MAX_TOKENS",
        ),
        # Recovery response issues a real edit and continues.
        LLMResponse(
            call_id="sas-2-rec",
            model_id=model_id,
            content="",
            tool_calls=(
                ToolCall(
                    call_id="c2",
                    name="apply_edit",
                    arguments={"updates": {"controls.valve_0": 0.85}},
                ),
            ),
            thinking_text="",
            usage=TokenUsage(260, 0, 40, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        LLMResponse(
            call_id="sas-3-verify",
            model_id=model_id,
            content="",
            tool_calls=(ToolCall(call_id="c3", name="run_forward", arguments={}),),
            thinking_text="",
            usage=TokenUsage(280, 0, 20, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        LLMResponse(
            call_id="sas-4-finish",
            model_id=model_id,
            content="",
            tool_calls=(ToolCall(call_id="c4", name="finish", arguments={}),),
            thinking_text="",
            usage=TokenUsage(300, 0, 15, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
    ]
    assert is_empty_or_truncated(responses[2]) is True
    stub = _RecordingScriptedClient(responses)
    res = SASArm().run(env, stub, _ledger(cap), cfg)

    assert res.status == "COMPLETED"
    assert res.stop_reason == "finish"
    assert res.final_state.controls["valve_0"] == pytest.approx(0.85)
    recovery_reqs = [r for r in stub.seen_requests if r.max_thinking_tokens == 0]
    assert len(recovery_reqs) == 1
    rec_req = recovery_reqs[0]
    assert rec_req.max_output_tokens == cfg.max_output_tokens + GEMINI3_RECOVERY_THINKING_HEADROOM
    assert rec_req.messages[-1].role == "user"
    assert "no tool call" in rec_req.messages[-1].content.lower()
    # No empty assistant turn was appended between the preceding tool response and the nudge.
    assert rec_req.messages[-2].role == "tool"

    # Non-Gemini-3 models get zero headroom from recovery_request.
    non_g3 = recovery_request(stub.seen_requests[0], DEFAULT_MOCK_MODEL_ID)
    assert non_g3.max_thinking_tokens == 0
    assert non_g3.max_output_tokens == stub.seen_requests[0].max_output_tokens

    # (b) A genuine non-empty no-tool STOP response on a verified state ends the run
    # with zero recovery calls and stop_reason="finish".
    genuine_stop_stub = _RecordingScriptedClient(
        [
            responses[0],
            responses[1],
            LLMResponse(
                call_id="sas-genuine-stop",
                model_id=model_id,
                content="All defects repaired and verified; stopping.",
                tool_calls=(),
                thinking_text="",
                usage=TokenUsage(250, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            ),
        ]
    )
    res_stop = SASArm().run(NetFlowEnv(seed=102), genuine_stop_stub, _ledger(cap), cfg)
    assert res_stop.status == "COMPLETED"
    assert res_stop.stop_reason == "finish"
    assert [r for r in genuine_stop_stub.seen_requests if r.max_thinking_tokens == 0] == []
    assert len(genuine_stop_stub.seen_requests) == 3

    # (c) Two consecutive MAX_TOKENS empty responses on a verified state trigger only one
    # recovery call and terminate with stop_reason="no_progress" (never "finish").
    double_trunc_stub = _RecordingScriptedClient(
        [responses[0], responses[1], responses[2], responses[2]]
    )
    res_double = SASArm().run(NetFlowEnv(seed=102), double_trunc_stub, _ledger(cap), cfg)
    assert res_double.status == "COMPLETED"
    assert res_double.stop_reason == "no_progress"
    assert len([r for r in double_trunc_stub.seen_requests if r.max_thinking_tokens == 0]) == 1
    assert len(double_trunc_stub.seen_requests) == 4


def test_stop_reason_populated_and_persisted_across_all_five_arms(tmp_path: Path) -> None:
    for arm_name in (
        ArmName.SAS,
        ArmName.MAS_PROSE,
        ArmName.MAS_TYPED_GATE,
        ArmName.MAS_GUIDED_T1,
        ArmName.MAS_GUIDED_T2,
    ):
        run_dir = tmp_path / arm_name.value
        res, _ = execute_arm_run(
            arm_name=arm_name,
            track="netflow",
            seed=101,
            tier=BudgetTier.LOW,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            run_dir=run_dir,
        )
        assert res.stop_reason in VALID_STOP_REASONS
        cfg_json = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg_json["max_steps"] is None
        assert cfg_json["max_llm_calls"] == 400
        assert cfg_json["status"] == res.status
        assert cfg_json["stop_reason"] == res.stop_reason

    # Sanity check direct MASGuidedArm(T2) invocation also populates stop_reason.
    cap = BudgetCap(max_usd=0.08, max_solver_units=24.0)
    t2_cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T2,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.LOW,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    t2_res = MASGuidedArm(
        sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
    ).run(
        NetFlowEnv(seed=101, exact_adjoint_enabled=False),
        MockLLMClient(seed=101, pricing=_pricing()),
        _ledger(cap),
        t2_cfg,
    )
    assert t2_res.stop_reason in VALID_STOP_REASONS


def test_live_5seed_t21_zero_dollar_replay_exact_parity(tmp_path: Path) -> None:
    t21_dir = REPO_ROOT / "runs" / "live_5seed_t21"
    summary_path = t21_dir / "summary.json"
    if not summary_path.is_file():
        pytest.skip("runs/live_5seed_t21 traces not present in workspace")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg_t21 = summary["config"]
    model_id = str(cfg_t21["model_id"])
    tier = BudgetTier(str(cfg_t21["tier"]))
    track = str(cfg_t21["track"])
    temperature = float(cfg_t21["temperature"])

    replayed = 0
    for seed in cfg_t21["seeds"]:
        for arm_str in cfg_t21["arms"]:
            arm = ArmName(arm_str)
            trace_path = t21_dir / f"s{seed}" / arm.value / "traces.jsonl"
            assert trace_path.is_file(), f"Missing trace file: {trace_path}"
            expected = summary["per_seed"][str(seed)][arm.value]

            if arm == ArmName.SAS:
                # Task 26 aligned SAS_SYSTEM_PROMPT with typed-worker discrete references,
                # changing Turn-0 request_canonical_hash relative to pre-Task-26 t21 SAS traces.
                with pytest.raises(ReplayMismatchError):
                    execute_arm_run(
                        arm_name=arm,
                        track=track,
                        seed=int(seed),
                        tier=tier,
                        execution_mode=ExecutionMode.REPLAY,
                        model_id=model_id,
                        temperature=temperature,
                        run_dir=tmp_path / f"s{seed}_{arm.value}",
                        replay_traces_path=trace_path,
                        max_steps=None,
                        compact_context=False,
                    )
                replayed += 1
                continue

            res, _ = execute_arm_run(
                arm_name=arm,
                track=track,
                seed=int(seed),
                tier=tier,
                execution_mode=ExecutionMode.REPLAY,
                model_id=model_id,
                temperature=temperature,
                run_dir=tmp_path / f"s{seed}_{arm.value}",
                replay_traces_path=trace_path,
                max_steps=None,
                compact_context=False,
            )
            assert res.budget_snapshot.real_api_spend_usd == 0.0
            assert res.final_state_hash == expected["final_state_hash"]
            assert res.oracle_score.composite_score == pytest.approx(
                expected["composite_score"], abs=1e-12
            )
            assert res.budget_snapshot.spent_usd == pytest.approx(expected["spent_usd"], abs=1e-12)
            assert res.status == expected["status"]
            assert res.stop_reason in VALID_STOP_REASONS
            replayed += 1

    assert replayed == 10
