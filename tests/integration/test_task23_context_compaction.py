"""Task 23: shared context compaction under fail-closed reservation + stranded-budget visibility."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from benchmarks.gates.runner import execute_arm_run

from swarmbench.arms import (
    COMPACTION_KEEP_LAST_TOOL_OUTPUTS,
    COMPACTION_TRIGGER_TOKENS,
    ArmConfig,
    SASArm,
    compact_thread,
    should_compact,
)
from swarmbench.arms import context as arm_context
from swarmbench.arms.mas_typed_gate import run_typed_worker_branch
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger import BudgetExhaustedError, BudgetLedger, LLMRefusalRecord, TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient, ReplayMismatchError
from swarmbench.llm.models import ChatMessage, ToolCall

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap, mode: ExecutionMode = ExecutionMode.MOCK_MECHANICS) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=mode)


def test_compact_thread_preserves_structure_signatures_and_keeps_last_two_tool_outputs() -> None:
    assert COMPACTION_TRIGGER_TOKENS == 32_000
    assert COMPACTION_KEEP_LAST_TOOL_OUTPUTS == 2

    init_user = ChatMessage(role="user", content='{"init": true, "state_hash": "h0"}')
    tc1 = ToolCall(
        call_id="call-1",
        name="run_forward",
        arguments={},
        thought_signature="sig-alpha-001",
    )
    asst1 = ChatMessage(role="assistant", content="step 1", tool_calls=(tc1,))
    tool1 = ChatMessage(
        role="tool",
        name="run_forward",
        tool_call_id="call-1",
        content=json.dumps({"state_hash": "hash-1", "heavy": "x" * 500}),
    )

    tc2 = ToolCall(
        call_id="call-2",
        name="propose_patch",
        arguments={"updates": {"controls.pump_0": 0.5}},
        thought_signature="sig-beta-002",
    )
    asst2 = ChatMessage(role="assistant", content="", tool_calls=(tc2,))
    tool2 = ChatMessage(
        role="tool",
        name="propose_patch",
        tool_call_id="call-2",
        content=json.dumps({"queued_patch_id": "p-1", "num_ops": 1}),
    )

    tc3 = ToolCall(
        call_id="call-3",
        name="run_adjoint",
        arguments={},
        thought_signature="sig-gamma-003",
    )
    asst3 = ChatMessage(role="assistant", content="step 3", tool_calls=(tc3,))
    tool3_raw = json.dumps({"latest_forward": {"state_hash": "hash-3"}, "big": "y" * 500})
    tool3 = ChatMessage(
        role="tool",
        name="run_adjoint",
        tool_call_id="call-3",
        content=tool3_raw,
    )

    tc4 = ToolCall(call_id="call-4", name="read_state", arguments={})
    asst4 = ChatMessage(role="assistant", content="step 4", tool_calls=(tc4,))
    tool4_raw = json.dumps({"state_hash": "hash-4", "state": {"params": {"g_00": 1.0}}})
    tool4 = ChatMessage(
        role="tool",
        name="read_state",
        tool_call_id="call-4",
        content=tool4_raw,
    )

    history = [init_user, asst1, tool1, asst2, tool2, asst3, tool3, asst4, tool4]
    compacted = compact_thread(history)

    assert len(compacted) == len(history)
    assert [m.role for m in compacted] == [m.role for m in history]
    assert [m.tool_call_id for m in compacted] == [m.tool_call_id for m in history]

    # Initial user payload and all assistant messages (including thought_signature) preserved
    assert compacted[0] == init_user
    assert compacted[1] == asst1
    assert compacted[1].tool_calls[0].thought_signature == "sig-alpha-001"
    assert compacted[3] == asst2
    assert compacted[3].tool_calls[0].thought_signature == "sig-beta-002"
    assert compacted[5] == asst3
    assert compacted[5].tool_calls[0].thought_signature == "sig-gamma-003"
    assert compacted[7] == asst4

    # Older tool messages elided to compact stubs (with state_hash only when present)
    assert json.loads(compacted[2].content) == {
        "elided": True,
        "state_hash": "hash-1",
        "tool": "run_forward",
    }
    assert json.loads(compacted[4].content) == {
        "elided": True,
        "tool": "propose_patch",
    }

    # Latest 2 tool outputs kept verbatim
    assert compacted[6].content == tool3_raw
    assert compacted[8].content == tool4_raw

    # Idempotent on re-compaction
    assert compact_thread(compacted) == compacted

    # Trigger boundary check
    assert should_compact(("tok",) * COMPACTION_TRIGGER_TOKENS) is False
    assert should_compact(("tok",) * (COMPACTION_TRIGGER_TOKENS + 1)) is True


def test_sas_and_typed_worker_invoke_identical_compaction_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    should_calls: list[tuple[Any, int]] = []
    compact_calls: list[tuple[Any, int]] = []
    orig_compact = arm_context.compact_thread

    def spy_should(prefix_tokens: Sequence[str]) -> bool:
        should_calls.append((spy_should, len(prefix_tokens)))
        return True

    def spy_compact(
        messages: Sequence[ChatMessage],
        *,
        keep_last_tool_outputs: int = COMPACTION_KEEP_LAST_TOOL_OUTPUTS,
    ) -> list[ChatMessage]:
        compact_calls.append((spy_compact, len(messages)))
        return orig_compact(messages, keep_last_tool_outputs=keep_last_tool_outputs)

    monkeypatch.setattr(arm_context, "should_compact", spy_should)
    monkeypatch.setattr(arm_context, "compact_thread", spy_compact)

    env = NetFlowEnv(seed=101)
    cap = BudgetCap(max_usd=1.0, max_solver_units=30.0)
    sas_cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=4,
    )
    sas_res = SASArm().run(env, MockLLMClient(seed=101, pricing=_pricing()), _ledger(cap), sas_cfg)
    sas_should_n = len(should_calls)
    sas_compact_n = len(compact_calls)
    assert sas_should_n >= 4
    assert sas_compact_n >= 4
    assert sas_res.compactions >= 1

    # Now drive run_typed_worker_branch across 4 rounds on a shared thread history
    branch = env.branches()[0]
    worker_thread: list[ChatMessage] = []
    worker_compactions = 0
    worker_cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    worker_llm = MockLLMClient(seed=101, pricing=_pricing())
    for r_idx in range(4):
        prop = run_typed_worker_branch(
            env=env,
            llm=worker_llm,
            branch_ledger=_ledger(cap),
            branch=branch,
            base_commit=f"c{r_idx}",
            base_state=env.initial_state(),
            round_idx=r_idx,
            config=worker_cfg,
            thread_messages=worker_thread,
            allow_adjoint_tool=True,
        )
        worker_compactions += prop.compactions

    assert len(should_calls) > sas_should_n
    assert len(compact_calls) > sas_compact_n
    assert worker_compactions >= 1
    assert all(fn is spy_should for fn, _ in should_calls)
    assert all(fn is spy_compact for fn, _ in compact_calls)


def test_mock_sas_at_high_makes_more_calls_with_compaction_and_zero_overdraft(
    tmp_path: Path,
) -> None:
    res_off, _ = execute_arm_run(
        arm_name=ArmName.SAS,
        track="netflow",
        seed=101,
        tier=BudgetTier.HIGH,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=tmp_path / "sas_high_no_compact",
        compact_context=False,
    )
    res_on, _ = execute_arm_run(
        arm_name=ArmName.SAS,
        track="netflow",
        seed=101,
        tier=BudgetTier.HIGH,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        run_dir=tmp_path / "sas_high_compact",
        compact_context=True,
    )

    assert res_off.compactions == 0
    assert res_on.compactions > 0
    assert res_on.llm_dispatch_count > res_off.llm_dispatch_count
    for res in (res_off, res_on):
        snap = res.budget_snapshot
        assert not snap.overdraft_detected
        assert snap.spent_usd <= snap.max_usd
        assert snap.spent_solver_units <= snap.max_solver_units


def test_budget_ledger_records_refusal_and_stranded_budget_at_stop() -> None:
    cap = BudgetCap(max_usd=0.05, max_solver_units=20.0)
    ledger = _ledger(cap)
    assert ledger.snapshot().last_refusal is None
    assert ledger.snapshot().stranded_usd_at_stop == 0.0
    assert ledger.snapshot().stranded_su_at_stop == 0.0

    # Settle one small call spending $0.015 (2000 uncached @ $2.50/1M + 1000 out @ $10/1M)
    r1 = ledger.reserve_llm(
        model_id=DEFAULT_MOCK_MODEL_ID,
        max_input_tokens_uncached=2_000,
        max_output_tokens=1_000,
        agent_id="sas-agent",
        branch_id="main",
        role="sas",
    )
    ledger.settle_llm(r1, TokenUsage(2_000, 0, 1_000, 0), latency_s=0.1, call_id="c-1")
    snap_mid = ledger.snapshot()
    assert snap_mid.remaining_usd == pytest.approx(0.035)
    assert snap_mid.stranded_usd_at_stop == 0.0

    # Refuse a call requesting $0.060 (> $0.035 remaining)
    with pytest.raises(BudgetExhaustedError):
        ledger.reserve_llm(
            model_id=DEFAULT_MOCK_MODEL_ID,
            max_input_tokens_uncached=20_000,
            max_output_tokens=1_000,
            agent_id="sas-agent",
            branch_id="main",
            role="sas",
        )

    snap_stop = ledger.snapshot()
    assert not snap_stop.overdraft_detected
    assert snap_stop.spent_usd <= cap.max_usd
    assert isinstance(snap_stop.last_refusal, LLMRefusalRecord)
    assert snap_stop.last_refusal.agent_id == "sas-agent"
    assert snap_stop.last_refusal.branch_id == "main"
    assert snap_stop.last_refusal.requested_usd == pytest.approx(0.060)
    assert snap_stop.last_refusal.available_usd == pytest.approx(0.035)
    assert snap_stop.stranded_usd_at_stop == pytest.approx(snap_stop.remaining_usd)
    assert snap_stop.stranded_su_at_stop == pytest.approx(snap_stop.remaining_solver_units)


def test_t21_replay_with_compaction_matches_mas_guided_and_diverges_on_sas(
    tmp_path: Path,
) -> None:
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

    for seed in cfg_t21["seeds"]:
        # MAS-Guided-T1 worker threads never crossed 32k tokens in t21 -> exact replay match
        mas_trace = t21_dir / f"s{seed}" / ArmName.MAS_GUIDED_T1.value / "traces.jsonl"
        expected_mas = summary["per_seed"][str(seed)][ArmName.MAS_GUIDED_T1.value]
        mas_res, _ = execute_arm_run(
            arm_name=ArmName.MAS_GUIDED_T1,
            track=track,
            seed=int(seed),
            tier=tier,
            execution_mode=ExecutionMode.REPLAY,
            model_id=model_id,
            temperature=temperature,
            run_dir=tmp_path / f"mas_s{seed}",
            replay_traces_path=mas_trace,
            compact_context=True,
        )
        assert mas_res.compactions == 0
        assert mas_res.final_state_hash == expected_mas["final_state_hash"]
        assert mas_res.oracle_score.composite_score == pytest.approx(
            expected_mas["composite_score"], abs=1e-12
        )

        # SAS threads exceeded 32k tokens on all 5 seeds in t21 -> expected ReplayMismatchError
        sas_trace = t21_dir / f"s{seed}" / ArmName.SAS.value / "traces.jsonl"
        with pytest.raises(ReplayMismatchError):
            execute_arm_run(
                arm_name=ArmName.SAS,
                track=track,
                seed=int(seed),
                tier=tier,
                execution_mode=ExecutionMode.REPLAY,
                model_id=model_id,
                temperature=temperature,
                run_dir=tmp_path / f"sas_s{seed}",
                replay_traces_path=sas_trace,
                compact_context=True,
            )
