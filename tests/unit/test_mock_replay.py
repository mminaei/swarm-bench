from __future__ import annotations

from pathlib import Path

import pytest

from swarmbench.config import DEFAULT_MOCK_MODEL_ID, DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import (
    ChatMessage,
    LLMRequest,
    MockLLMClient,
    ReplayLLMClient,
    ReplayMismatchError,
)


def _run_scripted_5_turns(
    trace_path: Path, *, seed: int = 101
) -> tuple[list[tuple[str, int, float]], float]:
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    client = MockLLMClient(seed=seed, pricing=pricing, trace_path=trace_path)
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=50.0),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    history: list[ChatMessage] = []
    outputs: list[tuple[str, int, float]] = []
    sys_p = " ".join(f"invariant_{i}" for i in range(400))

    for turn in range(5):
        history.append(ChatMessage(role="user", content=f"Turn {turn}: evaluate calibration step."))
        req = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt=sys_p,
            tool_schemas=(),
            messages=tuple(history),
            max_output_tokens=192,
            max_thinking_tokens=64,
            thread_id="replay-thread",
        )
        resp = client.complete(req, ledger)
        history.append(ChatMessage(role="assistant", content=resp.content))
        outputs.append((resp.content, resp.usage.total_tokens, resp.usd_cost))

    return outputs, ledger.snapshot().spent_usd


def test_mock_execution_bit_for_bit_reproducible_and_replays_cleanly(tmp_path: Path) -> None:
    trace_a = tmp_path / "run_a" / "traces.jsonl"
    trace_b = tmp_path / "run_b" / "traces.jsonl"

    out_a, spent_a = _run_scripted_5_turns(trace_a, seed=101)
    out_b, spent_b = _run_scripted_5_turns(trace_b, seed=101)

    assert out_a == out_b
    assert spent_a == pytest.approx(spent_b, abs=0.0)

    # Now replay trace_a at $0 real API spend
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    replay_client = ReplayLLMClient(traces_path=trace_a)
    replay_ledger = BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=50.0),
        pricing=pricing,
        execution_mode=ExecutionMode.REPLAY,
    )
    history: list[ChatMessage] = []
    sys_p = " ".join(f"invariant_{i}" for i in range(400))

    for turn in range(5):
        history.append(ChatMessage(role="user", content=f"Turn {turn}: evaluate calibration step."))
        req = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt=sys_p,
            tool_schemas=(),
            messages=tuple(history),
            max_output_tokens=192,
            max_thinking_tokens=64,
            thread_id="replay-thread",
        )
        resp = replay_client.complete(req, replay_ledger)
        history.append(ChatMessage(role="assistant", content=resp.content))
        assert resp.content == out_a[turn][0]
        assert resp.usage.total_tokens == out_a[turn][1]
        assert resp.usd_cost == pytest.approx(out_a[turn][2], abs=0.0)

    snap = replay_ledger.snapshot()
    assert snap.spent_usd == pytest.approx(spent_a, abs=0.0)
    assert snap.real_api_spend_usd == 0.0


def test_replay_raises_on_prompt_divergence(tmp_path: Path) -> None:
    trace_path = tmp_path / "traces.jsonl"
    out_a, _ = _run_scripted_5_turns(trace_path, seed=101)

    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    replay_client = ReplayLLMClient(traces_path=trace_path)
    replay_ledger = BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=50.0),
        pricing=pricing,
        execution_mode=ExecutionMode.REPLAY,
    )
    history: list[ChatMessage] = []
    sys_p = " ".join(f"invariant_{i}" for i in range(400))

    for turn in range(2):
        history.append(ChatMessage(role="user", content=f"Turn {turn}: evaluate calibration step."))
        req = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt=sys_p,
            tool_schemas=(),
            messages=tuple(history),
            max_output_tokens=192,
            max_thinking_tokens=64,
            thread_id="replay-thread",
        )
        resp = replay_client.complete(req, replay_ledger)
        history.append(ChatMessage(role="assistant", content=resp.content))
        assert resp.content == out_a[turn][0]

    # Modify turn 2 prompt by 1 character -> ReplayMismatchError immediately
    history.append(ChatMessage(role="user", content="Turn 2: evaluate calibration step!"))
    bad_req = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt=sys_p,
        tool_schemas=(),
        messages=tuple(history),
        max_output_tokens=192,
        max_thinking_tokens=64,
        thread_id="replay-thread",
    )
    with pytest.raises(ReplayMismatchError):
        replay_client.complete(bad_req, replay_ledger)


def test_replay_live_trace_handles_post_eof_budget_exhaustion_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from swarmbench.ledger.models import BudgetExhaustedError
    from swarmbench.llm import LiveLLMClient

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    trace_path = tmp_path / "live_traces.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={
                "responseId": "gem-r1",
                "candidates": [{"content": {"parts": [{"text": "Turn complete."}]}}],
                "usageMetadata": {
                    "promptTokenCount": 400,
                    "cachedContentTokenCount": 0,
                    "candidatesTokenCount": 50,
                    "thoughtsTokenCount": None,
                },
            },
        )

    # Cap large enough for 1 live turn (~$0.0005 actual, 1.2x+32 reserve), exhausted before turn 2
    cap = BudgetCap(max_usd=0.0030, max_solver_units=10.0)
    live_client = LiveLLMClient(
        pricing=pricing,
        trace_path=trace_path,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    live_ledger = BudgetLedger(
        cap=cap, pricing=pricing, execution_mode=ExecutionMode.LIVE_LLM_MEASURED
    )
    long_msg = " ".join(f"param_{i}" for i in range(300))
    req1 = LLMRequest(
        model_id="gemini-3.8-flash",
        temperature=0.0,
        system_prompt="System prompt.",
        tool_schemas=(),
        messages=(ChatMessage(role="user", content=long_msg),),
        max_output_tokens=256,
        agent_id="worker-subnet-0",
    )
    resp1 = live_client.complete(req1, live_ledger)

    # Turn 2 has larger prompt whose 1.20x + 32 live reserve exceeds remaining_usd
    req2 = LLMRequest(
        model_id="gemini-3.8-flash",
        temperature=0.0,
        system_prompt="System prompt.",
        tool_schemas=(),
        messages=(
            ChatMessage(role="user", content=long_msg),
            ChatMessage(role="assistant", content=resp1.content),
            ChatMessage(role="user", content=long_msg + " " + long_msg),
        ),
        max_output_tokens=256,
        agent_id="worker-subnet-0",
    )
    with pytest.raises(BudgetExhaustedError):
        live_client.complete(req2, live_ledger)

    # Replaying with ReplayLLMClient must hit the exact same BudgetExhaustedError (not EOF crash)
    replay_client = ReplayLLMClient(traces_path=trace_path)
    replay_ledger = BudgetLedger(cap=cap, pricing=pricing, execution_mode=ExecutionMode.REPLAY)
    r_resp1 = replay_client.complete(req1, replay_ledger)
    assert r_resp1.usd_cost == pytest.approx(resp1.usd_cost, abs=0.0)
    with pytest.raises(BudgetExhaustedError):
        replay_client.complete(req2, replay_ledger)

    # Yet calling post-EOF when budget IS ample still fails closed with ReplayMismatchError
    ample_ledger = BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=10.0),
        pricing=pricing,
        execution_mode=ExecutionMode.REPLAY,
    )
    replay_client2 = ReplayLLMClient(traces_path=trace_path)
    replay_client2.complete(req1, ample_ledger)
    with pytest.raises(ReplayMismatchError):
        replay_client2.complete(req2, ample_ledger)
