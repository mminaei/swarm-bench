from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest

from swarmbench.config import DEFAULT_MOCK_MODEL_ID, DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.ledger.budget import BudgetExhaustedError, BudgetLedger
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import (
    ChatMessage,
    LiveLLMClient,
    LLMRequest,
    MockLLMClient,
    ProviderCallError,
    ToolCall,
    ToolSchema,
    serialize_request_prefix_tokens,
)


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(max_usd: float = 10.0) -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=max_usd, max_solver_units=50.0),
        pricing=_pricing(),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def test_lcp_kv_cache_rewards_continuous_thread_and_charges_fresh_threads() -> None:
    pricing = _pricing()
    # System prompt comfortably > 1024 tokens so LCP caching engages on continuous thread
    long_sys = " ".join(
        f"engineering_invariant_rule_{idx}: verify continuity conservation bounds units"
        for idx in range(180)
    )

    client_cont = MockLLMClient(seed=101, pricing=pricing)
    ledger_cont = _ledger()
    history_cont: list[ChatMessage] = []
    for turn in range(4):
        history_cont.append(
            ChatMessage(role="user", content=f"Turn {turn}: evaluate parameter sensitivity step.")
        )
        req = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt=long_sys,
            tool_schemas=(),
            messages=tuple(history_cont),
            max_output_tokens=128,
            max_thinking_tokens=32,
            agent_id="worker-1",
            thread_id="continuous",
        )
        resp = client_cont.complete(req, ledger_cont)
        history_cont.append(ChatMessage(role="assistant", content=resp.content))

    snap_cont = ledger_cont.snapshot()
    total_in_cont = snap_cont.total_tokens_uncached + snap_cont.total_tokens_cached
    cached_share_cont = snap_cont.total_tokens_cached / total_in_cont
    assert cached_share_cont > 0.70

    client_fresh = MockLLMClient(seed=101, pricing=pricing)
    ledger_fresh = _ledger()
    for turn in range(4):
        # Fresh rewritten context on separate thread_id -> zero LCP across turns
        req_f = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt=f"Fresh briefing turn={turn}: {long_sys}",
            tool_schemas=(),
            messages=(
                ChatMessage(
                    role="user",
                    content=f"Rewritten prose handoff {turn}: "
                    + " ".join(f"item_{turn}_{i}" for i in range(60)),
                ),
            ),
            max_output_tokens=128,
            max_thinking_tokens=32,
            agent_id="worker-fresh",
            thread_id=f"fresh-{turn}",
        )
        client_fresh.complete(req_f, ledger_fresh)

    snap_fresh = ledger_fresh.snapshot()
    assert snap_fresh.total_tokens_cached == 0
    total_in_fresh = snap_fresh.total_tokens_uncached + snap_fresh.total_tokens_cached
    # Continuous thread achieves lower USD input cost per input token
    in_cost_cont = (
        pricing.compute_cost_decimal(
            DEFAULT_MOCK_MODEL_ID,
            TokenUsage(snap_cont.total_tokens_uncached, snap_cont.total_tokens_cached, 0, 0),
        )
        / total_in_cont
    )
    in_cost_fresh = (
        pricing.compute_cost_decimal(
            DEFAULT_MOCK_MODEL_ID,
            TokenUsage(snap_fresh.total_tokens_uncached, snap_fresh.total_tokens_cached, 0, 0),
        )
        / total_in_fresh
    )
    assert float(in_cost_cont) < float(in_cost_fresh)


def test_system_prompt_and_tool_schemas_are_billed() -> None:
    pricing = _pricing()
    client = MockLLMClient(seed=101, pricing=pricing)
    base_req = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt="Short system prompt.",
        tool_schemas=(),
        messages=(ChatMessage(role="user", content="Compute status."),),
        max_output_tokens=128,
        max_thinking_tokens=0,
        thread_id="t-base",
    )
    extra_sys = " ".join(f"extra_policy_clause_{i}" for i in range(300))
    extra_tool = ToolSchema(
        name="run_adjoint",
        description="Evaluate exact adjoint sensitivities across all parameters and controls.",
        parameters_json_schema={
            "type": "object",
            "properties": {"keys": {"type": "array", "items": {"type": "string"}}},
        },
    )
    heavy_req = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt=f"Short system prompt. {extra_sys}",
        tool_schemas=(extra_tool,),
        messages=(ChatMessage(role="user", content="Compute status."),),
        max_output_tokens=128,
        max_thinking_tokens=0,
        thread_id="t-heavy",
    )

    r1 = client.complete(base_req, _ledger())
    r2 = client.complete(heavy_req, _ledger())

    expected_tok1 = len(serialize_request_prefix_tokens(base_req))
    expected_tok2 = len(serialize_request_prefix_tokens(heavy_req))
    assert expected_tok2 - expected_tok1 > 500
    assert (r2.usage.total_input_tokens - r1.usage.total_input_tokens) == (
        expected_tok2 - expected_tok1
    )
    assert r2.usd_cost == pytest.approx(
        float(pricing.compute_cost_decimal(DEFAULT_MOCK_MODEL_ID, r2.usage)),
        abs=1e-12,
    )


def test_live_provider_usage_parsers_handle_cached_and_thinking_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pricing = _pricing()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "OpenAI reply",
                                "reasoning_content": "step-by-step",
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1500,
                        "completion_tokens": 350,
                        "prompt_tokens_details": {"cached_tokens": 1000},
                        "completion_tokens_details": {"reasoning_tokens": 200},
                    },
                },
            )
        if host == "api.anthropic.com":
            return httpx.Response(
                200,
                json={
                    "id": "msg-1",
                    "content": [
                        {"type": "thinking", "thinking": "Checking bounds carefully."},
                        {"type": "text", "text": "Anthropic reply"},
                    ],
                    "usage": {
                        "input_tokens": 400,
                        "cache_read_input_tokens": 1100,
                        "output_tokens": 250,
                        "thinking_tokens": 100,
                    },
                },
            )
        if host == "generativelanguage.googleapis.com":
            return httpx.Response(
                200,
                json={
                    "responseId": "gem-1",
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "Internal thought", "thought": True},
                                    {"text": "Gemini reply"},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 2000,
                        "cachedContentTokenCount": 1200,
                        "candidatesTokenCount": 180,
                        "thoughtsTokenCount": 90,
                    },
                },
            )
        raise AssertionError(f"Unexpected host: {host}")

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LiveLLMClient(pricing=pricing, http_client=mock_http)
    assert client.verify_tls is True

    cases = [
        ("gpt-4.1-2025-04-14", 500, 1000, 150, 200),
        ("claude-sonnet-4-20250514", 400, 1100, 150, 100),
        ("gemini-2.5-pro-preview-05-06", 800, 1200, 180, 90),
    ]
    for model_id, exp_u, exp_c, exp_o, exp_t in cases:
        req = LLMRequest(
            model_id=model_id,
            temperature=0.0,
            system_prompt="System",
            tool_schemas=(),
            messages=(ChatMessage(role="user", content="Hello"),),
            max_output_tokens=256,
            max_thinking_tokens=128,
        )
        ledger = _ledger(max_usd=5.0)
        resp = client.complete(req, ledger)
        assert resp.usage == TokenUsage(exp_u, exp_c, exp_o, exp_t)
        assert resp.usd_cost == pytest.approx(
            float(pricing.compute_cost_decimal(model_id, resp.usage)),
            abs=1e-12,
        )
        assert ledger.snapshot().spent_usd == pytest.approx(resp.usd_cost, abs=1e-12)


def test_fail_closed_before_dispatch_on_budget_exhausted() -> None:
    pricing = _pricing()
    client = MockLLMClient(seed=101, pricing=pricing)
    # Tight cap of $0.002 vs >1,000-token prompt + min 64 output tokens (~$0.005)
    ledger = _ledger(max_usd=0.002)
    heavy_prompt = " ".join(f"param_k_{i}=1.0" for i in range(600))
    req = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt=heavy_prompt,
        tool_schemas=(),
        messages=(ChatMessage(role="user", content="Run optimization step."),),
        max_output_tokens=256,
        max_thinking_tokens=0,
    )
    with pytest.raises(BudgetExhaustedError):
        client.complete(req, ledger)

    assert client.dispatch_count == 0
    assert ledger.snapshot().spent_usd == 0.0
    assert ledger.snapshot().reserved_usd == 0.0


def test_live_client_never_performs_unbilled_silent_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pricing = _pricing()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-dummy")
    attempts = 0

    def failing_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": "server overloaded"})

    mock_http = httpx.Client(transport=httpx.MockTransport(failing_handler))
    client = LiveLLMClient(pricing=pricing, http_client=mock_http)
    ledger = _ledger(max_usd=5.0)
    req = LLMRequest(
        model_id="gpt-4.1-2025-04-14",
        temperature=0.0,
        system_prompt="System",
        tool_schemas=(),
        messages=(ChatMessage(role="user", content="Ping"),),
        max_output_tokens=128,
    )
    with pytest.raises(ProviderCallError):
        client.complete(req, ledger)

    assert attempts == 1
    assert client.dispatch_count == 1
    assert ledger.snapshot().reserved_usd == 0.0


def test_mock_policy_has_zero_arm_name_branching() -> None:
    # AST + string-literal inspection of mock_policy.py
    policy_path = Path("src/swarmbench/llm/mock_policy.py")
    src = policy_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"MAS-Guided", "MAS-Prose", "MAS-TypedGate", "SAS"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for name in forbidden:
                assert name not in node.value, f"Forbidden arm literal {name!r} in AST"
    for name in forbidden:
        assert name not in src, f"Forbidden arm string {name!r} in mock_policy.py"

    # Behavioral invariance: identical request under different agent_id/branch_id/thread_id
    pricing = _pricing()
    tools = (
        ToolSchema(
            name="apply_edit",
            description="Edit parameters.",
            parameters_json_schema={"type": "object"},
        ),
    )
    state_json = json.dumps(
        {
            "state": {
                "params": {"g_0": 1.0, "g_1": 1.2},
                "controls": {"u_0": 0.5},
                "discrete": {"unit_scale_s0": 0.1},
            },
            "static_bounds": {"params.g_0": [0.1, 5.0], "params.g_1": [0.1, 5.0]},
        }
    )
    responses = []
    for agent_lbl in ("MAS-Guided", "SAS", "MAS-Prose", "anonymous-worker"):
        client = MockLLMClient(seed=101, pricing=pricing)
        req = LLMRequest(
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            system_prompt="Solve coupled network calibration.",
            tool_schemas=tools,
            messages=(ChatMessage(role="user", content=state_json),),
            max_output_tokens=256,
            agent_id=agent_lbl,
            branch_id=f"branch-{agent_lbl}",
            thread_id=f"thread-{agent_lbl}",
        )
        responses.append(client.complete(req, _ledger()))

    ref = responses[0]
    for resp in responses[1:]:
        assert resp.content == ref.content
        assert resp.tool_calls == ref.tool_calls
        assert resp.usage == ref.usage
        assert resp.usd_cost == ref.usd_cost


def test_mock_policy_invokes_sensitivity_tools_without_harness_injection() -> None:
    pricing = _pricing()
    clean_state = json.dumps(
        {
            "state": {
                "params": {"g_0": 1.0, "g_1": 1.1},
                "controls": {"u_0": 0.5},
                "discrete": {"unit_scale_s0": 1.0},
            },
            "state_hash": "abc123",
            "static_bounds": {
                "params.g_0": [0.1, 5.0],
                "params.g_1": [0.1, 5.0],
                "controls.u_0": [0.01, 2.0],
            },
        }
    )
    tool_fwd = ToolSchema("run_forward", "Run forward solve.", {"type": "object"})
    tool_adj = ToolSchema("run_adjoint", "Run exact adjoint.", {"type": "object"})
    tool_coarse = ToolSchema("run_coarse", "Run coarse probe.", {"type": "object"})
    tool_edit = ToolSchema("apply_edit", "Apply state edit.", {"type": "object"})

    # 1. With run_adjoint in tool_schemas and no pre-injected gradient -> invokes run_adjoint
    client_adj = MockLLMClient(seed=101, pricing=pricing)
    req_adj = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt="Optimize network.",
        tool_schemas=(tool_fwd, tool_adj, tool_coarse, tool_edit),
        messages=(ChatMessage(role="user", content=clean_state),),
        max_output_tokens=256,
    )
    resp_adj = client_adj.complete(req_adj, _ledger())
    assert [tc.name for tc in resp_adj.tool_calls] == ["run_adjoint"]

    # 2. With run_adjoint omitted (exact_adjoint_enabled=False) -> invokes run_coarse
    client_coarse = MockLLMClient(seed=101, pricing=pricing)
    req_coarse = LLMRequest(
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        system_prompt="Optimize network.",
        tool_schemas=(tool_fwd, tool_coarse, tool_edit),
        messages=(ChatMessage(role="user", content=clean_state),),
        max_output_tokens=256,
    )
    resp_coarse = client_coarse.complete(req_coarse, _ledger())
    assert [tc.name for tc in resp_coarse.tool_calls] == ["run_coarse"]


def test_live_provider_multiturn_tool_calls_and_anthropic_cache_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pricing = _pricing()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai-dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    seen_payloads: dict[str, dict[str, object]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        seen_payloads[host] = json.loads(request.content.decode("utf-8"))
        if host == "api.openai.com":
            return httpx.Response(
                200,
                json={
                    "id": "c-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {"name": "read_state", "arguments": ""},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                },
            )
        if host == "api.anthropic.com":
            return httpx.Response(
                200,
                json={
                    "id": "m-1",
                    "content": [{"type": "text", "text": "Done"}],
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 50,
                        "output_tokens": 5,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "responseId": "g-1",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                    "name": "read_state",
                                    "id": "fc-99",
                                    "args": {},
                                },
                                    "thoughtSignature": "sig-xyz",
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 120,
                    "cachedContentTokenCount": None,
                    "candidatesTokenCount": 8,
                    "thoughtsTokenCount": None,
                },
            },
        )

    client = LiveLLMClient(
        pricing=pricing,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tc_hist = ToolCall(
        call_id="fc-1",
        name="run_forward",
        arguments={},
        thought_signature="sig-prev",
    )
    msgs = (
        ChatMessage(role="user", content="Start."),
        ChatMessage(role="assistant", content="", tool_calls=(tc_hist,)),
        ChatMessage(role="tool", name="run_forward", tool_call_id="fc-1", content='{"j": 10.0}'),
    )
    tool_s = ToolSchema("read_state", "Read state.", {"type": "object", "properties": {}})

    for model_id in ("gpt-4.1-2025-04-14", "claude-sonnet-4-20250514", "gemini-3.8-flash"):
        req = LLMRequest(
            model_id=model_id,
            temperature=0.0,
            system_prompt="Sys",
            tool_schemas=(tool_s,),
            messages=msgs,
            max_output_tokens=256,
            max_thinking_tokens=128,
        )
        resp = client.complete(req, _ledger(max_usd=5.0))
        if model_id == "gemini-3.8-flash":
            assert resp.tool_calls[0].call_id == "fc-99"
            assert resp.tool_calls[0].thought_signature == "sig-xyz"

    # Verify OpenAI assistant tool_calls formatting
    oai_msgs = seen_payloads["api.openai.com"]["messages"]
    assert oai_msgs[2]["tool_calls"][0]["function"]["name"] == "run_forward"  # type: ignore[index]

    # Verify Anthropic ephemeral cache_control & thinking guard (< 1024 omitted cleanly)
    ant = seen_payloads["api.anthropic.com"]
    assert ant["system"][0]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]
    assert "thinking" not in ant

    # Verify Gemini thoughtSignature echoed + maxOutputTokens sums output+thinking
    gem = seen_payloads["generativelanguage.googleapis.com"]
    assert gem["generationConfig"]["maxOutputTokens"] == 384  # type: ignore[index]
    assert gem["contents"][1]["parts"][0]["thoughtSignature"] == "sig-prev"  # type: ignore[index]
