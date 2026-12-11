"""Task 17: explicit thinkingBudget=0 on Gemini zero-thinking/recovery calls."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from swarmbench.arms import ArmConfig
from swarmbench.arms.mas_typed_gate import run_typed_worker_branch
from swarmbench.arms.tools import branch_qualified_keys
from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import LiveLLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest, ToolCall, ToolSchema
from swarmbench.scheduler import SensitivityEngine, SensitivityTier


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap, mode: ExecutionMode = ExecutionMode.LIVE_LLM_MEASURED) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=mode)


def test_gemini_zero_thinking_budget_sends_explicit_zero_in_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "responseId": "gem-zero-think-1",
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Done."}]},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 320,
                    "candidatesTokenCount": 12,
                    "totalTokenCount": 332,
                },
            },
        )

    client = LiveLLMClient(
        pricing=_pricing(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    req = LLMRequest(
        model_id="gemini-3.8-flash",
        temperature=0.0,
        system_prompt="System.",
        tool_schemas=(),
        messages=(ChatMessage(role="user", content="Emit patch now."),),
        max_output_tokens=1024,
        max_thinking_tokens=0,
        agent_id="worker-subnet-3",
        branch_id="subnet-3",
    )

    resp = client.complete(req, _ledger(BudgetCap(max_usd=1.0, max_solver_units=10.0)))

    assert len(captured_payloads) == 1
    assert captured_payloads[0]["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 1024,
        "thinkingConfig": {"thinkingLevel": "low"},
    }
    assert resp.usage.thinking_tokens == 0
    assert resp.finish_reason == "STOP"


def test_typed_worker_recovery_call_sends_explicit_zero_thinking_budget_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    env = NetFlowEnv(seed=101)
    state = env.initial_state()
    big_cap = BudgetCap(max_usd=5.0, max_solver_units=500.0)
    report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=101).compute(
        env,
        state,
        _ledger(big_cap, mode=ExecutionMode.MOCK_MECHANICS),
        agent_id="s",
        branch_id="global",
    )

    branch = None
    target_key = ""
    for candidate_branch in env.branches():
        keys = sorted(
            k
            for k in branch_qualified_keys(candidate_branch)
            if k.startswith(("params.", "controls.")) and k in report.param_gradients
        )
        if keys:
            branch = candidate_branch
            target_key = keys[0]
            break
    assert branch is not None

    section, name = target_key.split(".", 1)
    cur_val = float(getattr(state, section)[name])
    patch_updates = {target_key: cur_val + 0.01}

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        call_idx = len(captured_payloads)
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if call_idx == 0:
            return httpx.Response(
                200,
                json={
                    "responseId": "gem-substep0-trunc",
                    "candidates": [
                        {"content": {}, "finishReason": "MAX_TOKENS", "index": 0}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 1210,
                        "candidatesTokenCount": 264,
                        "thoughtsTokenCount": 1268,
                        "totalTokenCount": 2742,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "responseId": "gem-substep1-recovery",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "id": "fc-recov-1",
                                        "name": "propose_patch",
                                        "args": {"updates": patch_updates},
                                    }
                                }
                            ]
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1229,
                    "candidatesTokenCount": 120,
                    "totalTokenCount": 1349,
                },
            },
        )

    client = LiveLLMClient(
        pricing=_pricing(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cap = BudgetCap(max_usd=1.0, max_solver_units=50.0)
    config = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id="gemini-3.8-flash",
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.LIVE_LLM_MEASURED,
        max_output_tokens=1024,
        max_thinking_tokens=512,
    )

    res = run_typed_worker_branch(
        env=env,
        llm=client,
        branch_ledger=_ledger(cap),
        branch=branch,
        base_commit="c0",
        base_state=state,
        round_idx=0,
        config=config,
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=dict(report.param_gradients),
    )

    assert res.patch is not None
    assert len(res.patch.ops) >= 1
    assert len(captured_payloads) == 2
    assert captured_payloads[0]["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 1536,
        "thinkingConfig": {"thinkingBudget": 512},
    }
    assert captured_payloads[1]["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 2048,
        "thinkingConfig": {"thinkingLevel": "low"},
    }


def test_gemini_positive_thinking_budget_payload_is_byte_identical_to_pre_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    captured_bytes: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bytes.append(request.content)
        return httpx.Response(
            200,
            json={
                "responseId": "gem-pos-think-1",
                "candidates": [
                    {
                        "content": {"parts": [{"text": "OK"}]},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 400,
                    "candidatesTokenCount": 16,
                    "thoughtsTokenCount": 64,
                    "totalTokenCount": 480,
                },
            },
        )

    client = LiveLLMClient(
        pricing=_pricing(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tool_schema = ToolSchema(
        name="propose_patch",
        description="Propose a typed state patch.",
        parameters_json_schema={
            "type": "object",
            "properties": {"updates": {"type": "object"}},
            "required": ["updates"],
        },
    )
    prev_tc = ToolCall(
        call_id="fc-1",
        name="read_state",
        arguments={},
        thought_signature="sig-prev-1",
    )
    req = LLMRequest(
        model_id="gemini-3.8-flash",
        temperature=0.0,
        system_prompt="System instructions.",
        tool_schemas=(tool_schema,),
        messages=(
            ChatMessage(role="user", content="Inspect state."),
            ChatMessage(role="assistant", content="", tool_calls=(prev_tc,)),
            ChatMessage(
                role="tool",
                name="read_state",
                tool_call_id="fc-1",
                content='{"ok": true}',
            ),
            ChatMessage(role="user", content="Emit patch."),
        ),
        max_output_tokens=1024,
        max_thinking_tokens=512,
        agent_id="worker-subnet-0",
        branch_id="subnet-0",
    )

    url, headers, payload = client._build_request("gemini", "AIza-test-dummy", req)
    client.complete(req, _ledger(BudgetCap(max_usd=1.0, max_solver_units=10.0)))

    expected_payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": "System instructions."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "Inspect state."}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "read_state", "args": {}},
                        "thoughtSignature": "sig-prev-1",
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "read_state",
                            "response": {"output": '{"ok": true}'},
                        }
                    },
                    {"text": "Emit patch."},
                ],
            },
        ],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1536,
            "thinkingConfig": {"thinkingBudget": 512},
        },
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "propose_patch",
                        "description": "Propose a typed state patch.",
                        "parametersJsonSchema": {
                            "type": "object",
                            "properties": {"updates": {"type": "object"}},
                            "required": ["updates"],
                        },
                    }
                ]
            }
        ],
    }

    assert payload == expected_payload
    assert list(payload.keys()) == list(expected_payload.keys())
    assert list(payload["generationConfig"].keys()) == [
        "temperature",
        "maxOutputTokens",
        "thinkingConfig",
    ]
    assert len(captured_bytes) == 1
    expected_wire_bytes = httpx.Request(
        "POST", url, headers=headers, json=expected_payload
    ).content
    assert captured_bytes[0] == expected_wire_bytes
