from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from swarmbench.ledger.models import TokenUsage


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters_json_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    name: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True, slots=True)
class LLMRequest:
    model_id: str
    temperature: float
    system_prompt: str
    tool_schemas: tuple[ToolSchema, ...]
    messages: tuple[ChatMessage, ...]
    max_output_tokens: int
    max_thinking_tokens: int = 0
    agent_id: str = "agent"
    branch_id: str = "main"
    role: str = "worker"
    thread_id: str = "default"
    is_coordination: bool = False


@dataclass(frozen=True, slots=True)
class LLMResponse:
    call_id: str
    model_id: str
    content: str
    tool_calls: tuple[ToolCall, ...]
    thinking_text: str
    usage: TokenUsage
    usd_cost: float
    latency_s: float
    simulated_latency_s: float
    raw_provider_payload: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
