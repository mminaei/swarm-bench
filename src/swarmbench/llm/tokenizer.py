from __future__ import annotations

import json
import re
from typing import Any

from swarmbench.llm.models import ChatMessage, LLMRequest, ToolSchema

_TOKEN_RE = re.compile(r"[A-Za-z]{1,4}|\d{1,3}|[^\sA-Za-z\d]|\s+")


def tokenize_deterministic(text: str) -> tuple[str, ...]:
    """Split text into deterministic BPE-density subword token units (<= 4-char alphanumeric
    chunks, <= 3-digit numeric chunks, punctuation, and whitespace chunks) so dense float/JSON
    payloads match frontier BPE token density without external binary dependencies.
    """
    if not text:
        return ()
    return tuple(_TOKEN_RE.findall(text))


def _serialize_tool_schemas(tool_schemas: tuple[ToolSchema, ...]) -> str:
    payload: list[dict[str, Any]] = [
        {
            "name": t.name,
            "description": t.description,
            "parameters_json_schema": t.parameters_json_schema,
        }
        for t in tool_schemas
    ]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _serialize_message(msg: ChatMessage) -> str:
    payload: dict[str, Any] = {
        "role": msg.role,
        "name": msg.name or "",
        "tool_call_id": msg.tool_call_id or "",
        "content": msg.content,
    }
    if msg.tool_calls:
        payload["tool_calls"] = [
            {"call_id": tc.call_id, "name": tc.name, "arguments": tc.arguments}
            for tc in msg.tool_calls
        ]
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def serialize_request_prefix_tokens(request: LLMRequest) -> tuple[str, ...]:
    """Serialize system_prompt + canonical JSON tool_schemas + every message in order
    into one deterministic token sequence (ensuring 100% of prompt bytes are billed).
    Each component is tokenized separately so appending messages preserves exact LCP prefix.
    """
    tokens: list[str] = []
    tokens.extend(tokenize_deterministic(f"<|sys|>{request.system_prompt}<|tools|>"))
    tokens.extend(tokenize_deterministic(_serialize_tool_schemas(request.tool_schemas)))
    for msg in request.messages:
        tokens.extend(tokenize_deterministic("<|msg|>"))
        tokens.extend(tokenize_deterministic(_serialize_message(msg)))
    return tuple(tokens)


def longest_common_prefix_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    """Return exact token length of the longest common prefix between `a` and `b`."""
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    return limit
