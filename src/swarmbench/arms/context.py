from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

from swarmbench.llm.models import ChatMessage, LLMRequest
from swarmbench.llm.tokenizer import serialize_request_prefix_tokens

# Fixed a priori (Task 23 / DEVIATIONS C9) — never tuned on evaluation results.
COMPACTION_TRIGGER_TOKENS: Final[int] = 32_000
COMPACTION_KEEP_LAST_TOOL_OUTPUTS: Final[int] = 2


def should_compact(prefix_tokens: Sequence[str]) -> bool:
    """Return True when estimated prompt token count exceeds COMPACTION_TRIGGER_TOKENS."""
    return len(prefix_tokens) > COMPACTION_TRIGGER_TOKENS


def _extract_tool_state_hash(parsed: dict[str, Any]) -> str | None:
    raw_hash = parsed.get("state_hash")
    if isinstance(raw_hash, str) and raw_hash:
        return raw_hash
    for sub_key in ("latest_forward", "latest_adjoint"):
        sub = parsed.get(sub_key)
        if isinstance(sub, dict):
            sub_hash = sub.get("state_hash")
            if isinstance(sub_hash, str) and sub_hash:
                return sub_hash
    return None


def _elide_tool_message(msg: ChatMessage) -> ChatMessage:
    parsed: Any = None
    try:
        parsed = json.loads(msg.content)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict) and parsed.get("elided") is True:
        return msg

    stub: dict[str, Any] = {
        "elided": True,
        "tool": msg.name or "tool",
    }
    if isinstance(parsed, dict):
        state_hash = _extract_tool_state_hash(parsed)
        if state_hash is not None:
            stub["state_hash"] = state_hash

    return ChatMessage(
        role=msg.role,
        content=json.dumps(stub, sort_keys=True),
        name=msg.name,
        tool_call_id=msg.tool_call_id,
        tool_calls=msg.tool_calls,
    )


def compact_thread(
    messages: Sequence[ChatMessage],
    *,
    keep_last_tool_outputs: int = COMPACTION_KEEP_LAST_TOOL_OUTPUTS,
) -> list[ChatMessage]:
    """Replace older role='tool' message contents with compact JSON stubs.

    Preserves message order, roles, tool_call_ids, every user message (including the
    initial payload), every assistant message and its tool_calls (including
    thought_signature), and the latest `keep_last_tool_outputs` tool outputs verbatim.
    """
    if keep_last_tool_outputs < 0:
        raise ValueError(
            f"keep_last_tool_outputs must be >= 0, got {keep_last_tool_outputs}"
        )

    tool_indices = [idx for idx, msg in enumerate(messages) if msg.role == "tool"]
    if len(tool_indices) <= keep_last_tool_outputs:
        return list(messages)

    kept_tool_indices = (
        set(tool_indices[-keep_last_tool_outputs:]) if keep_last_tool_outputs > 0 else set()
    )
    out: list[ChatMessage] = []
    for idx, msg in enumerate(messages):
        if msg.role == "tool" and idx not in kept_tool_indices:
            out.append(_elide_tool_message(msg))
        else:
            out.append(msg)
    return out


def maybe_compact_request(
    request: LLMRequest,
    thread_messages: list[ChatMessage],
) -> tuple[LLMRequest, bool]:
    """Compact thread_messages in place when request exceeds COMPACTION_TRIGGER_TOKENS."""
    prefix_tokens = serialize_request_prefix_tokens(request)
    if not should_compact(prefix_tokens):
        return request, False
    compacted = compact_thread(thread_messages)
    if compacted != thread_messages:
        thread_messages[:] = compacted
        return replace(request, messages=tuple(thread_messages)), True
    return request, False
