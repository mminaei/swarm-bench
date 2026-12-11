from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from swarmbench.ledger.models import TokenUsage
from swarmbench.llm.client import LLMClient, request_canonical_hash
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall


class ReplayMismatchError(RuntimeError):
    """Raised when a replay request diverges from recorded traces.jsonl."""


def _detect_live_source(records: list[dict[str, Any]]) -> bool:
    for rec in records:
        kind = rec.get("client_kind")
        if kind == "live":
            return True
        if kind == "mock":
            return False
        raw_payload = rec.get("raw_provider_payload")
        if isinstance(raw_payload, dict) and raw_payload and "mock_seed" not in raw_payload:
            return True
    return False


class ReplayLLMClient(LLMClient):
    """Deterministic zero-spend client serving previously recorded traces.jsonl entries.

    Trace streams are indexed cleanly per `agent_id` in exact sequential FIFO order so
    single-thread conversations enforce strict total ordering while concurrent multi-worker
    swarms remain invariant to OS thread scheduling across parallel branches.
    """

    def __init__(self, *, traces_path: Path, trace_path: Path | None = None) -> None:
        super().__init__(trace_path=trace_path)
        self._traces_path = traces_path
        lines = traces_path.read_text(encoding="utf-8").splitlines()
        self._records: list[dict[str, Any]] = [
            json.loads(line) for line in lines if line.strip()
        ]
        self._is_live_source = _detect_live_source(self._records)
        self._client_kind = "live" if self._is_live_source else "mock"
        self._records_by_agent: dict[str, list[dict[str, Any]]] = {}
        for rec in self._records:
            aid = str(rec.get("agent_id", "agent"))
            self._records_by_agent.setdefault(aid, []).append(rec)
        self._cursor_by_agent: dict[str, int] = {}
        self._replay_lock = threading.Lock()

    def _peek_record_and_verify(self, request: LLMRequest) -> dict[str, Any]:
        with self._replay_lock:
            recs = self._records_by_agent.get(request.agent_id, ())
            cursor = self._cursor_by_agent.get(request.agent_id, 0)
            if cursor >= len(recs):
                raise ReplayMismatchError(
                    f"Replay exhausted for agent_id={request.agent_id!r} "
                    f"at cursor={cursor} (total={len(recs)})"
                )
            rec = recs[cursor]
        req_hash = request_canonical_hash(request)
        expected_raw = rec.get("raw_request_hash")
        expected_eff = rec.get("request_hash")
        if req_hash not in {expected_raw, expected_eff}:
            raise ReplayMismatchError(
                f"Replay request_hash mismatch for agent_id={request.agent_id!r} "
                f"at seq={cursor}: got {req_hash}, expected {expected_eff}"
            )
        return rec

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        with self._replay_lock:
            recs = self._records_by_agent.get(request.agent_id, ())
            cursor = self._cursor_by_agent.get(request.agent_id, 0)
            if cursor >= len(recs):
                # Mirror original client's pre-call reservation heuristic at post-EOF so
                # calls that stopped due to BudgetExhaustedError terminate at reserve_llm().
                if self._is_live_source:
                    return (int(len(prefix_tokens) * 1.20) + 32, 0)
                return (len(prefix_tokens), 0)
        rec = self._peek_record_and_verify(request)
        if "est_max_uncached" in rec and "est_min_cached" in rec:
            return (int(rec["est_max_uncached"]), int(rec["est_min_cached"]))
        if self._is_live_source:
            return (int(len(prefix_tokens) * 1.20) + 32, 0)
        usage = rec["usage"]
        return (int(usage["input_tokens_uncached"]), int(usage["input_tokens_cached"]))

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        with self._replay_lock:
            recs = self._records_by_agent.get(request.agent_id, ())
            cursor = self._cursor_by_agent.get(request.agent_id, 0)
            if cursor >= len(recs):
                raise ReplayMismatchError(
                    f"Replay exhausted for agent_id={request.agent_id!r} "
                    f"at cursor={cursor} (total={len(recs)})"
                )
            rec = recs[cursor]
            req_hash = request_canonical_hash(request)
            if req_hash not in {rec.get("raw_request_hash"), rec.get("request_hash")}:
                raise ReplayMismatchError(
                    f"Replay request_hash mismatch for agent_id={request.agent_id!r} "
                    f"at seq={cursor}: got {req_hash}, expected {rec.get('request_hash')}"
                )
            self._cursor_by_agent[request.agent_id] = cursor + 1
            self._dispatch_count += 1

        usage_raw = rec["usage"]
        usage = TokenUsage(
            input_tokens_uncached=int(usage_raw["input_tokens_uncached"]),
            input_tokens_cached=int(usage_raw["input_tokens_cached"]),
            output_tokens=int(usage_raw["output_tokens"]),
            thinking_tokens=int(usage_raw["thinking_tokens"]),
        )
        tool_calls = tuple(
            ToolCall(
                call_id=str(tc["call_id"]),
                name=str(tc["name"]),
                arguments=dict(tc["arguments"]),
                thought_signature=tc.get("thought_signature"),
            )
            for tc in rec.get("tool_calls", ())
        )
        raw_payload = dict(rec.get("raw_provider_payload", {}))
        raw_finish = rec.get("finish_reason")
        if raw_finish is None:
            cands = raw_payload.get("candidates")
            if isinstance(cands, list) and cands and isinstance(cands[0], dict):
                raw_finish = cands[0].get("finishReason")
        finish_reason = str(raw_finish) if raw_finish is not None else None
        return LLMResponse(
            call_id=str(rec["call_id"]),
            model_id=str(rec["model_id"]),
            content=str(rec["content"]),
            tool_calls=tool_calls,
            thinking_text=str(rec.get("thinking_text", "")),
            usage=usage,
            usd_cost=float(rec["usd_cost"]),
            latency_s=float(rec.get("latency_s", 0.0)),
            simulated_latency_s=float(rec.get("simulated_latency_s", 0.0)),
            raw_provider_payload=raw_payload,
            finish_reason=finish_reason,
        )
