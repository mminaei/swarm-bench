from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.provenance import sha256_canonical_json
from swarmbench.llm.models import LLMRequest, LLMResponse
from swarmbench.llm.tokenizer import serialize_request_prefix_tokens

_ONE_MILLION = Decimal("1000000")
MIN_VIABLE_OUTPUT_TOKENS: int = 64


def request_canonical_hash(request: LLMRequest) -> str:
    """Canonical SHA-256 hash over prompt, tool schemas, messages, and decoding bounds."""
    payload: dict[str, Any] = {
        "model_id": request.model_id,
        "temperature": request.temperature,
        "system_prompt": request.system_prompt,
        "tool_schemas": [
            {
                "name": t.name,
                "description": t.description,
                "parameters_json_schema": t.parameters_json_schema,
            }
            for t in request.tool_schemas
        ],
        "messages": [
            {
                "role": m.role,
                "name": m.name,
                "tool_call_id": m.tool_call_id,
                "content": m.content,
                **(
                    {
                        "tool_calls": [
                            {
                                "call_id": tc.call_id,
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }
                            for tc in m.tool_calls
                        ]
                    }
                    if m.tool_calls
                    else {}
                ),
            }
            for m in request.messages
        ],
        "max_output_tokens": request.max_output_tokens,
        "max_thinking_tokens": request.max_thinking_tokens,
        "role": request.role,
    }
    return sha256_canonical_json(payload)


class LLMClient(ABC):
    """Unified fail-closed LLM client enforcing BudgetLedger pre-call reservation."""

    def __init__(self, *, trace_path: Path | None = None) -> None:
        self._trace_path = trace_path
        if self._trace_path is not None:
            self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_lock = threading.Lock()
        self._trace_seq = 0
        self._dispatch_count: int = 0
        self._client_kind: str = "base"

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        """Return (max_input_tokens_uncached, min_input_tokens_cached) safe for pre-call
        reservation:
        - MockLLMClient / ReplayLLMClient: exact deterministic split from cache/trace state.
        - LiveLLMClient: conservative (int(len * 1.20) + 32, 0) against provider BPE variance.
        """
        _ = request
        return (int(len(prefix_tokens) * 1.20) + 32, 0)

    def _clamp_generation_window(
        self,
        request: LLMRequest,
        ledger: BudgetLedger,
        *,
        max_uncached: int,
        min_cached: int,
    ) -> LLMRequest:
        """Clamp max_thinking_tokens (down to 0) and max_output_tokens (down to 64) when
        full worst-case reservation exceeds remaining_usd, preventing tail waste while remaining
        strictly fail-closed when even min_viable_output_tokens exceeds budget.
        """
        mp = ledger.pricing.get(request.model_id)
        remaining = Decimal(str(ledger.snapshot().remaining_usd))

        full_usage = TokenUsage(
            input_tokens_uncached=max_uncached,
            input_tokens_cached=min_cached,
            output_tokens=request.max_output_tokens,
            thinking_tokens=request.max_thinking_tokens,
        )
        full_cost = ledger.pricing.compute_cost_decimal(request.model_id, full_usage)
        if full_cost <= remaining:
            return request

        input_usage = TokenUsage(
            input_tokens_uncached=max_uncached,
            input_tokens_cached=min_cached,
            output_tokens=0,
            thinking_tokens=0,
        )
        input_cost = ledger.pricing.compute_cost_decimal(request.model_id, input_usage)
        avail_gen = remaining - input_cost - Decimal("1e-9")
        min_viable = min(MIN_VIABLE_OUTPUT_TOKENS, request.max_output_tokens)
        out_rate = Decimal(str(mp.output_per_1m_usd)) / _ONE_MILLION
        think_rate = Decimal(str(mp.thinking_per_1m_usd)) / _ONE_MILLION
        min_out_cost = Decimal(min_viable) * out_rate

        if avail_gen < min_out_cost:
            # Leave min_viable / 0 so reserve_llm raises BudgetExhaustedError cleanly.
            return replace(
                request,
                max_output_tokens=request.max_output_tokens
                if request.max_output_tokens < MIN_VIABLE_OUTPUT_TOKENS
                else MIN_VIABLE_OUTPUT_TOKENS,
                max_thinking_tokens=0,
            )

        full_out_cost = Decimal(request.max_output_tokens) * out_rate
        if avail_gen >= full_out_cost:
            eff_out = request.max_output_tokens
            rem_after_out = avail_gen - full_out_cost
            eff_think = (
                min(request.max_thinking_tokens, int(rem_after_out / think_rate))
                if think_rate > 0
                else 0
            )
        else:
            eff_think = 0
            eff_out = max(min_viable, min(request.max_output_tokens, int(avail_gen / out_rate)))

        return replace(
            request,
            max_output_tokens=eff_out,
            max_thinking_tokens=eff_think,
        )

    def _write_trace_line(
        self,
        *,
        raw_request: LLMRequest,
        effective_request: LLMRequest,
        response: LLMResponse,
        est_max_uncached: int,
        est_min_cached: int,
    ) -> None:
        if self._trace_path is None:
            return
        record = {
            "seq": self._trace_seq,
            "client_kind": self._client_kind,
            "call_id": response.call_id,
            "raw_request_hash": request_canonical_hash(raw_request),
            "request_hash": request_canonical_hash(effective_request),
            "est_max_uncached": est_max_uncached,
            "est_min_cached": est_min_cached,
            "model_id": response.model_id,
            "agent_id": effective_request.agent_id,
            "branch_id": effective_request.branch_id,
            "role": effective_request.role,
            "thread_id": effective_request.thread_id,
            "is_coordination": effective_request.is_coordination,
            "content": response.content,
            "tool_calls": [
                {
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    **({"thought_signature": tc.thought_signature} if tc.thought_signature else {}),
                }
                for tc in response.tool_calls
            ],
            "thinking_text": response.thinking_text,
            "finish_reason": response.finish_reason,
            "usage": {
                "input_tokens_uncached": response.usage.input_tokens_uncached,
                "input_tokens_cached": response.usage.input_tokens_cached,
                "output_tokens": response.usage.output_tokens,
                "thinking_tokens": response.usage.thinking_tokens,
            },
            "usd_cost": response.usd_cost,
            "latency_s": response.latency_s,
            "simulated_latency_s": response.simulated_latency_s,
            "raw_provider_payload": response.raw_provider_payload,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._trace_lock:
            self._trace_seq += 1
            with self._trace_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def complete(
        self,
        request: LLMRequest,
        ledger: BudgetLedger,
        *,
        coordination_subtokens: int | None = None,
    ) -> LLMResponse:
        """Reserve budget fail-closed, dispatch once, settle actual usage, and append trace."""
        prefix_tokens = serialize_request_prefix_tokens(request)
        max_uncached, min_cached = self.estimate_guaranteed_cached_tokens(request, prefix_tokens)
        effective_request = self._clamp_generation_window(
            request,
            ledger,
            max_uncached=max_uncached,
            min_cached=min_cached,
        )

        reservation = ledger.reserve_llm(
            model_id=effective_request.model_id,
            max_input_tokens_uncached=max_uncached,
            min_input_tokens_cached=min_cached,
            max_output_tokens=effective_request.max_output_tokens,
            max_thinking_tokens=effective_request.max_thinking_tokens,
            agent_id=effective_request.agent_id,
            branch_id=effective_request.branch_id,
            role=effective_request.role,
            is_coordination=effective_request.is_coordination,
        )

        try:
            response = self._dispatch(effective_request, len(prefix_tokens))
        except Exception:
            ledger.cancel_llm_reservation(reservation)
            raise

        entry = ledger.settle_llm(
            reservation,
            response.usage,
            latency_s=response.latency_s,
            call_id=response.call_id,
            coordination_subtokens=coordination_subtokens,
        )
        settled = replace(response, usd_cost=entry.usd_cost)
        self._write_trace_line(
            raw_request=request,
            effective_request=effective_request,
            response=settled,
            est_max_uncached=max_uncached,
            est_min_cached=min_cached,
        )
        return settled

    @abstractmethod
    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse: ...
