from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import replace

from swarmbench.arms.base import ArmRunResult, StopReason
from swarmbench.ledger.budget import BudgetLedger, BudgetSnapshot
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest, LLMResponse, ToolSchema
from swarmbench.llm.providers import is_gemini_mandatory_thinking_model

# Extra max_output_tokens headroom added to a recovery request on Gemini models
# whose dynamic thinking cannot be disabled (Task 18).
GEMINI3_RECOVERY_THINKING_HEADROOM: int = 1024

# Consecutive rounds with zero accepted/approved writes required to stop an arm
# for no progress (Spec §4.3, Task 15 / Task 22).
NO_PROGRESS_PLATEAU_ROUNDS: int = 2

_BUDGET_EPS: float = 1e-9

_TYPED_RECOVERY_NUDGE = (
    "Your previous response returned no tool call. "
    "Emit propose_patch or another available tool call now."
)

_GENERIC_RECOVERY_NUDGE = (
    "Your previous response returned no tool call. "
    "Emit apply_edit or another available tool call now."
)


class LLMCallBackstopError(RuntimeError):
    """Raised when an arm run reaches its uniform max_llm_calls safety backstop."""

    def __init__(self, max_calls: int, dispatched: int) -> None:
        self.max_calls = max_calls
        self.dispatched = dispatched
        super().__init__(f"LLM call safety backstop reached ({dispatched}/{max_calls})")


class BoundedLLMClient(LLMClient):
    """Thread-safe LLMClient wrapper enforcing a uniform per-run max_llm_calls backstop."""

    def __init__(self, inner: LLMClient, *, max_calls: int) -> None:
        if max_calls < 1:
            raise ValueError(f"max_calls must be >= 1, got {max_calls}")
        super().__init__(trace_path=None)
        self._inner = inner
        self._max_calls = max_calls
        self._lock = threading.Lock()
        self._dispatched_in_run = 0
        self._backstop_hit = False

    @property
    def dispatch_count(self) -> int:
        return self._inner.dispatch_count

    @property
    def dispatched_in_run(self) -> int:
        with self._lock:
            return self._dispatched_in_run

    @property
    def remaining_calls(self) -> int:
        with self._lock:
            return max(0, self._max_calls - self._dispatched_in_run)

    @property
    def backstop_hit(self) -> bool:
        with self._lock:
            return self._backstop_hit

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        return self._inner.estimate_guaranteed_cached_tokens(request, prefix_tokens)

    def complete(
        self,
        request: LLMRequest,
        ledger: BudgetLedger,
        *,
        coordination_subtokens: int | None = None,
    ) -> LLMResponse:
        with self._lock:
            if self._dispatched_in_run >= self._max_calls:
                self._backstop_hit = True
                raise LLMCallBackstopError(self._max_calls, self._dispatched_in_run)
            self._dispatched_in_run += 1
        try:
            return self._inner.complete(
                request,
                ledger,
                coordination_subtokens=coordination_subtokens,
            )
        except BaseException:
            with self._lock:
                self._dispatched_in_run -= 1
            raise

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        raise RuntimeError("BoundedLLMClient delegates complete() directly to inner client")


def is_empty_or_truncated(resp: LLMResponse) -> bool:
    """True when an LLM response produced no tool calls and was empty or hit MAX_TOKENS."""
    return (not resp.tool_calls) and (
        resp.finish_reason == "MAX_TOKENS" or not resp.content.strip()
    )


def recovery_nudge_for_schemas(tool_schemas: Sequence[ToolSchema]) -> str:
    """Return a concise recovery nudge naming the primary edit tool in tool_schemas."""
    if any(schema.name == "propose_patch" for schema in tool_schemas):
        return _TYPED_RECOVERY_NUDGE
    return _GENERIC_RECOVERY_NUDGE


def recovery_request(req: LLMRequest, model_id: str | None = None) -> LLMRequest:
    """Build a one-shot recovery request (max_thinking_tokens=0, Gemini-3 headroom, nudge).

    Leaves the caller's message list free of any empty assistant turn by appending only the
    user recovery nudge onto req.messages.
    """
    eff_model = model_id if model_id is not None else req.model_id
    headroom = (
        GEMINI3_RECOVERY_THINKING_HEADROOM
        if is_gemini_mandatory_thinking_model(eff_model)
        else 0
    )
    nudge = ChatMessage(
        role="user",
        content=recovery_nudge_for_schemas(req.tool_schemas),
    )
    return replace(
        req,
        messages=(*req.messages, nudge),
        max_output_tokens=req.max_output_tokens + headroom,
        max_thinking_tokens=0,
    )


def budget_exhausted_stop_reason(snapshot: BudgetSnapshot) -> StopReason:
    """Classify a budget stop from the ledger refusal record and remaining balances."""
    if (
        snapshot.remaining_usd <= _BUDGET_EPS
        or snapshot.remaining_solver_units <= _BUDGET_EPS
    ):
        return "budget_spent"
    if snapshot.last_refusal is not None:
        return "reservation_refused"
    return "reservation_refused"


def count_stop_reasons(results: Sequence[ArmRunResult]) -> dict[str, int]:
    """Count ArmRunResult.stop_reason values in deterministic sorted key order."""
    counts: dict[str, int] = {}
    for res in results:
        counts[res.stop_reason] = counts.get(res.stop_reason, 0) + 1
    return dict(sorted(counts.items()))
