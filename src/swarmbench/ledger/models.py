from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Literal


class BudgetExhaustedError(RuntimeError):
    """Raised BEFORE execution whenever a reservation would exceed the hard cap."""

    def __init__(
        self,
        resource: Literal["usd", "solver_units", "overdraft_post_settle"],
        requested: float,
        available: float,
        cap: float,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> None:
        self.resource = resource
        self.requested = requested
        self.available = available
        self.cap = cap
        self.agent_id = agent_id
        self.branch_id = branch_id
        self.role = role
        super().__init__(
            f"Budget exhausted ({resource}): requested={requested:.6f}, "
            f"available={available:.6f}, cap={cap:.6f}, "
            f"agent={agent_id}, branch={branch_id}, role={role}"
        )


class LedgerAccountingError(ValueError):
    """Raised on invalid token counts, unknown reservation IDs, or double settlement."""


class EntryKind(StrEnum):
    LLM_CALL = "llm_call"
    SOLVER_CALL = "solver_call"


class SolverOpKind(StrEnum):
    FORWARD = "forward"  # 1.0 solver unit
    ADJOINT = "adjoint"  # 1.5 solver units
    COARSE = "coarse"  # 0.25 solver units


@dataclass(frozen=True, slots=True)
class ModelPricing:
    model_id: str
    provider: str
    input_uncached_per_1m_usd: float
    input_cached_per_1m_usd: float
    output_per_1m_usd: float
    thinking_per_1m_usd: float
    min_cacheable_prefix_tokens: int


def _validate_non_negative_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise LedgerAccountingError(f"{field_name} must be a non-negative int, got {value!r}")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens_uncached: int
    input_tokens_cached: int
    output_tokens: int
    thinking_tokens: int = 0

    def __post_init__(self) -> None:
        _validate_non_negative_int(self.input_tokens_uncached, "input_tokens_uncached")
        _validate_non_negative_int(self.input_tokens_cached, "input_tokens_cached")
        _validate_non_negative_int(self.output_tokens, "output_tokens")
        _validate_non_negative_int(self.thinking_tokens, "thinking_tokens")

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens_uncached + self.input_tokens_cached

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens_uncached
            + self.input_tokens_cached
            + self.output_tokens
            + self.thinking_tokens
        )


@dataclass(frozen=True, slots=True)
class LLMReservation:
    reservation_id: str
    model_id: str
    reserved_usd: float
    agent_id: str
    branch_id: str
    role: str
    is_coordination: bool


@dataclass(frozen=True, slots=True)
class LLMRefusalRecord:
    requested_usd: float
    available_usd: float
    cap_usd: float
    agent_id: str
    branch_id: str
    role: str


@dataclass(frozen=True, slots=True)
class SolverReservation:
    reservation_id: str
    op_kind: SolverOpKind
    reserved_solver_units: float
    agent_id: str
    branch_id: str
    role: str


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    seq: int
    entry_id: str
    timestamp_utc: str
    kind: EntryKind
    agent_id: str
    branch_id: str
    role: str
    model_id: str | None = None
    input_tokens_uncached: int = 0
    input_tokens_cached: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    usd_cost: float = 0.0
    is_coordination: bool = False
    coordination_tokens: int = 0
    solver_op: SolverOpKind | None = None
    solver_units: float = 0.0
    latency_s: float = 0.0
    wall_time_s: float = 0.0
    call_id: str | None = None
    overdraft_detected: bool = False
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def to_json_line(self) -> str:
        """Canonical single-line JSON serialization (sort_keys=True, allow_nan=False)."""
        payload = asdict(self)
        payload["kind"] = self.kind.value
        payload["solver_op"] = self.solver_op.value if self.solver_op is not None else None
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
