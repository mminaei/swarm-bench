from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_REJECTION_BYTES: int = 512


class RejectionCode(StrEnum):
    INVARIANT_MASS_BALANCE = "INVARIANT_MASS_BALANCE"
    INVARIANT_ENERGY_BALANCE = "INVARIANT_ENERGY_BALANCE"
    INVARIANT_NON_FINITE = "INVARIANT_NON_FINITE"
    INVARIANT_PHYSICAL_BOUNDS = "INVARIANT_PHYSICAL_BOUNDS"
    SILENT_PARAM_DROP = "SILENT_PARAM_DROP"
    SCHEMA_VALIDATION_ERROR = "SCHEMA_VALIDATION_ERROR"
    STALE_BASE_COMMIT = "STALE_BASE_COMMIT"
    CONFLICT_KEY_OVERLAP = "CONFLICT_KEY_OVERLAP"
    CLAIM_MISMATCH = "CLAIM_MISMATCH"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


def _bound_str(val: str | float, max_len: int = 64) -> str | float:
    if isinstance(val, str) and len(val) > max_len:
        return val[: max_len - 3] + "..."
    return val


class GateRejection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: RejectionCode
    field: str
    expected: str | float
    actual: str | float
    magnitude: float

    def compact_json(self) -> str:
        """Canonical JSON guaranteed <= MAX_REJECTION_BYTES bytes."""
        payload = {
            "code": self.code.value,
            "field": _bound_str(self.field, 64),
            "expected": _bound_str(self.expected, 64),
            "actual": _bound_str(self.actual, 64),
            "magnitude": self.magnitude,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_REJECTION_BYTES:
            payload["field"] = str(payload["field"])[:24]
            payload["expected"] = str(payload["expected"])[:24]
            payload["actual"] = str(payload["actual"])[:24]
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return encoded


class GateDecision(BaseModel):
    """Satisfies Task 04's GateCallbackResult protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool
    patch_id: str
    branch_id: str
    agent_id: str
    candidate_state_hash: str
    replay_hash: str | None = None
    verified_metrics: dict[str, float] = Field(default_factory=dict)
    rejections: tuple[GateRejection, ...] = ()
    solver_units_billed: float = 0.0
    timestamp_utc: str

    @property
    def rejection_payload(self) -> dict[str, Any] | None:
        if self.accepted:
            return None
        return {
            "patch_id": self.patch_id,
            "rejections": [json.loads(r.compact_json()) for r in self.rejections],
        }

    def to_audit_json_line(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
