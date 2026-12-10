from __future__ import annotations

import hashlib
import json
import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_METADATA_STR_LEN: int = 128


class ModelState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0.0"
    env_name: str
    seed: int
    params: dict[str, float] = Field(default_factory=dict)
    controls: dict[str, float] = Field(default_factory=dict)
    discrete: dict[str, int | str | bool] = Field(default_factory=dict)
    required_keys: tuple[str, ...] = ()
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("params", "controls")
    @classmethod
    def _validate_finite_floats(cls, v: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key in sorted(v.keys()):
            val = v[key]
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise ValueError(f"Expected numeric float for {key!r}, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite value for {key!r}: {val!r}")
            cleaned[key] = fval
        return cleaned

    @field_validator("metadata")
    @classmethod
    def _reject_prose_metadata(
        cls, v: dict[str, str | int | float | bool]
    ) -> dict[str, str | int | float | bool]:
        cleaned: dict[str, str | int | float | bool] = {}
        for key in sorted(v.keys()):
            val = v[key]
            if isinstance(val, str):
                if len(val) > MAX_METADATA_STR_LEN or "\n" in val or "\r" in val:
                    raise ValueError(
                        f"Metadata string for {key!r} exceeds prose guard "
                        f"(len <= {MAX_METADATA_STR_LEN}, single-line)"
                    )
            elif isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"Non-finite metadata float for {key!r}: {val!r}")
            cleaned[key] = val
        return cleaned

    def canonical_json(self) -> str:
        """Deterministic JSON string (sort_keys=True, separators=(',', ':'), allow_nan=False)."""
        payload = self.model_dump(mode="json")
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def state_hash(self) -> str:
        """SHA-256 hex digest of canonical_json()."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class PatchOpKind(StrEnum):
    SET_PARAM = "set_param"
    SET_CONTROL = "set_control"
    SET_DISCRETE = "set_discrete"
    DELETE_KEY = "delete_key"


class PatchOp(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    op: PatchOpKind
    key: str
    value: float | int | str | bool | None = None
    expected_old_value: float | int | str | bool | None = None

    @field_validator("value", "expected_old_value")
    @classmethod
    def _validate_finite_scalar(
        cls, v: float | int | str | bool | None
    ) -> float | int | str | bool | None:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"Non-finite float in PatchOp: {v!r}")
        return v

    def qualified_key(self) -> str:
        """Return canonical '<section>.<key>' identifier."""
        if not self.key:
            raise ValueError("PatchOp.key must be non-empty")
        if self.op == PatchOpKind.DELETE_KEY:
            parts = self.key.split(".")
            if (
                len(parts) != 2
                or parts[0] not in {"params", "controls", "discrete"}
                or not parts[1]
            ):
                raise ValueError(
                    f"DELETE_KEY requires qualified '<section>.<key>', got {self.key!r}"
                )
            return self.key
        if "." in self.key:
            raise ValueError(f"{self.op.value} key must not contain '.', got {self.key!r}")
        if self.op == PatchOpKind.SET_PARAM:
            return f"params.{self.key}"
        if self.op == PatchOpKind.SET_CONTROL:
            return f"controls.{self.key}"
        return f"discrete.{self.key}"


class StatePatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    base_commit: str
    branch_id: str
    agent_id: str
    ops: tuple[PatchOp, ...] = Field(min_length=1)
    claim_metrics: dict[str, float] = Field(default_factory=dict)
    claimed_state_hash: str | None = None

    @field_validator("ops")
    @classmethod
    def _reject_duplicate_op_keys(cls, v: tuple[PatchOp, ...]) -> tuple[PatchOp, ...]:
        seen: set[str] = set()
        for op in v:
            qk = op.qualified_key()
            if qk in seen:
                raise ValueError(f"Duplicate op targeting qualified key {qk!r} in StatePatch")
            seen.add(qk)
        return v

    @field_validator("claim_metrics")
    @classmethod
    def _validate_finite_claims(cls, v: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for key, val in v.items():
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise ValueError(f"claim_metrics[{key!r}] must be numeric, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"claim_metrics[{key!r}] must be finite, got {val!r}")
            cleaned[key] = fval
        return cleaned


class ConflictDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: Literal["CONFLICT_KEY_OVERLAP", "STALE_BASE_COMMIT", "CAS_MISMATCH"]
    base_commit: str
    head_commit: str
    conflicting_keys: tuple[str, ...]
    base_values: dict[str, float | int | str | bool | None]
    main_values: dict[str, float | int | str | bool | None]
    proposed_values: dict[str, float | int | str | bool | None]


class CommitRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    commit_id: str
    parent_ids: tuple[str, ...]
    branch_id: str
    agent_id: str
    state_hash: str
    patch_id: str | None
    touched_keys: tuple[str, ...] = ()
    is_auto_merge: bool = False
    is_revert: bool = False
    reverted_to_commit: str | None = None
    verified_metrics: dict[str, float] = Field(default_factory=dict)
    timestamp_utc: str

    def to_json_line(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
