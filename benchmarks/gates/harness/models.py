from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Literal, cast

from swarmbench.config import ExecutionMode


class CheckClass(StrEnum):
    FIXED = "FIXED"
    CALIBRATE = "CALIBRATE"
    REPORT = "REPORT"


class CheckStatus(StrEnum):
    PASS = "PASS"
    MARGINAL = "MARGINAL"
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"
    INFO = "INFO"


class GateVerdict(StrEnum):
    PASS = "PASS"
    PASS_WITH_DIFFICULTY = "PASS WITH DIFFICULTY"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    check_class: CheckClass
    status: CheckStatus
    threshold: str
    measured: str | float | int | bool
    detail: str = ""
    verdict_tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "check_class": self.check_class.value,
            "status": self.status.value,
            "threshold": self.threshold,
            "measured": self.measured,
            "detail": self.detail,
            "verdict_tag": self.verdict_tag,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateCheck:
        return cls(
            name=str(data["name"]),
            check_class=CheckClass(str(data["check_class"])),
            status=CheckStatus(str(data["status"])),
            threshold=str(data["threshold"]),
            measured=data["measured"],
            detail=str(data.get("detail", "")),
            verdict_tag=str(data["verdict_tag"]) if data.get("verdict_tag") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class GateReport:
    gate_id: Literal["gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"]
    title: str
    execution_mode: ExecutionMode
    model_id: str
    verdict: GateVerdict
    verdict_detail: str
    checks: tuple[GateCheck, ...]
    metrics: dict[str, Any]
    provenance: dict[str, Any]
    generated_utc: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["execution_mode"] = self.execution_mode.value
        data["verdict"] = self.verdict.value
        data["checks"] = [c.to_dict() for c in self.checks]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateReport:
        gate_id_raw = str(data["gate_id"])
        if gate_id_raw not in {"gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"}:
            raise ValueError(f"Invalid gate_id: {gate_id_raw!r}")
        gate_id = cast(
            Literal["gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"],
            gate_id_raw,
        )
        checks_raw = data.get("checks", [])
        return cls(
            gate_id=gate_id,
            title=str(data["title"]),
            execution_mode=ExecutionMode(str(data["execution_mode"])),
            model_id=str(data["model_id"]),
            verdict=GateVerdict(str(data["verdict"])),
            verdict_detail=str(data["verdict_detail"]),
            checks=tuple(GateCheck.from_dict(c) for c in checks_raw),
            metrics=dict(data.get("metrics", {})),
            provenance=dict(data.get("provenance", {})),
            generated_utc=str(data["generated_utc"]),
        )


def aggregate_verdict(checks: tuple[GateCheck, ...]) -> tuple[GateVerdict, str]:
    """Deterministic, fail-closed verdict aggregation."""
    if not checks:
        return GateVerdict.FAIL, "FAIL (NO_CHECKS)"

    for check in checks:
        if check.check_class == CheckClass.FIXED:
            if check.status == CheckStatus.SKIPPED and check.verdict_tag == "RESSIM_NOT_INSTALLED":
                continue
            if check.status != CheckStatus.PASS:
                tag = check.verdict_tag or check.name
                return GateVerdict.FAIL, f"FAIL ({tag})"

    failed_calibrate = [
        c
        for c in checks
        if c.check_class == CheckClass.CALIBRATE and c.status == CheckStatus.FAIL
    ]
    if failed_calibrate:
        for c in failed_calibrate:
            if c.verdict_tag == "SAS_WINS":
                return GateVerdict.FAIL, "FAIL (SAS_WINS)"
        first = failed_calibrate[0]
        tag = first.verdict_tag or first.name
        return GateVerdict.FAIL, f"FAIL ({tag})"

    has_marginal = any(
        c.check_class == CheckClass.CALIBRATE and c.status == CheckStatus.MARGINAL
        for c in checks
    )
    if has_marginal:
        return GateVerdict.PASS_WITH_DIFFICULTY, GateVerdict.PASS_WITH_DIFFICULTY.value

    return GateVerdict.PASS, GateVerdict.PASS.value
