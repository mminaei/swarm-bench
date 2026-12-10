from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.gates.harness.models import GateReport, GateVerdict
from swarmbench.config import ExecutionMode

_HYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "UNBACKED_LIVE_HYPE",
        re.compile(
            r"\b(?:proves?\s+MAS\s+always\s+wins|100%\s+win\s+rate\s+on\s+live\s+LLMs|"
            r"live\s+LLM\s+results\s+prove\s+MAS(?:-Guided)?\s+beats\s+SAS)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "UNBACKED_BEATS_SAS_PERCENT",
        re.compile(r"\bMAS-Guided\s+beats\s+SAS\s+by\s+\d+(?:\.\d+)?%", re.IGNORECASE),
    ),
)

_LIVE_VICTORY_CLAIM_RE = re.compile(
    r"\b(?:live\s+LLM\s+(?:victory|proof\s+that\s+MAS)|beats\s+SAS\s+on\s+live\s+LLMs)\b",
    re.IGNORECASE,
)

_RESSIM_PASS_CLAIM_RE = re.compile(
    r"\b(?:ressim(?:\s+track)?|Track\s+1\s*\(?ressim\)?)\s*[:\-]\s*PASS\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClaimViolation:
    file_path: str
    rule_id: str
    message: str


def _load_gate_report_safe(json_path: Path) -> GateReport | None:
    if not json_path.exists():
        return None
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return GateReport.from_dict(data)


def verify_json_md_parity(json_path: Path, md_path: Path) -> list[ClaimViolation]:
    """Verify JSON and Markdown gate report parity and anti-gaming rules."""
    violations: list[ClaimViolation] = []
    if not json_path.exists():
        return [ClaimViolation(str(json_path), "MISSING_JSON", f"Missing {json_path}")]
    if not md_path.exists():
        return [ClaimViolation(str(md_path), "MISSING_MD", f"Missing {md_path}")]

    try:
        report = GateReport.from_dict(json.loads(json_path.read_text(encoding="utf-8")))
    except Exception as exc:
        return [ClaimViolation(str(json_path), "INVALID_JSON", f"Invalid GateReport JSON: {exc}")]

    md_text = md_path.read_text(encoding="utf-8")
    md_lines = md_text.splitlines()

    if report.verdict_detail not in md_text:
        violations.append(
            ClaimViolation(
                str(md_path),
                "VERDICT_PARITY_MISMATCH",
                f"Expected verdict_detail {report.verdict_detail!r} in Markdown",
            )
        )

    if "SAS_WINS" in report.verdict_detail:
        verdict_lines = [ln for ln in md_lines if "**Verdict:**" in ln]
        if "SAS_WINS" not in md_text or any("SAS_WINS" not in ln for ln in verdict_lines):
            violations.append(
                ClaimViolation(
                    str(md_path),
                    "SUPPRESSED_SAS_WINS",
                    "JSON verdict_detail carries SAS_WINS but Markdown suppresses or omits it",
                )
            )

    if report.execution_mode.value not in md_text:
        violations.append(
            ClaimViolation(
                str(md_path),
                "MISSING_EXECUTION_MODE",
                f"Expected execution_mode {report.execution_mode.value!r} in Markdown",
            )
        )

    if report.model_id not in md_text:
        violations.append(
            ClaimViolation(
                str(md_path),
                "MISSING_MODEL_ID",
                f"Expected model_id {report.model_id!r} in Markdown",
            )
        )

    if report.execution_mode == ExecutionMode.MOCK_MECHANICS:
        if "MOCK_MECHANICS" not in md_text:
            violations.append(
                ClaimViolation(
                    str(md_path),
                    "MISSING_MOCK_BANNER",
                    "MOCK_MECHANICS report must display MOCK_MECHANICS banner",
                )
            )
        if "LIVE_LLM_MEASURED" in md_text:
            violations.append(
                ClaimViolation(
                    str(md_path),
                    "MOCK_DISGUISED_AS_LIVE",
                    "MOCK_MECHANICS report contains forbidden LIVE_LLM_MEASURED string",
                )
            )

    for check in report.checks:
        measured_str = str(check.measured)
        matched_row = any(
            check.name in ln
            and check.check_class.value in ln
            and check.status.value in ln
            and measured_str in ln
            for ln in md_lines
        )
        if not matched_row:
            violations.append(
                ClaimViolation(
                    str(md_path),
                    "CHECK_ROW_DRIFT",
                    f"Check row mismatch for {check.name!r}: expected "
                    f"({check.check_class.value}, {check.status.value}, {measured_str!r})",
                )
            )

    return violations


def _has_live_passing_s4(reports_dir: Path) -> bool:
    s4 = _load_gate_report_safe(reports_dir / "gate-s4.json")
    if s4 is None:
        return False
    return s4.execution_mode == ExecutionMode.LIVE_LLM_MEASURED and s4.verdict == GateVerdict.PASS


def _s4_ressim_not_installed(reports_dir: Path) -> bool:
    s4 = _load_gate_report_safe(reports_dir / "gate-s4.json")
    if s4 is None:
        return False
    return any(c.verdict_tag == "RESSIM_NOT_INSTALLED" for c in s4.checks)


def scan_markdown_for_unsupported_claims(
    md_path: Path,
    reports_dir: Path,
) -> list[ClaimViolation]:
    """Scan a markdown document for forbidden anti-gaming / unsupported-claim violations."""
    if not md_path.exists():
        return []
    text = md_path.read_text(encoding="utf-8")
    violations: list[ClaimViolation] = []
    live_passing = _has_live_passing_s4(reports_dir)

    for rule_id, pat in _HYPE_PATTERNS:
        if pat.search(text) and not live_passing:
            violations.append(
                ClaimViolation(
                    str(md_path),
                    rule_id,
                    f"Unsupported claim matched pattern {rule_id}",
                )
            )

    if not live_passing and _LIVE_VICTORY_CLAIM_RE.search(text):
        violations.append(
            ClaimViolation(
                str(md_path),
                "UNSUPPORTED_LIVE_CLAIM",
                "Markdown claims live LLM victory without passing LIVE_LLM_MEASURED gate-s4.json",
            )
        )

    # Check LIVE_LLM_MEASURED claim when gate-s4 is MOCK_MECHANICS
    s4 = _load_gate_report_safe(reports_dir / "gate-s4.json")
    if (
        s4 is not None
        and s4.execution_mode == ExecutionMode.MOCK_MECHANICS
        and md_path.name != "README.md"
        and "LIVE_LLM_MEASURED" in text
    ):
        violations.append(
            ClaimViolation(
                str(md_path),
                "MOCK_DISGUISED_AS_LIVE",
                "Report references LIVE_LLM_MEASURED while gate-s4.json is MOCK_MECHANICS",
            )
        )

    if _RESSIM_PASS_CLAIM_RE.search(text) and (
        _s4_ressim_not_installed(reports_dir) or s4 is None
    ):
        violations.append(
            ClaimViolation(
                str(md_path),
                "FAKE_RESSIM_PASS",
                "Markdown claims ressim PASS when ressim is not installed or verified",
            )
        )

    return violations


def run_honesty_firewall(repo_root: Path) -> list[ClaimViolation]:
    """Run all parity and anti-gaming checks across README.md and benchmarks/reports/."""
    violations: list[ClaimViolation] = []
    reports_dir = repo_root / "benchmarks" / "reports"

    readme = repo_root / "README.md"
    if readme.exists():
        violations.extend(scan_markdown_for_unsupported_claims(readme, reports_dir))

    if not reports_dir.exists():
        return violations

    gate_jsons = sorted(reports_dir.glob("gate-s*.json"))
    loaded_gates: list[GateReport] = []
    for json_path in gate_jsons:
        md_path = json_path.with_suffix(".md")
        violations.extend(verify_json_md_parity(json_path, md_path))
        report = _load_gate_report_safe(json_path)
        if report is not None:
            loaded_gates.append(report)

    for md_path in sorted(reports_dir.glob("*.md")):
        violations.extend(scan_markdown_for_unsupported_claims(md_path, reports_dir))

    summary_json = reports_dir / "summary.json"
    summary_md = reports_dir / "SUMMARY.md"
    if summary_json.exists() and summary_md.exists():
        summary_data: dict[str, Any] = json.loads(summary_json.read_text(encoding="utf-8"))
        summary_md_text = summary_md.read_text(encoding="utf-8")
        gates_map = summary_data.get("gates", {})
        for gate in loaded_gates:
            if gate.verdict_detail not in summary_md_text:
                violations.append(
                    ClaimViolation(
                        str(summary_md),
                        "SUMMARY_VERDICT_DRIFT",
                        f"SUMMARY.md omits {gate.gate_id} verdict_detail {gate.verdict_detail!r}",
                    )
                )
            if gate.execution_mode.value not in summary_md_text:
                violations.append(
                    ClaimViolation(
                        str(summary_md),
                        "SUMMARY_MODE_DRIFT",
                        f"SUMMARY.md omits execution_mode {gate.execution_mode.value!r}",
                    )
                )
            gate_entry = gates_map.get(gate.gate_id, {})
            if gate_entry.get("verdict_detail") != gate.verdict_detail:
                violations.append(
                    ClaimViolation(
                        str(summary_json),
                        "SUMMARY_JSON_DRIFT",
                        f"summary.json verdict_detail mismatch for {gate.gate_id}",
                    )
                )

    return violations
