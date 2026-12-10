from __future__ import annotations

import json
from pathlib import Path

from benchmarks.gates.harness.models import GateReport
from swarmbench.config import ExecutionMode

MOCK_MODE_BANNER: str = (
    "> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating "
    "mechanics, budget accounting, chaos rejection, and scheduler math. "
    "Does NOT constitute live LLM scientific proof."
)

LIVE_MODE_BANNER: str = (
    "> **EXECUTION MODE: `LIVE_LLM_MEASURED`** — Live LLM API benchmark run."
)

REPLAY_MODE_BANNER: str = (
    "> **EXECUTION MODE: `REPLAY`** — Deterministic trace replay run (`$0` API spend)."
)


def _banner_for_mode(mode: ExecutionMode) -> str:
    if mode == ExecutionMode.MOCK_MECHANICS:
        return MOCK_MODE_BANNER
    if mode == ExecutionMode.LIVE_LLM_MEASURED:
        return LIVE_MODE_BANNER
    return REPLAY_MODE_BANNER


def render_gate_markdown(report: GateReport) -> str:
    """Render deterministic Markdown directly from GateReport."""
    lines: list[str] = [
        f"# {report.gate_id}: {report.title}",
        "",
        _banner_for_mode(report.execution_mode),
        "",
        f"- **Execution Mode:** `{report.execution_mode.value}`",
        f"- **Model ID:** `{report.model_id}`",
        f"- **Verdict:** `{report.verdict_detail}`",
        f"- **Generated UTC:** `{report.generated_utc}`",
        "",
        "## Checks",
        "",
        "| Check | Class | Status | Threshold | Measured | Tag | Detail |",
        "|---|---|---|---|---|---|---|",
    ]
    for check in report.checks:
        tag_str = check.verdict_tag if check.verdict_tag is not None else "-"
        detail_str = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {check.name} | {check.check_class.value} | {check.status.value} "
            f"| {check.threshold} | {check.measured} | {tag_str} | {detail_str} |"
        )

    real_spend = report.provenance.get("real_api_spend_usd", 0.0)
    git_commit = report.provenance.get("git_commit", "unknown")
    pricing_sha = report.provenance.get("pricing_sha256", "unknown")

    lines.extend(
        [
            "",
            "## Provenance & Metrics",
            "",
            f"- **Git Commit:** `{git_commit}`",
            f"- **Pricing SHA-256:** `{pricing_sha}`",
            f"- **Real API Spend (USD):** `{real_spend}`",
            "",
            "```json",
            json.dumps(report.metrics, sort_keys=True, indent=2, allow_nan=False),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_gate_report(report: GateReport, reports_dir: Path) -> tuple[Path, Path]:
    """Write canonical <gate_id>.json and <gate_id>.md to reports_dir."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{report.gate_id}.json"
    md_path = reports_dir / f"{report.gate_id}.md"

    json_text = json.dumps(report.to_dict(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    md_text = render_gate_markdown(report)

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path
