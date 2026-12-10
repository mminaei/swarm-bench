from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.gates.harness.models import GateReport
from benchmarks.gates.harness.reporter import (
    LIVE_MODE_BANNER,
    MOCK_MODE_BANNER,
    REPLAY_MODE_BANNER,
)
from benchmarks.reports.charts import ChartArtifact
from swarmbench.config import NETFLOW_BENCHMARK_SEEDS, RESSIM_BENCHMARK_SEEDS, ExecutionMode


def _banner_for(mode: ExecutionMode) -> str:
    if mode == ExecutionMode.MOCK_MECHANICS:
        return MOCK_MODE_BANNER
    if mode == ExecutionMode.LIVE_LLM_MEASURED:
        return LIVE_MODE_BANNER
    return REPLAY_MODE_BANNER


def _key_metric_note(report: GateReport) -> str:
    if report.gate_id == "gate-s1":
        err = report.metrics.get("max_pricing_error_usd", 0.0)
        return f"runs={report.metrics.get('n_total_runs', 0)}, max_pricing_err={err:.2e}"
    if report.gate_id == "gate-s2":
        c = report.metrics.get("corruption_count_by_arm", {})
        tot = report.metrics.get("total_trials_per_arm", 20)
        return (
            f"TypedGate={c.get('MAS-TypedGate', 0)}/{tot}, "
            f"Guided={c.get('MAS-Guided', 0)}/{tot}, "
            f"Prose={c.get('MAS-Prose', 0)}/{tot}"
        )
    if report.gate_id == "gate-s3":
        red = float(report.metrics.get("coordination_token_reduction_pct", 0.0))
        top_sh = float(report.metrics.get("scheduler_top_half_solver_share", {}).get("mean", 0.0))
        return f"coord_reduction={red:.1%}, top_half_su={top_sh:.1%}"
    if report.gate_id in {"gate-s4", "gate-s5"}:
        chk_names = ("guided_beats_sas_medium", "guided_t2_beats_sas_medium_high")
        parts = [f"{c.name}:{c.measured}" for c in report.checks if c.name in chk_names]
        return ", ".join(parts) if parts else f"runs={report.metrics.get('n_total_runs', 0)}"
    return "-"


def generate_summary_report(
    reports_dir: Path,
    charts: tuple[ChartArtifact, ...],
    *,
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Read gate-s1.json .. gate-s5.json from reports_dir and generate summary.json + SUMMARY.md."""
    dest_dir = out_dir if out_dir is not None else reports_dir
    dest_dir.mkdir(parents=True, exist_ok=True)

    gate_ids = ("gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5")
    gates: dict[str, GateReport] = {}
    for gid in gate_ids:
        jp = reports_dir / f"{gid}.json"
        if not jp.exists():
            raise FileNotFoundError(f"Required gate JSON report missing: {jp}")
        gates[gid] = GateReport.from_dict(json.loads(jp.read_text(encoding="utf-8")))

    modes = {g.execution_mode for g in gates.values()}
    primary_mode = (
        ExecutionMode.LIVE_LLM_MEASURED
        if ExecutionMode.LIVE_LLM_MEASURED in modes
        else (
            ExecutionMode.MOCK_MECHANICS
            if ExecutionMode.MOCK_MECHANICS in modes
            else next(iter(modes))
        )
    )
    total_real_spend = sum(
        float(g.provenance.get("real_api_spend_usd", 0.0)) for g in gates.values()
    )
    model_ids = sorted({g.model_id for g in gates.values()})
    git_commit = next(
        (str(g.provenance.get("git_commit", "unknown")) for g in gates.values()),
        "unknown",
    )
    pricing_sha = next(
        (str(g.provenance.get("pricing_sha256", "unknown")) for g in gates.values()), "unknown"
    )

    chart_entries: list[dict[str, Any]] = []
    for ch in charts:
        rel_png = os.path.relpath(ch.png_path, dest_dir).replace("\\", "/")
        rel_svg = os.path.relpath(ch.svg_path, dest_dir).replace("\\", "/")
        chart_entries.append(
            {
                "name": ch.name,
                "png_path": rel_png,
                "svg_path": rel_svg,
                "execution_mode": ch.execution_mode,
            }
        )

    summary_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "execution_mode": primary_mode.value,
        "model_ids": model_ids,
        "real_api_spend_usd": total_real_spend,
        "git_commit": git_commit,
        "pricing_sha256": pricing_sha,
        "gates": {
            gid: {
                "title": g.title,
                "execution_mode": g.execution_mode.value,
                "model_id": g.model_id,
                "verdict": g.verdict.value,
                "verdict_detail": g.verdict_detail,
                "report_json": f"{gid}.json",
                "report_md": f"{gid}.md",
            }
            for gid, g in gates.items()
        },
        "charts": chart_entries,
    }

    summary_json_path = dest_dir / "summary.json"
    summary_md_path = dest_dir / "SUMMARY.md"
    summary_json_path.write_text(
        json.dumps(summary_payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    md_lines: list[str] = [
        f"# [{primary_mode.value}] swarm-bench Acceptance Summary",
        "",
        _banner_for(primary_mode),
        "",
        "## Gate Verdicts (S1-S5)",
        "",
        "| Gate | Title | Execution Mode | Verdict | Detail | Key Metrics | Report |",
        "|---|---|---|---|---|---|---|",
    ]
    for gid, g in gates.items():
        rel_md = os.path.relpath(reports_dir / f"{gid}.md", dest_dir).replace("\\", "/")
        md_lines.append(
            f"| {gid.upper()} | {g.title} | `{g.execution_mode.value}` | "
            f"`{g.verdict.value}` | `{g.verdict_detail}` | {_key_metric_note(g)} | "
            f"[{gid}.md]({rel_md}) |"
        )

    md_lines.extend(["", "## Charts", ""])
    for ce in chart_entries:
        md_lines.append(f"### {ce['name']} (`{ce['execution_mode']}`)")
        md_lines.append("")
        md_lines.append(f"![{ce['name']}]({ce['png_path']})")
        md_lines.append("")
        md_lines.append(f"- Vector version: [{ce['name']}.svg]({ce['svg_path']})")
        md_lines.append("")

    md_lines.extend(
        [
            "## Provenance",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Execution Mode | `{primary_mode.value}` |",
            f"| Model ID(s) | `{', '.join(model_ids)}` |",
            f"| Real API Spend (USD) | `{total_real_spend}` |",
            f"| Git Commit | `{git_commit}` |",
            f"| Pricing SHA-256 | `{pricing_sha}` |",
            f"| Track 2 (`netflow`) Seeds | `{list(NETFLOW_BENCHMARK_SEEDS)}` |",
            f"| Track 1 (`ressim`) Seeds | `{list(RESSIM_BENCHMARK_SEEDS)}` |",
            "",
        ]
    )

    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return summary_json_path, summary_md_path
