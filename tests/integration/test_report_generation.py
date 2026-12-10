from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import pytest
from benchmarks.gates.harness import (
    CheckClass,
    CheckStatus,
    GateCheck,
    GateReport,
    GateVerdict,
    run_honesty_firewall,
    verify_json_md_parity,
)
from benchmarks.reports import generate_all_charts, generate_summary_report

from swarmbench.cli import main
from swarmbench.config import DEFAULT_MOCK_MODEL_ID, ExecutionMode

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_end_to_end_cli_mock_gates_and_report_generation(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "reports"
    rc_gate = main(
        [
            "gate",
            "--gate",
            "all",
            "--mode",
            "mock",
            "--out",
            str(out_dir),
            "--work-dir",
            str(work_dir),
        ]
    )
    assert rc_gate == 0

    rc_report = main(
        [
            "report",
            "--reports-dir",
            str(out_dir),
            "--out",
            str(out_dir),
        ]
    )
    assert rc_report == 0

    gate_verdicts: dict[str, str] = {}
    for gid in ("gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"):
        jp = out_dir / f"{gid}.json"
        mp = out_dir / f"{gid}.md"
        assert jp.exists()
        assert mp.exists()
        assert verify_json_md_parity(jp, mp) == []
        gate_verdicts[gid] = json.loads(jp.read_text(encoding="utf-8"))["verdict_detail"]

    summary_json = out_dir / "summary.json"
    summary_md = out_dir / "SUMMARY.md"
    assert summary_json.exists()
    assert summary_md.exists()

    summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary_data["real_api_spend_usd"] == 0.0
    assert summary_data["execution_mode"] == ExecutionMode.MOCK_MECHANICS.value
    summary_md_text = summary_md.read_text(encoding="utf-8")
    assert ExecutionMode.MOCK_MECHANICS.value in summary_md_text

    for gid, expected_detail in gate_verdicts.items():
        assert summary_data["gates"][gid]["verdict_detail"] == expected_detail
        assert expected_detail in summary_md_text

    charts_dir = out_dir / "charts"
    for name in ("pareto_score_vs_usd", "state_corruption_rate", "coordination_token_share"):
        png_path = charts_dir / f"{name}.png"
        svg_path = charts_dir / f"{name}.svg"
        assert png_path.exists()
        assert svg_path.exists()
        png_bytes = png_path.read_bytes()
        assert len(png_bytes) > 1024
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        svg_text = svg_path.read_text(encoding="utf-8")
        assert len(svg_text) > 1024
        assert ExecutionMode.MOCK_MECHANICS.value in svg_text
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")


def test_generated_repo_reports_pass_honesty_firewall() -> None:
    reports_dir = REPO_ROOT / "benchmarks" / "reports"
    if not (reports_dir / "gate-s1.json").exists():
        pytest.skip("Repository validation reports not yet generated")
    violations = run_honesty_firewall(REPO_ROOT)
    assert violations == []


def test_report_generator_fails_fast_when_gate_json_missing(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_reports"
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError):
        generate_all_charts(empty_dir, tmp_path / "charts")


def test_summary_preserves_fail_sas_wins_verbatim(tmp_path: Path) -> None:
    reports_dir = tmp_path / "syn_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    gate_ids: tuple[Literal["gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"], ...] = (
        "gate-s1",
        "gate-s2",
        "gate-s3",
        "gate-s4",
        "gate-s5",
    )
    for gid in gate_ids:
        is_s4 = gid == "gate-s4"
        verdict = GateVerdict.FAIL if is_s4 else GateVerdict.PASS
        detail = "FAIL (SAS_WINS)" if is_s4 else "PASS"
        rep = GateReport(
            gate_id=gid,
            title=f"[MOCK_MECHANICS] Synthetic {gid}",
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            verdict=verdict,
            verdict_detail=detail,
            checks=(
                GateCheck(
                    name="synthetic_check",
                    check_class=CheckClass.CALIBRATE if is_s4 else CheckClass.FIXED,
                    status=CheckStatus.FAIL if is_s4 else CheckStatus.PASS,
                    threshold=">0",
                    measured=-1.0 if is_s4 else 1.0,
                    verdict_tag="SAS_WINS" if is_s4 else None,
                ),
            ),
            metrics={"n_total_runs": 1},
            provenance={"real_api_spend_usd": 0.0, "git_commit": "abc", "pricing_sha256": "xyz"},
            generated_utc="2026-12-10T00:00:00Z",
        )
        (reports_dir / f"{gid}.json").write_text(
            json.dumps(rep.to_dict(), indent=2), encoding="utf-8"
        )
        (reports_dir / f"{gid}.md").write_text(f"# {gid}\n\n{detail}\n", encoding="utf-8")

    s_json, s_md = generate_summary_report(reports_dir, ())
    payload = json.loads(s_json.read_text(encoding="utf-8"))
    assert payload["gates"]["gate-s4"]["verdict"] == "FAIL"
    assert payload["gates"]["gate-s4"]["verdict_detail"] == "FAIL (SAS_WINS)"
    md_text = s_md.read_text(encoding="utf-8")
    assert "FAIL (SAS_WINS)" in md_text
