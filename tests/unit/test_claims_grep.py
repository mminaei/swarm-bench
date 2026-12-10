from __future__ import annotations

from pathlib import Path

from benchmarks.gates.harness import (
    CheckClass,
    CheckStatus,
    GateCheck,
    GateReport,
    GateVerdict,
    run_honesty_firewall,
    scan_markdown_for_unsupported_claims,
    verify_json_md_parity,
    write_gate_report,
)

from swarmbench.config import ExecutionMode

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_repo_passes_honesty_firewall() -> None:
    assert run_honesty_firewall(REPO_ROOT) == []


def test_firewall_catches_suppressed_sas_wins(tmp_path: Path) -> None:
    report = GateReport(
        gate_id="gate-s4",
        title="Matched-Budget Head-to-Head",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id="mock-frontier-v1",
        verdict=GateVerdict.FAIL,
        verdict_detail="FAIL (SAS_WINS)",
        checks=(
            GateCheck(
                "s4_medium_tier",
                CheckClass.CALIBRATE,
                CheckStatus.FAIL,
                ">0",
                -3.0,
                verdict_tag="SAS_WINS",
            ),
        ),
        metrics={},
        provenance={"real_api_spend_usd": 0.0},
        generated_utc="2026-12-10T00:00:00+00:00",
    )
    json_path, md_path = write_gate_report(report, tmp_path)
    tampered = md_path.read_text(encoding="utf-8").replace("FAIL (SAS_WINS)", "PASS")
    md_path.write_text(tampered, encoding="utf-8")

    violations = verify_json_md_parity(json_path, md_path)
    assert violations
    assert any("SAS_WINS" in v.message or "SAS_WINS" in v.rule_id for v in violations)


def test_firewall_catches_mock_disguised_as_live(tmp_path: Path) -> None:
    report = GateReport(
        gate_id="gate-s4",
        title="Matched-Budget Head-to-Head",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id="mock-frontier-v1",
        verdict=GateVerdict.PASS,
        verdict_detail="PASS",
        checks=(GateCheck("s4_check", CheckClass.CALIBRATE, CheckStatus.PASS, ">0", 1.0),),
        metrics={},
        provenance={"real_api_spend_usd": 0.0},
        generated_utc="2026-12-10T00:00:00+00:00",
    )
    json_path, md_path = write_gate_report(report, tmp_path)
    md_path.write_text(
        md_path.read_text(encoding="utf-8")
        + "\nLIVE_LLM_MEASURED: live LLM results prove MAS-Guided beats SAS.\n",
        encoding="utf-8",
    )

    parity_violations = verify_json_md_parity(json_path, md_path)
    claim_violations = scan_markdown_for_unsupported_claims(md_path, tmp_path)
    assert any(v.rule_id == "MOCK_DISGUISED_AS_LIVE" for v in parity_violations)
    assert claim_violations


def test_firewall_catches_numeric_drift_between_json_and_md(tmp_path: Path) -> None:
    report = GateReport(
        gate_id="gate-s3",
        title="Coordination Efficiency",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id="mock-frontier-v1",
        verdict=GateVerdict.PASS,
        verdict_detail="PASS",
        checks=(GateCheck("coord_reduction", CheckClass.FIXED, CheckStatus.PASS, ">=0.6", 0.72),),
        metrics={},
        provenance={"real_api_spend_usd": 0.0},
        generated_utc="2026-12-10T00:00:00+00:00",
    )
    json_path, md_path = write_gate_report(report, tmp_path)
    md_path.write_text(
        md_path.read_text(encoding="utf-8").replace("0.72", "0.91"),
        encoding="utf-8",
    )

    violations = verify_json_md_parity(json_path, md_path)
    assert any(v.rule_id == "CHECK_ROW_DRIFT" for v in violations)


def test_firewall_catches_fake_ressim_pass(tmp_path: Path) -> None:
    report = GateReport(
        gate_id="gate-s4",
        title="Matched-Budget Head-to-Head",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id="mock-frontier-v1",
        verdict=GateVerdict.PASS,
        verdict_detail="PASS",
        checks=(
            GateCheck(
                "ressim_track",
                CheckClass.FIXED,
                CheckStatus.SKIPPED,
                "installed",
                "skipped",
                verdict_tag="RESSIM_NOT_INSTALLED",
            ),
        ),
        metrics={},
        provenance={"real_api_spend_usd": 0.0},
        generated_utc="2026-12-10T00:00:00+00:00",
    )
    write_gate_report(report, tmp_path)
    fake_summary = tmp_path / "SUMMARY.md"
    fake_summary.write_text("# Summary\nressim track: PASS\n", encoding="utf-8")

    violations = scan_markdown_for_unsupported_claims(fake_summary, tmp_path)
    assert any(v.rule_id == "FAKE_RESSIM_PASS" for v in violations)
