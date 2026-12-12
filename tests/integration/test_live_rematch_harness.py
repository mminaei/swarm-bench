"""Task 25: integration tests for live-rematch harness, cost guard, and $0 replay audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.gates.harness.claims import scan_markdown_for_unsupported_claims
from benchmarks.live.rematch import (
    CostGuardError,
    RematchConfig,
    audit_run_replay,
    run_live_rematch,
)
from benchmarks.live.stats import LIVE_HEADLINE_VERDICTS

from swarmbench.cli import main
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    ArmName,
    BudgetTier,
    ExecutionMode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_live_rematch_cli_mock_dry_run_produces_full_schema_and_honest_labels(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "rematch_dry_run"
    # 2 arms x 2 seeds (101 spec + 301 heldout) x 2 replicates = 8 MEDIUM runs -> worst case $2.00
    rc = main(
        [
            "live-rematch",
            "--mode",
            "mock",
            "--model",
            DEFAULT_MOCK_MODEL_ID,
            "--arms",
            "SAS",
            "MAS-Guided-T1",
            "--tier",
            "MEDIUM",
            "--seeds",
            "101,102",
            "--replicates",
            "2",
            "--max-total-usd",
            "2.00",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary_json = out_dir / "summary.json"
    summary_md = out_dir / "summary.md"
    assert summary_json.is_file()
    assert summary_md.is_file()

    # Verify directory layout: <out>/<tier>/s<seed>/r<k>/<arm>/
    for seed in (101, 102):
        for rep in (1, 2):
            for arm in ("SAS", "MAS-Guided-T1"):
                r_dir = out_dir / "MEDIUM" / f"s{seed}" / f"r{rep}" / arm
                assert (r_dir / "config.json").is_file()
                assert (r_dir / "traces.jsonl").is_file()
                assert (r_dir / "ledger.jsonl").is_file()
                assert (r_dir / "provenance.json").is_file()

    data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert next(iter(data.keys())) == "preregistered_decision_rule"
    assert data["execution_mode"] == ExecutionMode.MOCK_MECHANICS.value
    assert data["model_id"] == DEFAULT_MOCK_MODEL_ID
    assert data["provenance"]["real_api_spend_usd"] == 0.0
    assert len(data["provenance"]["git_commit"]) >= 7
    assert isinstance(data["provenance"]["git_dirty"], bool)
    assert len(data["provenance"]["pricing_sha256"]) == 64

    assert data["cost_guard"]["planned_runs"] == 8
    assert data["cost_guard"]["completed_runs"] == 8
    assert data["cost_guard"]["worst_case_usd"] == pytest.approx(2.00)
    assert data["cost_guard"]["stopped_early"] is False
    assert data["integrity"]["total_overdrafts"] == 0
    assert data["integrity"]["all_replays_verified"] is True
    assert data["integrity"]["replay_verified_runs"] == 8

    med = data["tiers"]["MEDIUM"]["spec_seeds"]
    comp = med["paired_comparisons"]["MAS-Guided-T1_minus_SAS"]
    assert comp["verdict"] in LIVE_HEADLINE_VERDICTS
    for arm in ("SAS", "MAS-Guided-T1"):
        eff = med["arms"][arm]["efficiency"]
        assert "mean_spent_usd" in eff
        assert "mean_stranded_usd_at_stop" in eff
        assert "stop_reasons" in eff
        assert "total_compactions" in eff

    # Pre-registered rule section appears strictly before Results in summary.md
    md_text = summary_md.read_text(encoding="utf-8")
    assert md_text.index("## Pre-Registered Decision Rule") < md_text.index(
        "## Results by Budget Tier"
    )
    reports_dir = REPO_ROOT / "benchmarks" / "reports"
    assert scan_markdown_for_unsupported_claims(summary_md, reports_dir) == []


def test_cost_guard_refuses_below_worst_case_and_stops_cleanly_mid_run(
    tmp_path: Path,
) -> None:
    # 1. Pre-flight refusal: 8 MEDIUM runs require $2.00 worst-case; $1.99 must refuse cleanly
    refused_dir = tmp_path / "refused"
    with pytest.raises(CostGuardError):
        run_live_rematch(
            RematchConfig(
                arms=(ArmName.SAS, ArmName.MAS_GUIDED_T1),
                tiers=(BudgetTier.MEDIUM,),
                seeds=(101, 102),
                heldout_seeds=(),
                replicates=2,
                track="netflow",
                execution_mode=ExecutionMode.MOCK_MECHANICS,
                model_id=DEFAULT_MOCK_MODEL_ID,
                temperature=0.0,
                max_total_usd=1.99,
                out_dir=refused_dir,
            )
        )
    assert not refused_dir.exists()

    rc_cli = main(
        [
            "live-rematch",
            "--mode",
            "mock",
            "--arms",
            "SAS",
            "MAS-Guided-T1",
            "--tier",
            "MEDIUM",
            "--seeds",
            "101,102",
            "--replicates",
            "2",
            "--max-total-usd",
            "1.99",
            "--out",
            str(refused_dir),
        ]
    )
    assert rc_cli == 2
    assert not refused_dir.exists()

    # 2. Mid-run cumulative spend guard when strict_worst_case_guard=False:
    # 4 MEDIUM runs ($0.25 cap each), cumulative budget $0.40 -> stops after 1 run (~$0.23 spent,
    # next run's $0.25 cap would push worst-case cumulative spend to $0.48 > $0.40).
    mid_dir = tmp_path / "mid_stop"
    res = run_live_rematch(
        RematchConfig(
            arms=(ArmName.SAS, ArmName.MAS_GUIDED_T1),
            tiers=(BudgetTier.MEDIUM,),
            seeds=(101, 102),
            heldout_seeds=(),
            replicates=1,
            track="netflow",
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            max_total_usd=0.40,
            out_dir=mid_dir,
            strict_worst_case_guard=False,
        )
    )
    cg = res.payload["cost_guard"]
    assert cg["stopped_early"] is True
    assert 1 <= cg["completed_runs"] < cg["planned_runs"]
    assert cg["cumulative_billed_usd"] <= 0.40


def test_zero_dollar_replay_audit_against_existing_t21_live_directory() -> None:
    t21_dir = REPO_ROOT / "runs" / "live_5seed_t21"
    summary_path = t21_dir / "summary.json"
    if not summary_path.is_file():
        pytest.skip("runs/live_5seed_t21 not present in workspace")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for arm_str in ("SAS", "MAS-Guided-T1"):
        run_dir = t21_dir / "s101" / arm_str
        expected = summary["per_seed"]["101"][arm_str]
        audit = audit_run_replay(
            run_dir,
            expected_state_hash=str(expected["final_state_hash"]),
            expected_composite=float(expected["composite_score"]),
            expected_spent_usd=float(expected["spent_usd"]),
        )
        assert audit.passed is True, f"Replay audit failed on {run_dir}: {audit.mismatches}"
        assert audit.real_api_spend_usd == 0.0
