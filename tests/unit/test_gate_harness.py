from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from benchmarks.gates.harness import (
    CheckClass,
    CheckStatus,
    GateCheck,
    GateReport,
    GateVerdict,
    aggregate_verdict,
    paired_bootstrap_ci,
    paired_bootstrap_ci_by_seed,
    summarize_distribution,
    verify_json_md_parity,
    write_gate_report,
)

from swarmbench.config import ExecutionMode


def test_aggregate_verdict_fail_closed_and_sas_wins() -> None:
    # FIXED failure -> FAIL
    verdict, detail = aggregate_verdict(
        (
            GateCheck(
                "overdraft",
                CheckClass.FIXED,
                CheckStatus.FAIL,
                "0",
                1,
                verdict_tag="BUDGET_OVERDRAFT",
            ),
            GateCheck("margin", CheckClass.CALIBRATE, CheckStatus.PASS, ">0", 1.0),
        )
    )
    assert verdict == GateVerdict.FAIL
    assert detail == "FAIL (BUDGET_OVERDRAFT)"

    # CALIBRATE failure with SAS_WINS -> FAIL (SAS_WINS)
    verdict2, detail2 = aggregate_verdict(
        (
            GateCheck("overdraft", CheckClass.FIXED, CheckStatus.PASS, "0", 0),
            GateCheck(
                "s4_head_to_head",
                CheckClass.CALIBRATE,
                CheckStatus.FAIL,
                ">0",
                -2.5,
                verdict_tag="SAS_WINS",
            ),
        )
    )
    assert verdict2 == GateVerdict.FAIL
    assert detail2 == "FAIL (SAS_WINS)"

    # Marginal CALIBRATE -> PASS WITH DIFFICULTY
    verdict3, detail3 = aggregate_verdict(
        (
            GateCheck("overdraft", CheckClass.FIXED, CheckStatus.PASS, "0", 0),
            GateCheck("targeting", CheckClass.CALIBRATE, CheckStatus.MARGINAL, ">=0.7", 0.68),
        )
    )
    assert verdict3 == GateVerdict.PASS_WITH_DIFFICULTY
    assert detail3 == "PASS WITH DIFFICULTY"

    # SKIPPED optional ressim track + passing required checks -> PASS
    verdict4, detail4 = aggregate_verdict(
        (
            GateCheck("netflow_parity", CheckClass.FIXED, CheckStatus.PASS, "0", 0),
            GateCheck(
                "ressim_track",
                CheckClass.FIXED,
                CheckStatus.SKIPPED,
                "installed",
                "skipped",
                verdict_tag="RESSIM_NOT_INSTALLED",
            ),
        )
    )
    assert verdict4 == GateVerdict.PASS
    assert detail4 == "PASS"


def test_paired_bootstrap_ci_determinism_and_correctness() -> None:
    rng = np.random.default_rng(42)
    y = rng.normal(loc=50.0, scale=5.0, size=30)
    x = y + rng.normal(loc=5.0, scale=1.0, size=30)

    r1 = paired_bootstrap_ci(x.tolist(), y.tolist(), seed=12345)
    r2 = paired_bootstrap_ci(x.tolist(), y.tolist(), seed=12345)
    assert r1 == r2
    assert r1.ci_low > 0.0
    assert abs(r1.mean_diff - 5.0) < 0.5

    identical = paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert identical.ci_low == 0.0
    assert identical.ci_high == 0.0

    summary = summarize_distribution([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary.iqr == pytest.approx(summary.q75 - summary.q25, abs=1e-12)


def test_write_gate_report_and_roundtrip_parity(tmp_path: Path) -> None:
    checks = (
        GateCheck("zero_overdraft", CheckClass.FIXED, CheckStatus.PASS, "0", 0),
        GateCheck("replay_exact", CheckClass.FIXED, CheckStatus.PASS, "True", True),
    )
    verdict, detail = aggregate_verdict(checks)
    report = GateReport(
        gate_id="gate-s1",
        title="Budget & Replay Integrity",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id="mock-frontier-v1",
        verdict=verdict,
        verdict_detail=detail,
        checks=checks,
        metrics={"runs": 5},
        provenance={
            "git_commit": "abc123",
            "pricing_sha256": "deadbeef",
            "real_api_spend_usd": 0.0,
        },
        generated_utc="2026-12-10T00:00:00+00:00",
    )
    json_path, md_path = write_gate_report(report, tmp_path)
    loaded = GateReport.from_dict(__import__("json").loads(json_path.read_text(encoding="utf-8")))
    assert loaded == report
    assert verify_json_md_parity(json_path, md_path) == []


def test_paired_bootstrap_rejects_mismatched_empty_or_nan() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0, float("inf")], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_bootstrap_ci_by_seed({101: 1.0, 102: 2.0}, {101: 1.0, 103: 2.0})

    # Verify seed alignment regardless of insertion order
    a = {103: 13.0, 101: 11.0, 102: 12.0}
    b = {102: 10.0, 103: 11.0, 101: 9.0}
    res = paired_bootstrap_ci_by_seed(a, b)
    assert res.per_pair_diffs == pytest.approx((2.0, 2.0, 2.0), abs=1e-12)
