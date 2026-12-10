from __future__ import annotations

import ast
import json
import math
from pathlib import Path

from benchmarks.gates.gate_s1 import run_gate_s1
from benchmarks.gates.gate_s2 import run_gate_s2
from benchmarks.gates.gate_s3 import run_gate_s3
from benchmarks.gates.gate_s4 import evaluate_s4_head_to_head, run_gate_s4
from benchmarks.gates.gate_s5 import run_gate_s5
from benchmarks.gates.harness import (
    CheckClass,
    CheckStatus,
    GateReport,
    GateVerdict,
    aggregate_verdict,
    verify_json_md_parity,
    write_gate_report,
)
from benchmarks.gates.runner import build_gate_provenance, utc_now_iso

from swarmbench.arms import ArmConfig, MASGuidedArm, SASArm
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.scheduler.sensitivity import SensitivityTier


def test_gate_s1_passes_in_mock_mode_and_writes_parity_reports(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    work_dir = tmp_path / "work"
    rep = run_gate_s1(
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        reports_dir=reports_dir,
        work_dir=work_dir,
    )
    assert rep.verdict == GateVerdict.PASS
    assert rep.provenance["real_api_spend_usd"] == 0.0
    parity_errs = verify_json_md_parity(reports_dir / "gate-s1.json", reports_dir / "gate-s1.md")
    assert parity_errs == []


def test_gate_s2_passes_in_mock_mode_with_zero_corruption_on_proposed_arms(
    tmp_path: Path,
) -> None:
    reports_dir = tmp_path / "reports"
    work_dir = tmp_path / "work"
    rep = run_gate_s2(
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        reports_dir=reports_dir,
        work_dir=work_dir,
    )
    assert rep.verdict == GateVerdict.PASS
    assert rep.metrics["corruption_count_by_arm"]["MAS-TypedGate"] == 0
    assert rep.metrics["corruption_count_by_arm"]["MAS-Guided"] == 0
    assert "MAS-Prose" in rep.metrics["corruption_count_by_arm"]
    parity_errs = verify_json_md_parity(reports_dir / "gate-s2.json", reports_dir / "gate-s2.md")
    assert parity_errs == []


def test_gate_s3_runs_and_writes_valid_json_md_parity(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    work_dir = tmp_path / "work"
    rep = run_gate_s3(
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        reports_dir=reports_dir,
        work_dir=work_dir,
    )
    coord_chk = next(c for c in rep.checks if c.name == "coordination_token_reduction_pct")
    assert coord_chk.status == CheckStatus.PASS
    assert float(rep.metrics["coordination_token_reduction_pct"]) >= 0.60
    md_text = (reports_dir / "gate-s3.md").read_text(encoding="utf-8")
    assert ExecutionMode.MOCK_MECHANICS.value in md_text
    assert verify_json_md_parity(reports_dir / "gate-s3.json", reports_dir / "gate-s3.md") == []


def test_gate_s4_and_s5_run_all_5_seeds_3_tiers_with_paired_bootstrap_and_zero_overdrafts(
    tmp_path: Path,
) -> None:
    rep_s4 = run_gate_s4(
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        reports_dir=tmp_path / "reports",
        work_dir=tmp_path / "work_s4",
        track="netflow",
    )
    assert rep_s4.metrics["n_total_runs"] == 60
    assert rep_s4.execution_mode == ExecutionMode.MOCK_MECHANICS
    overdraft_s4 = next(c for c in rep_s4.checks if c.name == "zero_overdraft_all_runs")
    assert overdraft_s4.status == CheckStatus.PASS
    for tier in (BudgetTier.LOW, BudgetTier.MEDIUM, BudgetTier.HIGH):
        ci = rep_s4.metrics["paired_bootstrap"]["netflow"]["guided_minus_sas"][tier.value]
        for field in ("ci_low", "ci_high", "mean_diff", "median_diff", "iqr_diff"):
            assert math.isfinite(float(ci[field]))
    assert (
        verify_json_md_parity(
            tmp_path / "reports" / "gate-s4.json",
            tmp_path / "reports" / "gate-s4.md",
        )
        == []
    )

    rep_s5 = run_gate_s5(
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        reports_dir=tmp_path / "reports",
        work_dir=tmp_path / "work_s5",
        track="netflow",
    )
    assert rep_s5.execution_mode == ExecutionMode.MOCK_MECHANICS
    adj_chk = next(c for c in rep_s5.checks if c.name == "zero_adjoint_calls_enforced")
    assert adj_chk.status == CheckStatus.PASS
    assert rep_s5.metrics["total_adjoint_calls"] == 0
    overdraft_s5 = next(c for c in rep_s5.checks if c.name == "zero_overdraft_all_runs")
    assert overdraft_s5.status == CheckStatus.PASS
    assert (
        verify_json_md_parity(
            tmp_path / "reports" / "gate-s5.json",
            tmp_path / "reports" / "gate-s5.md",
        )
        == []
    )


def test_gate_s4_emits_fail_sas_wins_honestly_when_sas_beats_guided(tmp_path: Path) -> None:
    sas_wins_scores = {
        BudgetTier.LOW: {101: 50.0, 102: 52.0, 103: 51.0, 104: 53.0, 105: 49.0},
        BudgetTier.MEDIUM: {101: 82.0, 102: 85.0, 103: 80.0, 104: 84.0, 105: 83.0},
        BudgetTier.HIGH: {101: 86.0, 102: 88.0, 103: 85.0, 104: 87.0, 105: 86.0},
    }
    guided_loses_scores = {
        BudgetTier.LOW: {101: 45.0, 102: 48.0, 103: 46.0, 104: 47.0, 105: 44.0},
        BudgetTier.MEDIUM: {101: 78.0, 102: 81.0, 103: 79.0, 104: 80.0, 105: 82.0},
        BudgetTier.HIGH: {101: 81.0, 102: 84.0, 103: 80.0, 104: 82.0, 105: 83.0},
    }
    prose_scores = {
        BudgetTier.LOW: {101: 30.0, 102: 31.0, 103: 29.0, 104: 30.0, 105: 28.0},
        BudgetTier.MEDIUM: {101: 40.0, 102: 41.0, 103: 42.0, 104: 40.0, 105: 39.0},
        BudgetTier.HIGH: {101: 45.0, 102: 46.0, 103: 44.0, 104: 45.0, 105: 43.0},
    }

    checks_fail, ci_fail = evaluate_s4_head_to_head(
        guided_scores=guided_loses_scores,
        sas_scores=sas_wins_scores,
        prose_scores=prose_scores,
    )
    verdict_fail, detail_fail = aggregate_verdict(checks_fail)
    assert verdict_fail == GateVerdict.FAIL
    assert detail_fail == "FAIL (SAS_WINS)"

    out_dir = tmp_path / "sas_wins"
    rep_fail = GateReport(
        gate_id="gate-s4",
        title="[MOCK_MECHANICS] Gate S4 — Synthetic SAS_WINS Verification",
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        verdict=verdict_fail,
        verdict_detail=detail_fail,
        checks=checks_fail,
        metrics={"paired_bootstrap": ci_fail},
        provenance=build_gate_provenance(
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            real_api_spend_usd=0.0,
        ),
        generated_utc=utc_now_iso(),
    )
    j_path, m_path = write_gate_report(rep_fail, out_dir)
    assert json.loads(j_path.read_text(encoding="utf-8"))["verdict_detail"] == "FAIL (SAS_WINS)"
    assert "FAIL (SAS_WINS)" in m_path.read_text(encoding="utf-8")

    # Marginal positive-mean case where 95% CI includes 0 -> PASS WITH DIFFICULTY
    noisy_guided = {
        BudgetTier.LOW: {101: 52.0, 102: 51.0, 103: 50.0, 104: 49.0, 105: 53.0},
        BudgetTier.MEDIUM: {101: 86.0, 102: 88.0, 103: 75.0, 104: 87.0, 105: 80.0},
        BudgetTier.HIGH: {101: 90.0, 102: 91.0, 103: 78.0, 104: 90.0, 105: 84.0},
    }
    checks_marg, _ = evaluate_s4_head_to_head(
        guided_scores=noisy_guided,
        sas_scores=sas_wins_scores,
        prose_scores=prose_scores,
    )
    med_chk = next(
        c
        for c in checks_marg
        if c.name == "guided_beats_sas_medium" and c.check_class == CheckClass.CALIBRATE
    )
    assert med_chk.status == CheckStatus.MARGINAL
    verdict_marg, _ = aggregate_verdict(checks_marg)
    assert verdict_marg == GateVerdict.PASS_WITH_DIFFICULTY


def test_seed_isolation_no_test_seeds_in_arms_llm_or_scheduler() -> None:
    forbidden_seeds = {101, 102, 103, 104, 105, 201, 202, 203, 204, 205}
    forbidden_attrs = {"_instance", "ground_truth", "true_conductances"}
    roots = [
        Path("src/swarmbench/arms"),
        Path("src/swarmbench/llm"),
        Path("src/swarmbench/scheduler"),
    ]
    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, int):
                    if not isinstance(node.value, bool):
                        assert node.value not in forbidden_seeds, (
                            f"Benchmark seed literal {node.value} leaked into {py_file}"
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "instances" not in alias.name, (
                            f"Forbidden instances import in {py_file}: {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "instances" not in mod, (
                        f"Forbidden instances import in {py_file}: {mod}"
                    )
                elif isinstance(node, ast.Attribute):
                    assert node.attr not in forbidden_attrs, (
                        f"Forbidden private/ground-truth attribute {node.attr!r} in {py_file}"
                    )

    # Execute SAS and MAS-Guided-T1 on held-out unseen seed 9001 at LOW tier
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    cap = get_budget_cap("netflow", BudgetTier.LOW)

    for arm_cls, arm_name in (
        (SASArm, ArmName.SAS),
        (MASGuidedArm, ArmName.MAS_GUIDED_T1),
    ):
        env = NetFlowEnv(seed=9001)
        ledger = BudgetLedger(cap=cap, pricing=pricing, execution_mode=ExecutionMode.MOCK_MECHANICS)
        llm = MockLLMClient(seed=9001, pricing=pricing)
        runner = (
            arm_cls(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT)
            if arm_cls is MASGuidedArm
            else arm_cls()
        )
        res = runner.run(
            env,
            llm,
            ledger,
            ArmConfig(
                arm_name=arm_name,
                model_id=DEFAULT_MOCK_MODEL_ID,
                temperature=0.0,
                budget_tier=BudgetTier.LOW,
                budget_cap=cap,
                execution_mode=ExecutionMode.MOCK_MECHANICS,
            ),
        )
        assert not res.budget_snapshot.overdraft_detected
        assert res.budget_snapshot.spent_usd <= cap.max_usd
        assert res.budget_snapshot.spent_solver_units <= cap.max_solver_units
        if arm_name == ArmName.MAS_GUIDED_T1:
            assert res.corrupted_commits == 0
