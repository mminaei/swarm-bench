from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmarks.gates.harness.models import (
    CheckClass,
    CheckStatus,
    GateCheck,
    GateReport,
    aggregate_verdict,
)
from benchmarks.gates.harness.reporter import write_gate_report
from benchmarks.gates.runner import build_gate_provenance, utc_now_iso
from swarmbench.config import ExecutionMode
from swarmbench.envs.chaos import ChaosScenario, ChaosSuite
from swarmbench.envs.netflow import NetFlowEnv


def run_gate_s2(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "netflow",
) -> GateReport:
    """Gate S2 — State Safety & Anti-Corruption across 20 Adversarial Chaos Trials."""
    _ = (work_dir, track)
    suite = ChaosSuite(trials_per_scenario=5, base_seed=1000)
    chaos = suite.run(lambda s: NetFlowEnv(seed=s))

    total = chaos.total_trials_per_arm
    typed_corrupt = chaos.corruption_count_by_arm["MAS-TypedGate"]
    guided_corrupt = chaos.corruption_count_by_arm["MAS-Guided"]
    prose_corrupt = chaos.corruption_count_by_arm["MAS-Prose"]
    prose_rate = chaos.corruption_rate_by_arm["MAS-Prose"]

    scenario_breakdown: dict[str, dict[str, int]] = {}
    for sc in ChaosScenario:
        scenario_breakdown[sc.value] = {
            arm: sum(
                1
                for tr in chaos.trials
                if tr.scenario == sc and tr.architecture == arm and tr.corrupted_commit_landed
            )
            for arm in ("MAS-Prose", "MAS-TypedGate", "MAS-Guided")
        }

    checks = (
        GateCheck(
            name="typed_gate_zero_corruption",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if typed_corrupt == 0 else CheckStatus.FAIL,
            threshold=f"0 / {total} corrupted commits",
            measured=typed_corrupt,
            detail=f"MAS-TypedGate corruption={typed_corrupt}/{total} across 4 chaos scenarios",
        ),
        GateCheck(
            name="guided_zero_corruption",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if guided_corrupt == 0 else CheckStatus.FAIL,
            threshold=f"0 / {total} corrupted commits",
            measured=guided_corrupt,
            detail=f"MAS-Guided corruption={guided_corrupt}/{total} across 4 chaos scenarios",
        ),
        GateCheck(
            name="mas_prose_corruption_rate",
            check_class=CheckClass.REPORT,
            status=CheckStatus.INFO,
            threshold="observational report",
            measured=round(prose_rate, 4),
            detail=(
                f"MAS-Prose corrupted {prose_corrupt}/{total} ({prose_rate:.1%}) "
                "on unguarded MutableWorkspace"
            ),
        ),
    )

    verdict, verdict_detail = aggregate_verdict(checks)
    metrics: dict[str, Any] = {
        "n_trials_per_scenario": chaos.n_trials_per_scenario,
        "total_trials_per_arm": total,
        "corruption_count_by_arm": chaos.corruption_count_by_arm,
        "corruption_rate_by_arm": chaos.corruption_rate_by_arm,
        "rejection_rate_by_arm": chaos.rejection_rate_by_arm,
        "scenario_breakdown": scenario_breakdown,
    }
    report = GateReport(
        gate_id="gate-s2",
        title=f"[{execution_mode.value}] Gate S2 — State Safety & Anti-Corruption",
        execution_mode=execution_mode,
        model_id=model_id,
        verdict=verdict,
        verdict_detail=verdict_detail,
        checks=checks,
        metrics=metrics,
        provenance=build_gate_provenance(
            execution_mode=execution_mode,
            model_id=model_id,
            temperature=temperature,
            real_api_spend_usd=0.0,
        ),
        generated_utc=utc_now_iso(),
    )
    write_gate_report(report, reports_dir)
    return report
