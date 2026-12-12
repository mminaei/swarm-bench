from __future__ import annotations

import math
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
from benchmarks.gates.harness.stats import summarize_distribution
from benchmarks.gates.runner import build_gate_provenance, execute_arm_run, utc_now_iso
from swarmbench.arms import ArmRunResult
from swarmbench.arms.turns import count_stop_reasons
from swarmbench.config import (
    NETFLOW_BENCHMARK_SEEDS,
    ArmName,
    BudgetTier,
    ExecutionMode,
)


def run_gate_s3(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "netflow",
) -> GateReport:
    """Gate S3 — Coordination Efficiency & Scheduler Targeting across seeds 101..105."""
    _ = track
    arms = (ArmName.MAS_PROSE, ArmName.MAS_TYPED_GATE, ArmName.MAS_GUIDED_T1)
    runs_by_arm: dict[ArmName, list[ArmRunResult]] = {a: [] for a in arms}
    real_spend = 0.0
    overdraft_ok = True

    for seed in NETFLOW_BENCHMARK_SEEDS:
        for arm in arms:
            r_dir = work_dir / f"s{seed}_{arm.value}"
            res, _ = execute_arm_run(
                arm_name=arm,
                track="netflow",
                seed=seed,
                tier=BudgetTier.MEDIUM,
                execution_mode=execution_mode,
                model_id=model_id,
                run_dir=r_dir,
                temperature=temperature,
            )
            runs_by_arm[arm].append(res)
            real_spend += res.budget_snapshot.real_api_spend_usd
            snap = res.budget_snapshot
            if (
                snap.overdraft_detected
                or snap.spent_usd > snap.max_usd
                or snap.spent_solver_units > snap.max_solver_units
            ):
                overdraft_ok = False

    prose_shares = [r.coordination_token_share for r in runs_by_arm[ArmName.MAS_PROSE]]
    typed_shares = [r.coordination_token_share for r in runs_by_arm[ArmName.MAS_TYPED_GATE]]
    guided_shares = [r.coordination_token_share for r in runs_by_arm[ArmName.MAS_GUIDED_T1]]

    mean_prose = sum(prose_shares) / len(prose_shares)
    mean_typed = sum(typed_shares) / len(typed_shares)
    mean_guided = sum(guided_shares) / len(guided_shares)

    if mean_prose <= 0.0 or mean_typed <= 0.0:
        reduction = 0.0
        coord_ok = False
    else:
        reduction = 1.0 - (mean_typed / mean_prose)
        coord_ok = reduction >= 0.60

    top_half_shares: list[float] = []
    per_seed_top_share: dict[str, float] = {}
    for res in runs_by_arm[ArmName.MAS_GUIDED_T1]:
        sens = res.initial_branch_sensitivities
        if sens:
            ranked = sorted(sens.keys(), key=lambda b: (-sens[b], b))
            top_k = math.ceil(len(ranked) / 2)
            top_ids = set(ranked[:top_k])
            worker_total = sum(res.branch_solver_units.get(b, 0.0) for b in ranked)
            top_spent = sum(res.branch_solver_units.get(b, 0.0) for b in top_ids)
            share = (top_spent / worker_total) if worker_total > 0.0 else 0.0
        else:
            share = 0.0
        top_half_shares.append(share)
        per_seed_top_share[str(res.seed)] = share

    mean_top_share = sum(top_half_shares) / len(top_half_shares)
    sched_ok = mean_top_share >= 0.70

    checks = (
        GateCheck(
            name="coordination_token_reduction_pct",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if coord_ok else CheckStatus.FAIL,
            threshold=">= 0.60 (non-zero symmetric numerator & denominator)",
            measured=round(reduction, 4),
            detail=(
                f"mean MAS-Prose share={mean_prose:.4f}, MAS-TypedGate share={mean_typed:.4f}, "
                f"MAS-Guided-T1 share={mean_guided:.4f}, reduction={reduction:.1%}"
            ),
        ),
        GateCheck(
            name="scheduler_top_half_solver_share",
            check_class=CheckClass.CALIBRATE,
            status=CheckStatus.PASS if sched_ok else CheckStatus.FAIL,
            threshold=">= 0.70",
            measured=round(mean_top_share, 4),
            detail=(
                f"Mean top-half worker solver share across seeds 101..105 = {mean_top_share:.1%} "
                f"(per-seed={ {k: round(v, 3) for k, v in per_seed_top_share.items()} })"
            ),
        ),
        GateCheck(
            name="zero_overdraft",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if overdraft_ok else CheckStatus.FAIL,
            threshold="<= 1.00 * cap",
            measured=overdraft_ok,
            detail="Checked all 15 Gate S3 runs against USD and SU caps",
        ),
    )

    verdict, verdict_detail = aggregate_verdict(checks)
    prose_sum = summarize_distribution(prose_shares)
    typed_sum = summarize_distribution(typed_shares)
    top_sum = summarize_distribution(top_half_shares)

    metrics: dict[str, Any] = {
        "seeds": list(NETFLOW_BENCHMARK_SEEDS),
        "tier": BudgetTier.MEDIUM.value,
        "coordination_share": {
            ArmName.MAS_PROSE.value: {
                "mean": prose_sum.mean,
                "median": prose_sum.median,
                "iqr": prose_sum.iqr,
            },
            ArmName.MAS_TYPED_GATE.value: {
                "mean": typed_sum.mean,
                "median": typed_sum.median,
                "iqr": typed_sum.iqr,
            },
            ArmName.MAS_GUIDED_T1.value: {"mean": mean_guided},
        },
        "coordination_token_reduction_pct": reduction,
        "scheduler_top_half_solver_share": {
            "mean": top_sum.mean,
            "median": top_sum.median,
            "iqr": top_sum.iqr,
            "per_seed": per_seed_top_share,
        },
        "stop_reasons": {arm.value: count_stop_reasons(runs_by_arm[arm]) for arm in arms},
        "compactions": {
            arm.value: sum(r.compactions for r in runs_by_arm[arm]) for arm in arms
        },
        "mean_stranded_usd_at_stop": {
            arm.value: sum(r.budget_snapshot.stranded_usd_at_stop for r in runs_by_arm[arm])
            / len(runs_by_arm[arm])
            for arm in arms
        },
    }
    report = GateReport(
        gate_id="gate-s3",
        title=f"[{execution_mode.value}] Gate S3 — Coordination Efficiency & Scheduler Targeting",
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
            real_api_spend_usd=real_spend,
        ),
        generated_utc=utc_now_iso(),
    )
    write_gate_report(report, reports_dir)
    return report
