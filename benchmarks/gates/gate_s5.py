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
from benchmarks.gates.harness.stats import (
    PairedBootstrapResult,
    paired_bootstrap_ci_by_seed,
    summarize_distribution,
)
from benchmarks.gates.runner import build_gate_provenance, execute_arm_run, utc_now_iso
from swarmbench.arms import ArmRunResult
from swarmbench.arms.turns import count_stop_reasons
from swarmbench.config import (
    NETFLOW_BENCHMARK_SEEDS,
    RESSIM_BENCHMARK_SEEDS,
    ArmName,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.ressim import is_ressim_available

_S5_ARMS: tuple[ArmName, ...] = (
    ArmName.SAS,
    ArmName.MAS_PROSE,
    ArmName.MAS_GUIDED_T2,
)
_TIERS: tuple[BudgetTier, ...] = (BudgetTier.LOW, BudgetTier.MEDIUM, BudgetTier.HIGH)


def _ci_to_dict(ci: PairedBootstrapResult) -> dict[str, Any]:
    return {
        "n_pairs": ci.n_pairs,
        "n_resamples": ci.n_resamples,
        "alpha": ci.alpha,
        "mean_diff": ci.mean_diff,
        "median_diff": ci.median_diff,
        "iqr_diff": ci.iqr_diff,
        "ci_low": ci.ci_low,
        "ci_high": ci.ci_high,
        "exact_sign_wins": ci.exact_sign_wins,
        "exact_sign_ties": ci.exact_sign_ties,
        "exact_sign_losses": ci.exact_sign_losses,
    }


def _summarize_s5_track_runs(runs: list[ArmRunResult]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tier in _TIERS:
        tier_map: dict[str, Any] = {}
        for arm in _S5_ARMS:
            sub = [r for r in runs if r.budget_tier == tier and r.arm_name == arm]
            if not sub:
                continue
            scores = [r.oracle_score.composite_score for r in sub]
            dist = summarize_distribution(scores)
            n = len(sub)
            tier_map[arm.value] = {
                "mean": dist.mean,
                "median": dist.median,
                "iqr": dist.iqr,
                "min": dist.min_val,
                "max": dist.max_val,
                "per_seed_scores": {str(r.seed): r.oracle_score.composite_score for r in sub},
                "invariant_violation_rate": sum(r.invariant_violations for r in sub) / n,
                "mean_usd": sum(r.budget_snapshot.spent_usd for r in sub) / n,
                "mean_stranded_usd_at_stop": (
                    sum(r.budget_snapshot.stranded_usd_at_stop for r in sub) / n
                ),
                "mean_solver_units": sum(r.budget_snapshot.spent_solver_units for r in sub) / n,
                "mean_stranded_su_at_stop": (
                    sum(r.budget_snapshot.stranded_su_at_stop for r in sub) / n
                ),
                "mean_compactions": sum(r.compactions for r in sub) / n,
                "total_compactions": sum(r.compactions for r in sub),
                "mean_adjoint_calls": sum(r.env_call_counts.get("adjoint", 0) for r in sub) / n,
                "mean_coarse_calls": sum(r.env_call_counts.get("coarse", 0) for r in sub) / n,
                "mean_cached_input_share": sum(r.cached_input_token_share for r in sub) / n,
                "mean_wall_time_s": sum(r.wall_time_s for r in sub) / n,
                "mean_simulated_wall_time_s": sum(r.simulated_wall_time_s for r in sub) / n,
                "stop_reasons": count_stop_reasons(sub),
            }
        out[tier.value] = tier_map
    return out


def run_gate_s5(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "both",
) -> GateReport:
    """Gate S5 — Tier-2 Black-Box Generalization (exact_adjoint_enabled=False everywhere)."""
    active_tracks: list[tuple[str, tuple[int, ...]]] = []
    extra_checks: list[GateCheck] = []
    if track in {"netflow", "both"}:
        active_tracks.append(("netflow", NETFLOW_BENCHMARK_SEEDS))
    if track in {"ressim", "both"}:
        if is_ressim_available():
            active_tracks.append(("ressim", RESSIM_BENCHMARK_SEEDS))
        else:
            extra_checks.append(
                GateCheck(
                    name="track1_ressim_status",
                    check_class=CheckClass.REPORT,
                    status=CheckStatus.SKIPPED,
                    threshold="optional Track 1",
                    measured="SKIPPED",
                    verdict_tag="RESSIM_NOT_INSTALLED",
                    detail="ressim editable simulator not installed; Track 1 skipped cleanly",
                )
            )
    if not active_tracks:
        raise RuntimeError(f"No runnable tracks selected for track={track!r}")

    all_runs_by_track: dict[str, list[ArmRunResult]] = {}
    real_spend = 0.0
    total_adjoint_calls = 0
    overdraft_ok = True
    guided_t2_med_high_invariants_ok = True

    for trk_name, seeds in active_tracks:
        trk_runs: list[ArmRunResult] = []
        for seed in seeds:
            for tier in _TIERS:
                for arm in _S5_ARMS:
                    r_dir = work_dir / trk_name / f"s{seed}_{tier.value}_{arm.value}"
                    res, _ = execute_arm_run(
                        arm_name=arm,
                        track=trk_name,
                        seed=seed,
                        tier=tier,
                        execution_mode=execution_mode,
                        model_id=model_id,
                        run_dir=r_dir,
                        temperature=temperature,
                        exact_adjoint_enabled=False,
                    )
                    trk_runs.append(res)
                    real_spend += res.budget_snapshot.real_api_spend_usd
                    total_adjoint_calls += res.env_call_counts.get("adjoint", 0)
                    snap = res.budget_snapshot
                    if (
                        snap.overdraft_detected
                        or snap.spent_usd > snap.max_usd
                        or snap.spent_solver_units > snap.max_solver_units
                    ):
                        overdraft_ok = False
                    if (
                        arm == ArmName.MAS_GUIDED_T2
                        and tier in {BudgetTier.MEDIUM, BudgetTier.HIGH}
                        and not res.oracle_score.invariants_passed
                    ):
                        guided_t2_med_high_invariants_ok = False
        all_runs_by_track[trk_name] = trk_runs

    primary_trk = "netflow" if "netflow" in all_runs_by_track else active_tracks[0][0]
    paired_ci_by_track: dict[str, dict[str, Any]] = {}
    track_summaries: dict[str, Any] = {}

    for trk_name, trk_runs in all_runs_by_track.items():
        track_summaries[trk_name] = _summarize_s5_track_runs(trk_runs)
        g_map = {
            tier: {
                r.seed: r.oracle_score.composite_score
                for r in trk_runs
                if r.budget_tier == tier and r.arm_name == ArmName.MAS_GUIDED_T2
            }
            for tier in _TIERS
        }
        s_map = {
            tier: {
                r.seed: r.oracle_score.composite_score
                for r in trk_runs
                if r.budget_tier == tier and r.arm_name == ArmName.SAS
            }
            for tier in _TIERS
        }
        p_map = {
            tier: {
                r.seed: r.oracle_score.composite_score
                for r in trk_runs
                if r.budget_tier == tier and r.arm_name == ArmName.MAS_PROSE
            }
            for tier in _TIERS
        }
        ci_sas = {t: paired_bootstrap_ci_by_seed(g_map[t], s_map[t]) for t in _TIERS}
        ci_prose = {t: paired_bootstrap_ci_by_seed(g_map[t], p_map[t]) for t in _TIERS}
        paired_ci_by_track[trk_name] = {
            "guided_t2_minus_sas": {t.value: _ci_to_dict(ci_sas[t]) for t in _TIERS},
            "guided_t2_minus_mas_prose": {t.value: _ci_to_dict(ci_prose[t]) for t in _TIERS},
        }
        if trk_name == primary_trk:
            p_ci_sas, p_ci_prose = ci_sas, ci_prose
        else:
            ci_m = ci_sas[BudgetTier.MEDIUM]
            extra_checks.append(
                GateCheck(
                    name=f"track1_{trk_name}_guided_t2_minus_sas_medium",
                    check_class=CheckClass.REPORT,
                    status=CheckStatus.INFO,
                    threshold="Track 1 informational summary",
                    measured=round(ci_m.mean_diff, 4),
                    verdict_tag="SAS_WINS" if ci_m.mean_diff <= 0.0 else None,
                    detail=(
                        f"Track 1 ({trk_name}) MEDIUM (Guided-T2 - SAS): "
                        f"mean={ci_m.mean_diff:+.3f}, "
                        f"95% CI=[{ci_m.ci_low:+.3f}, {ci_m.ci_high:+.3f}]"
                    ),
                )
            )

    med_s = p_ci_sas[BudgetTier.MEDIUM]
    high_s = p_ci_sas[BudgetTier.HIGH]
    low_s = p_ci_sas[BudgetTier.LOW]
    if med_s.mean_diff <= 0.0 or high_s.mean_diff <= 0.0:
        st_sas, tag_sas = CheckStatus.FAIL, "SAS_WINS"
    elif med_s.ci_low <= 0.0 or high_s.ci_low <= 0.0:
        st_sas, tag_sas = CheckStatus.MARGINAL, None
    else:
        st_sas, tag_sas = CheckStatus.PASS, None

    med_p = p_ci_prose[BudgetTier.MEDIUM]
    high_p = p_ci_prose[BudgetTier.HIGH]
    if med_p.mean_diff <= 0.0 or high_p.mean_diff <= 0.0:
        st_prose = CheckStatus.FAIL
    elif med_p.ci_low <= 0.0 or high_p.ci_low <= 0.0:
        st_prose = CheckStatus.MARGINAL
    else:
        st_prose = CheckStatus.PASS

    checks: tuple[GateCheck, ...] = (
        GateCheck(
            name="zero_adjoint_calls_enforced",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if total_adjoint_calls == 0 else CheckStatus.FAIL,
            threshold="0 adjoint calls across all Gate S5 runs",
            measured=total_adjoint_calls,
            detail=f"Observed evaluate_adjoint calls = {total_adjoint_calls}",
        ),
        GateCheck(
            name="zero_overdraft_all_runs",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if overdraft_ok else CheckStatus.FAIL,
            threshold="<= 1.00 * cap",
            measured=overdraft_ok,
            detail="100% of Gate S5 runs within USD and solver-unit budgets",
        ),
        GateCheck(
            name="guided_t2_zero_invariant_violations_medium_high",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if guided_t2_med_high_invariants_ok else CheckStatus.FAIL,
            threshold="0 violations at MEDIUM & HIGH",
            measured=guided_t2_med_high_invariants_ok,
            detail="MAS-Guided-T2 physical/bounds invariants verified at MEDIUM & HIGH",
        ),
        GateCheck(
            name="guided_t2_beats_sas_medium_high",
            check_class=CheckClass.CALIBRATE,
            status=st_sas,
            threshold="mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH",
            measured=round(min(med_s.mean_diff, high_s.mean_diff), 4),
            verdict_tag=tag_sas,
            detail=(
                f"MEDIUM mean={med_s.mean_diff:+.3f} [{med_s.ci_low:+.3f}, {med_s.ci_high:+.3f}]; "
                f"HIGH mean={high_s.mean_diff:+.3f} [{high_s.ci_low:+.3f}, {high_s.ci_high:+.3f}]"
            ),
        ),
        GateCheck(
            name="guided_t2_beats_mas_prose_medium_high",
            check_class=CheckClass.CALIBRATE,
            status=st_prose,
            threshold="mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH",
            measured=round(min(med_p.mean_diff, high_p.mean_diff), 4),
            detail=(
                f"MEDIUM mean={med_p.mean_diff:+.3f} [{med_p.ci_low:+.3f}, {med_p.ci_high:+.3f}]; "
                f"HIGH mean={high_p.mean_diff:+.3f} [{high_p.ci_low:+.3f}, {high_p.ci_high:+.3f}]"
            ),
        ),
        GateCheck(
            name="low_tier_head_to_head",
            check_class=CheckClass.REPORT,
            status=CheckStatus.INFO,
            threshold="observational report",
            measured=round(low_s.mean_diff, 4),
            detail=(
                f"(MAS-Guided-T2 - SAS) LOW: mean={low_s.mean_diff:+.3f}, "
                f"95% CI=[{low_s.ci_low:+.3f}, {low_s.ci_high:+.3f}]"
            ),
        ),
        *extra_checks,
    )

    verdict, verdict_detail = aggregate_verdict(checks)
    total_runs = sum(len(v) for v in all_runs_by_track.values())
    metrics: dict[str, Any] = {
        "n_total_runs": total_runs,
        "total_adjoint_calls": total_adjoint_calls,
        "tracks": track_summaries,
        "paired_bootstrap": paired_ci_by_track,
    }
    report = GateReport(
        gate_id="gate-s5",
        title=f"[{execution_mode.value}] Gate S5 — Tier-2 Black-Box Generalization",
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
