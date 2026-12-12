from __future__ import annotations

from collections.abc import Mapping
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

_S4_ARMS: tuple[ArmName, ...] = (
    ArmName.SAS,
    ArmName.MAS_PROSE,
    ArmName.MAS_TYPED_GATE,
    ArmName.MAS_GUIDED_T1,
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


def _ci_check_status(ci: PairedBootstrapResult) -> tuple[CheckStatus, str | None]:
    if ci.mean_diff <= 0.0:
        return CheckStatus.FAIL, "SAS_WINS"
    if ci.ci_low <= 0.0:
        return CheckStatus.MARGINAL, None
    return CheckStatus.PASS, None


def evaluate_s4_head_to_head(
    *,
    guided_scores: Mapping[BudgetTier, Mapping[int, float]],
    sas_scores: Mapping[BudgetTier, Mapping[int, float]],
    prose_scores: Mapping[BudgetTier, Mapping[int, float]],
    overdraft_ok: bool = True,
    guided_med_high_invariants_ok: bool = True,
    extra_checks: tuple[GateCheck, ...] = (),
) -> tuple[tuple[GateCheck, ...], dict[str, dict[str, Any]]]:
    """Evaluate Gate S4 head-to-head CI checks cleanly (usable on live runs or synthetic inputs)."""
    ci_sas: dict[BudgetTier, PairedBootstrapResult] = {}
    ci_prose: dict[BudgetTier, PairedBootstrapResult] = {}
    for tier in _TIERS:
        if tier in guided_scores and tier in sas_scores:
            ci_sas[tier] = paired_bootstrap_ci_by_seed(
                guided_scores[tier], sas_scores[tier], n_resamples=10_000
            )
        if tier in guided_scores and tier in prose_scores:
            ci_prose[tier] = paired_bootstrap_ci_by_seed(
                guided_scores[tier], prose_scores[tier], n_resamples=10_000
            )

    med_sas = ci_sas[BudgetTier.MEDIUM]
    high_sas = ci_sas[BudgetTier.HIGH]
    low_sas = ci_sas.get(BudgetTier.LOW)
    med_prose = ci_prose[BudgetTier.MEDIUM]
    high_prose = ci_prose[BudgetTier.HIGH]

    st_med, tag_med = _ci_check_status(med_sas)
    st_high, tag_high = _ci_check_status(high_sas)

    if med_prose.mean_diff <= 0.0 or high_prose.mean_diff <= 0.0:
        st_prose = CheckStatus.FAIL
    elif med_prose.ci_low <= 0.0 or high_prose.ci_low <= 0.0:
        st_prose = CheckStatus.MARGINAL
    else:
        st_prose = CheckStatus.PASS

    checks: list[GateCheck] = [
        GateCheck(
            name="zero_overdraft_all_runs",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if overdraft_ok else CheckStatus.FAIL,
            threshold="<= 1.00 * cap",
            measured=overdraft_ok,
            detail="100% of Gate S4 runs within USD and solver-unit budgets",
        ),
        GateCheck(
            name="guided_zero_invariant_violations_medium_high",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if guided_med_high_invariants_ok else CheckStatus.FAIL,
            threshold="0 violations at MEDIUM & HIGH",
            measured=guided_med_high_invariants_ok,
            detail="MAS-Guided-T1 physical/bounds invariant pass at MEDIUM & HIGH",
        ),
        GateCheck(
            name="guided_beats_sas_medium",
            check_class=CheckClass.CALIBRATE,
            status=st_med,
            threshold="mean_diff > 0 AND 95% CI low > 0",
            measured=round(med_sas.mean_diff, 4),
            verdict_tag=tag_med,
            detail=(
                f"(MAS-Guided-T1 - SAS) MEDIUM: mean={med_sas.mean_diff:+.3f}, "
                f"95% CI=[{med_sas.ci_low:+.3f}, {med_sas.ci_high:+.3f}], "
                f"wins={med_sas.exact_sign_wins}/{med_sas.n_pairs}"
            ),
        ),
        GateCheck(
            name="guided_beats_sas_high",
            check_class=CheckClass.CALIBRATE,
            status=st_high,
            threshold="mean_diff > 0 AND 95% CI low > 0",
            measured=round(high_sas.mean_diff, 4),
            verdict_tag=tag_high,
            detail=(
                f"(MAS-Guided-T1 - SAS) HIGH: mean={high_sas.mean_diff:+.3f}, "
                f"95% CI=[{high_sas.ci_low:+.3f}, {high_sas.ci_high:+.3f}], "
                f"wins={high_sas.exact_sign_wins}/{high_sas.n_pairs}"
            ),
        ),
        GateCheck(
            name="guided_beats_mas_prose_medium_high",
            check_class=CheckClass.CALIBRATE,
            status=st_prose,
            threshold="mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH",
            measured=round(min(med_prose.mean_diff, high_prose.mean_diff), 4),
            detail=(
                f"MEDIUM mean={med_prose.mean_diff:+.3f} "
                f"[{med_prose.ci_low:+.3f}, {med_prose.ci_high:+.3f}]; "
                f"HIGH mean={high_prose.mean_diff:+.3f} "
                f"[{high_prose.ci_low:+.3f}, {high_prose.ci_high:+.3f}]"
            ),
        ),
    ]
    if low_sas is not None:
        checks.append(
            GateCheck(
                name="low_tier_head_to_head",
                check_class=CheckClass.REPORT,
                status=CheckStatus.INFO,
                threshold="observational report",
                measured=round(low_sas.mean_diff, 4),
                detail=(
                    f"(MAS-Guided-T1 - SAS) LOW: mean={low_sas.mean_diff:+.3f}, "
                    f"95% CI=[{low_sas.ci_low:+.3f}, {low_sas.ci_high:+.3f}]"
                ),
            )
        )
    checks.extend(extra_checks)
    ci_payload = {
        "guided_minus_sas": {t.value: _ci_to_dict(ci) for t, ci in ci_sas.items()},
        "guided_minus_mas_prose": {t.value: _ci_to_dict(ci) for t, ci in ci_prose.items()},
    }
    return tuple(checks), ci_payload


def _summarize_track_runs(runs: list[ArmRunResult]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tier in _TIERS:
        tier_map: dict[str, Any] = {}
        for arm in _S4_ARMS:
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
                "mean_cached_input_share": sum(r.cached_input_token_share for r in sub) / n,
                "mean_coordination_share": sum(r.coordination_token_share for r in sub) / n,
                "mean_wall_time_s": sum(r.wall_time_s for r in sub) / n,
                "mean_simulated_wall_time_s": sum(r.simulated_wall_time_s for r in sub) / n,
                "stop_reasons": count_stop_reasons(sub),
            }
        out[tier.value] = tier_map
    return out


def run_gate_s4(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "both",
) -> GateReport:
    """Gate S4 — Matched-Budget Head-to-Head across 5 seeds x 3 tiers x 4 arms."""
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
    overdraft_ok = True
    guided_med_high_invariants_ok = True

    for trk_name, seeds in active_tracks:
        trk_runs: list[ArmRunResult] = []
        for seed in seeds:
            for tier in _TIERS:
                for arm in _S4_ARMS:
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
                    )
                    trk_runs.append(res)
                    real_spend += res.budget_snapshot.real_api_spend_usd
                    snap = res.budget_snapshot
                    if (
                        snap.overdraft_detected
                        or snap.spent_usd > snap.max_usd
                        or snap.spent_solver_units > snap.max_solver_units
                    ):
                        overdraft_ok = False
                    if (
                        arm == ArmName.MAS_GUIDED_T1
                        and tier in {BudgetTier.MEDIUM, BudgetTier.HIGH}
                        and not res.oracle_score.invariants_passed
                    ):
                        guided_med_high_invariants_ok = False
        all_runs_by_track[trk_name] = trk_runs

    primary_trk = "netflow" if "netflow" in all_runs_by_track else active_tracks[0][0]
    paired_ci_by_track: dict[str, dict[str, Any]] = {}
    track_summaries: dict[str, Any] = {}

    for trk_name, trk_runs in all_runs_by_track.items():
        track_summaries[trk_name] = _summarize_track_runs(trk_runs)
        g_map = {
            tier: {
                r.seed: r.oracle_score.composite_score
                for r in trk_runs
                if r.budget_tier == tier and r.arm_name == ArmName.MAS_GUIDED_T1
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
        if trk_name != primary_trk:
            ci_med = paired_bootstrap_ci_by_seed(g_map[BudgetTier.MEDIUM], s_map[BudgetTier.MEDIUM])
            paired_ci_by_track[trk_name] = {
                "guided_minus_sas": {
                    t.value: _ci_to_dict(paired_bootstrap_ci_by_seed(g_map[t], s_map[t]))
                    for t in _TIERS
                },
                "guided_minus_mas_prose": {
                    t.value: _ci_to_dict(paired_bootstrap_ci_by_seed(g_map[t], p_map[t]))
                    for t in _TIERS
                },
            }
            extra_checks.append(
                GateCheck(
                    name=f"track1_{trk_name}_guided_minus_sas_medium",
                    check_class=CheckClass.REPORT,
                    status=CheckStatus.INFO,
                    threshold="Track 1 informational summary",
                    measured=round(ci_med.mean_diff, 4),
                    verdict_tag="SAS_WINS" if ci_med.mean_diff <= 0.0 else None,
                    detail=(
                        f"Track 1 ({trk_name}) MEDIUM (Guided - SAS): "
                        f"mean={ci_med.mean_diff:+.3f}, "
                        f"95% CI=[{ci_med.ci_low:+.3f}, {ci_med.ci_high:+.3f}]"
                    ),
                )
            )
        else:
            primary_g, primary_s, primary_p = g_map, s_map, p_map

    checks, primary_ci = evaluate_s4_head_to_head(
        guided_scores=primary_g,
        sas_scores=primary_s,
        prose_scores=primary_p,
        overdraft_ok=overdraft_ok,
        guided_med_high_invariants_ok=guided_med_high_invariants_ok,
        extra_checks=tuple(extra_checks),
    )
    paired_ci_by_track[primary_trk] = primary_ci

    verdict, verdict_detail = aggregate_verdict(checks)
    total_runs = sum(len(v) for v in all_runs_by_track.values())
    metrics: dict[str, Any] = {
        "n_total_runs": total_runs,
        "tracks": track_summaries,
        "paired_bootstrap": paired_ci_by_track,
    }
    report = GateReport(
        gate_id="gate-s4",
        title=f"[{execution_mode.value}] Gate S4 — Matched-Budget Head-to-Head",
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
