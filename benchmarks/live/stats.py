from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

import numpy as np
from scipy import stats as scipy_stats

from benchmarks.gates.harness.stats import paired_bootstrap_ci_by_seed

LiveHeadlineVerdict = Literal["MAS_BETTER", "SAS_BETTER", "INCONCLUSIVE"]

LIVE_HEADLINE_VERDICTS: Final[tuple[LiveHeadlineVerdict, ...]] = (
    "MAS_BETTER",
    "SAS_BETTER",
    "INCONCLUSIVE",
)

PREREGISTERED_DECISION_RULE: Final[dict[str, Any]] = {
    "alpha": 0.05,
    "unit_of_analysis": "paired_seed_level_replicate_means",
    "difference_definition": "candidate_arm_seed_mean - baseline_arm_seed_mean",
    "allowed_verdicts": list(LIVE_HEADLINE_VERDICTS),
    "rule": (
        "MAS_BETTER iff n_seeds >= 2, mean_diff > 0, and 95% paired bootstrap CI low > 0; "
        "SAS_BETTER iff n_seeds >= 2, mean_diff < 0, and 95% paired bootstrap CI high < 0; "
        "INCONCLUSIVE otherwise."
    ),
}


@dataclass(frozen=True, slots=True)
class RunObservation:
    tier: str
    seed: int
    replicate: int
    arm: str
    composite_score: float
    defect_score: float
    calibration_score: float
    optimization_score: float
    invariants_passed: bool
    corrupted_commits: int
    overdraft_detected: bool
    status: str
    stop_reason: str
    spent_usd: float
    max_usd: float
    stranded_usd_at_stop: float
    spent_solver_units: float
    max_solver_units: float
    stranded_su_at_stop: float
    llm_calls: int
    compactions: int
    cached_input_token_share: float
    coordination_token_share: float
    wall_time_s: float
    final_state_hash: str
    replay_verified: bool
    max_tokens_thinking_on: int = 0
    max_tokens_thinking_off: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SeedReplicateSummary:
    arm: str
    seed: int
    n_replicates: int
    mean: float
    min_val: float
    max_val: float
    sd: float
    defect_score_mean: float
    calibration_score_mean: float
    optimization_score_mean: float
    replicate_scores: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "n_replicates": self.n_replicates,
            "mean": self.mean,
            "min": self.min_val,
            "max": self.max_val,
            "sd": self.sd,
            "defect_score_mean": self.defect_score_mean,
            "calibration_score_mean": self.calibration_score_mean,
            "optimization_score_mean": self.optimization_score_mean,
            "replicate_scores": list(self.replicate_scores),
        }


@dataclass(frozen=True, slots=True)
class PairedComparisonSummary:
    candidate_arm: str
    baseline_arm: str
    n_seeds: int
    seeds: tuple[int, ...]
    mean_diff: float
    median_diff: float
    iqr_diff: float
    sample_sd: float | None
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    t_ci_low: float | None
    t_ci_high: float | None
    sign_wins: int
    sign_ties: int
    sign_losses: int
    per_seed_diffs: dict[str, float]
    verdict: LiveHeadlineVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_arm": self.candidate_arm,
            "baseline_arm": self.baseline_arm,
            "n_seeds": self.n_seeds,
            "seeds": list(self.seeds),
            "mean_diff": self.mean_diff,
            "median_diff": self.median_diff,
            "iqr_diff": self.iqr_diff,
            "sample_sd": self.sample_sd,
            "bootstrap_ci_95": [self.bootstrap_ci_low, self.bootstrap_ci_high],
            "t_ci_95": (
                [self.t_ci_low, self.t_ci_high]
                if (self.t_ci_low is not None and self.t_ci_high is not None)
                else None
            ),
            "sign_counts": {
                "candidate_wins": self.sign_wins,
                "ties": self.sign_ties,
                "baseline_wins": self.sign_losses,
            },
            "per_seed_diffs": self.per_seed_diffs,
            "verdict": self.verdict,
        }


def classify_paired_verdict(
    mean_diff: float,
    ci_low: float,
    ci_high: float,
    *,
    n_pairs: int,
) -> LiveHeadlineVerdict:
    """Apply the pre-registered Gate-S4-aligned two-sided decision rule."""
    if n_pairs < 2:
        return "INCONCLUSIVE"
    if mean_diff > 0.0 and ci_low > 0.0:
        return "MAS_BETTER"
    if mean_diff < 0.0 and ci_high < 0.0:
        return "SAS_BETTER"
    return "INCONCLUSIVE"


def compute_seed_replicate_summaries(
    observations: Sequence[RunObservation],
) -> dict[str, dict[int, SeedReplicateSummary]]:
    """Group observations by (arm, seed) and compute replicate mean, min, max, and sample sd."""
    grouped: dict[str, dict[int, list[RunObservation]]] = {}
    for obs in observations:
        grouped.setdefault(obs.arm, {}).setdefault(obs.seed, []).append(obs)

    out: dict[str, dict[int, SeedReplicateSummary]] = {}
    for arm in sorted(grouped):
        arm_map: dict[int, SeedReplicateSummary] = {}
        for seed in sorted(grouped[arm]):
            reps = sorted(grouped[arm][seed], key=lambda r: r.replicate)
            scores = np.asarray([r.composite_score for r in reps], dtype=float)
            n = int(scores.size)
            sd = float(np.std(scores, ddof=1)) if n >= 2 else 0.0
            arm_map[seed] = SeedReplicateSummary(
                arm=arm,
                seed=seed,
                n_replicates=n,
                mean=float(np.mean(scores)),
                min_val=float(np.min(scores)),
                max_val=float(np.max(scores)),
                sd=sd,
                defect_score_mean=float(np.mean([r.defect_score for r in reps])),
                calibration_score_mean=float(np.mean([r.calibration_score for r in reps])),
                optimization_score_mean=float(np.mean([r.optimization_score for r in reps])),
                replicate_scores=tuple(float(v) for v in scores.tolist()),
            )
        out[arm] = arm_map
    return out


def compute_pooled_within_seed_sd(
    seed_summaries: Mapping[int, SeedReplicateSummary],
) -> float | None:
    """Compute ANOVA pooled within-seed replicate SD (noise floor); None when all R_s < 2."""
    ss_within = 0.0
    df_within = 0
    for item in seed_summaries.values():
        if item.n_replicates >= 2:
            arr = np.asarray(item.replicate_scores, dtype=float)
            mean_s = float(np.mean(arr))
            ss_within += float(np.sum((arr - mean_s) ** 2))
            df_within += item.n_replicates - 1
    if df_within <= 0:
        return None
    return math.sqrt(ss_within / df_within)


def compute_paired_comparison(
    candidate_means_by_seed: Mapping[int, float],
    baseline_means_by_seed: Mapping[int, float],
    *,
    candidate_arm: str = "MAS-Guided-T1",
    baseline_arm: str = "SAS",
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    bootstrap_seed: int = 20260101,
) -> PairedComparisonSummary:
    """Compute paired seed-level comparison (bootstrap CI, Student t-CI, signs, verdict)."""
    boot = paired_bootstrap_ci_by_seed(
        candidate_means_by_seed,
        baseline_means_by_seed,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=bootstrap_seed,
    )
    ordered_seeds = tuple(sorted(candidate_means_by_seed.keys()))
    diffs = np.asarray(
        [candidate_means_by_seed[s] - baseline_means_by_seed[s] for s in ordered_seeds],
        dtype=float,
    )
    n = int(diffs.size)
    sample_sd: float | None = None
    t_low: float | None = None
    t_high: float | None = None
    if n >= 2:
        sd_val = float(np.std(diffs, ddof=1))
        sample_sd = sd_val
        if sd_val == 0.0:
            t_low = float(boot.mean_diff)
            t_high = float(boot.mean_diff)
        else:
            se = sd_val / math.sqrt(n)
            t_crit = float(scipy_stats.t.ppf(1.0 - (alpha / 2.0), df=n - 1))
            t_low = float(boot.mean_diff - t_crit * se)
            t_high = float(boot.mean_diff + t_crit * se)

    verdict = classify_paired_verdict(
        boot.mean_diff,
        boot.ci_low,
        boot.ci_high,
        n_pairs=n,
    )
    per_seed_diffs = {
        str(s): float(candidate_means_by_seed[s] - baseline_means_by_seed[s])
        for s in ordered_seeds
    }
    return PairedComparisonSummary(
        candidate_arm=candidate_arm,
        baseline_arm=baseline_arm,
        n_seeds=n,
        seeds=ordered_seeds,
        mean_diff=boot.mean_diff,
        median_diff=boot.median_diff,
        iqr_diff=boot.iqr_diff,
        sample_sd=sample_sd,
        bootstrap_ci_low=boot.ci_low,
        bootstrap_ci_high=boot.ci_high,
        t_ci_low=t_low,
        t_ci_high=t_high,
        sign_wins=boot.exact_sign_wins,
        sign_ties=boot.exact_sign_ties,
        sign_losses=boot.exact_sign_losses,
        per_seed_diffs=per_seed_diffs,
        verdict=verdict,
    )


def compute_arm_efficiency_summary(
    observations: Sequence[RunObservation],
) -> dict[str, Any]:
    """Summarize side-by-side efficiency metrics for one arm (never merged into score)."""
    if not observations:
        raise ValueError("observations must not be empty")
    n = len(observations)
    stop_counts: dict[str, int] = {}
    for obs in observations:
        stop_counts[obs.stop_reason] = stop_counts.get(obs.stop_reason, 0) + 1

    mean_usd = sum(o.spent_usd for o in observations) / n
    total_usd = sum(o.spent_usd for o in observations)
    mean_su = sum(o.spent_solver_units for o in observations) / n
    usd_util = sum(o.spent_usd / max(o.max_usd, 1e-12) for o in observations) / n
    su_util = (
        sum(o.spent_solver_units / max(o.max_solver_units, 1e-12) for o in observations) / n
    )
    mean_stranded_usd = sum(o.stranded_usd_at_stop for o in observations) / n
    mean_stranded_su = sum(o.stranded_su_at_stop for o in observations) / n
    completion_rate = sum(1 for o in observations if o.status == "COMPLETED") / n
    mean_llm_calls = sum(o.llm_calls for o in observations) / n
    total_compactions = sum(o.compactions for o in observations)
    mean_compactions = total_compactions / n
    mean_cached_share = sum(o.cached_input_token_share for o in observations) / n
    mean_coord_share = sum(o.coordination_token_share for o in observations) / n
    mean_wall_s = sum(o.wall_time_s for o in observations) / n
    max_tok_on = sum(o.max_tokens_thinking_on for o in observations)
    max_tok_off = sum(o.max_tokens_thinking_off for o in observations)

    return {
        "n_runs": n,
        "mean_spent_usd": mean_usd,
        "total_spent_usd": total_usd,
        "mean_spent_solver_units": mean_su,
        "mean_usd_utilization": usd_util,
        "mean_su_utilization": su_util,
        "mean_stranded_usd_at_stop": mean_stranded_usd,
        "mean_stranded_su_at_stop": mean_stranded_su,
        "completion_rate": completion_rate,
        "stop_reasons": dict(sorted(stop_counts.items())),
        "mean_llm_calls": mean_llm_calls,
        "total_compactions": total_compactions,
        "mean_compactions": mean_compactions,
        "mean_cached_input_token_share": mean_cached_share,
        "mean_coordination_token_share": mean_coord_share,
        "mean_wall_time_s": mean_wall_s,
        "max_tokens_thinking_on": max_tok_on,
        "max_tokens_thinking_off": max_tok_off,
        "overdrafts": sum(1 for o in observations if o.overdraft_detected),
        "corrupted_commits": sum(o.corrupted_commits for o in observations),
        "invariant_violations": sum(0 if o.invariants_passed else 1 for o in observations),
        "replay_verified_count": sum(1 for o in observations if o.replay_verified),
    }


def _summarize_seed_subset(
    observations: Sequence[RunObservation],
    *,
    arms: Sequence[str],
    seed_subset: set[int],
    baseline_arm: str,
) -> dict[str, Any] | None:
    sub = [o for o in observations if o.seed in seed_subset]
    if not sub:
        return None
    by_arm_seed = compute_seed_replicate_summaries(sub)
    present_arms = [a for a in arms if a in by_arm_seed]
    if not present_arms:
        return None

    per_arm: dict[str, Any] = {}
    for arm in present_arms:
        seed_map = by_arm_seed[arm]
        seed_means = [seed_map[s].mean for s in sorted(seed_map)]
        arm_obs = [o for o in sub if o.arm == arm]
        per_arm[arm] = {
            "n_seeds": len(seed_map),
            "mean_of_seed_means": float(np.mean(seed_means)),
            "median_of_seed_means": float(np.median(seed_means)),
            "pooled_within_seed_sd": compute_pooled_within_seed_sd(seed_map),
            "per_seed": {str(s): seed_map[s].to_dict() for s in sorted(seed_map)},
            "efficiency": compute_arm_efficiency_summary(arm_obs),
        }

    comparisons: dict[str, Any] = {}
    if baseline_arm in by_arm_seed:
        base_map = {s: summary.mean for s, summary in by_arm_seed[baseline_arm].items()}
        for cand_arm in present_arms:
            if cand_arm == baseline_arm:
                continue
            cand_map = {s: summary.mean for s, summary in by_arm_seed[cand_arm].items()}
            common_seeds = set(base_map) & set(cand_map)
            if common_seeds:
                comp = compute_paired_comparison(
                    {s: cand_map[s] for s in common_seeds},
                    {s: base_map[s] for s in common_seeds},
                    candidate_arm=cand_arm,
                    baseline_arm=baseline_arm,
                )
                comparisons[f"{cand_arm}_minus_{baseline_arm}"] = comp.to_dict()

    return {
        "seeds": sorted({o.seed for o in sub}),
        "arms": per_arm,
        "paired_comparisons": comparisons,
    }


def summarize_tier_observations(
    observations: Sequence[RunObservation],
    *,
    arms: Sequence[str],
    spec_seeds: Sequence[int],
    heldout_seeds: Sequence[int] = (),
    baseline_arm: str = "SAS",
) -> dict[str, Any]:
    """Compute tier statistics split by spec_seeds, heldout_seeds (if present), and pooled."""
    spec_set = set(spec_seeds)
    held_set = set(heldout_seeds)
    all_set = {o.seed for o in observations}

    sets_out: dict[str, Any] = {}
    spec_res = _summarize_seed_subset(
        observations, arms=arms, seed_subset=spec_set, baseline_arm=baseline_arm
    )
    if spec_res is not None:
        sets_out["spec_seeds"] = spec_res

    held_res = _summarize_seed_subset(
        observations, arms=arms, seed_subset=held_set, baseline_arm=baseline_arm
    )
    if held_res is not None:
        sets_out["heldout_seeds"] = held_res

    pooled_res = _summarize_seed_subset(
        observations, arms=arms, seed_subset=all_set, baseline_arm=baseline_arm
    )
    if pooled_res is not None:
        sets_out["pooled_seeds"] = pooled_res

    return sets_out
