"""Task 25: unit tests for paired replicate stats, pre-registered verdicts, and held-out seeds."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
from benchmarks.live.stats import (
    LIVE_HEADLINE_VERDICTS,
    PREREGISTERED_DECISION_RULE,
    RunObservation,
    classify_paired_verdict,
    compute_paired_comparison,
    compute_pooled_within_seed_sd,
    compute_seed_replicate_summaries,
    summarize_tier_observations,
)

from swarmbench.config import NETFLOW_HELDOUT_SEEDS
from swarmbench.envs.netflow import NetFlowEnv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_obs(
    *,
    seed: int,
    replicate: int,
    arm: str,
    score: float,
    tier: str = "MEDIUM",
) -> RunObservation:
    return RunObservation(
        tier=tier,
        seed=seed,
        replicate=replicate,
        arm=arm,
        composite_score=score,
        defect_score=30.0,
        calibration_score=30.0,
        optimization_score=max(0.0, score - 60.0),
        invariants_passed=True,
        corrupted_commits=0,
        overdraft_detected=False,
        status="COMPLETED",
        stop_reason="finish",
        spent_usd=0.10,
        max_usd=0.25,
        stranded_usd_at_stop=0.0,
        spent_solver_units=15.0,
        max_solver_units=60.0,
        stranded_su_at_stop=0.0,
        llm_calls=18,
        compactions=1,
        cached_input_token_share=0.70,
        coordination_token_share=0.02,
        wall_time_s=1.0,
        final_state_hash=f"hash-{arm}-{seed}-{replicate}",
        replay_verified=True,
    )


def test_preregistered_decision_rule_outcomes_cover_all_three_verdicts() -> None:
    assert set(PREREGISTERED_DECISION_RULE["allowed_verdicts"]) == set(LIVE_HEADLINE_VERDICTS)

    # 1. Clear MAS win across all 5 seeds -> MAS_BETTER
    mas_win = compute_paired_comparison(
        {101: 95.0, 102: 94.0, 103: 96.0, 104: 93.5, 105: 94.5},
        {101: 89.0, 102: 88.5, 103: 90.0, 104: 87.5, 105: 89.5},
    )
    assert mas_win.verdict == "MAS_BETTER"
    assert mas_win.mean_diff > 0.0
    assert mas_win.bootstrap_ci_low > 0.0
    assert mas_win.t_ci_low is not None and mas_win.t_ci_low > 0.0
    assert mas_win.sign_wins == 5 and mas_win.sign_losses == 0

    # 2. Clear SAS win across all 5 seeds -> SAS_BETTER
    sas_win = compute_paired_comparison(
        {101: 84.0, 102: 85.0, 103: 83.0, 104: 86.0, 105: 84.5},
        {101: 92.0, 102: 91.5, 103: 93.0, 104: 92.5, 105: 91.0},
    )
    assert sas_win.verdict == "SAS_BETTER"
    assert sas_win.mean_diff < 0.0
    assert sas_win.bootstrap_ci_high < 0.0
    assert sas_win.t_ci_high is not None and sas_win.t_ci_high < 0.0
    assert sas_win.sign_losses == 5 and sas_win.sign_wins == 0

    # 3. Noisy mixed comparison whose CI crosses zero -> INCONCLUSIVE
    mixed = compute_paired_comparison(
        {101: 94.0, 102: 88.0, 103: 93.0, 104: 89.0, 105: 91.0},
        {101: 90.0, 102: 92.5, 103: 90.5, 104: 92.0, 105: 91.0},
    )
    assert mixed.verdict == "INCONCLUSIVE"
    assert mixed.bootstrap_ci_low <= 0.0 <= mixed.bootstrap_ci_high

    # 4. Single-seed guard (n_pairs < 2) -> always INCONCLUSIVE
    assert classify_paired_verdict(5.0, 5.0, 5.0, n_pairs=1) == "INCONCLUSIVE"


def test_reproduces_task21_five_seed_live_numbers_and_inconclusive_verdict() -> None:
    # Exact per-seed composite scores from docs/LEDGER.md Task 21 (runs/live_5seed_t21)
    sas_t21 = {
        101: 97.587749,
        102: 92.736469,
        103: 97.449188,
        104: 89.730990,
        105: 91.604647,
    }
    mas_t21 = {
        101: 92.302826,
        102: 91.798258,
        103: 91.707663,
        104: 89.900608,
        105: 92.159080,
    }

    t21_json = REPO_ROOT / "runs" / "live_5seed_t21" / "summary.json"
    if t21_json.is_file():
        raw = json.loads(t21_json.read_text(encoding="utf-8"))
        sas_t21 = {
            int(k): float(v["SAS"]["composite_score"]) for k, v in raw["per_seed"].items()
        }
        mas_t21 = {
            int(k): float(v["MAS-Guided-T1"]["composite_score"])
            for k, v in raw["per_seed"].items()
        }

    comp = compute_paired_comparison(mas_t21, sas_t21)
    assert comp.mean_diff == pytest.approx(-2.248121, abs=1e-5)
    assert comp.sample_sd == pytest.approx(3.034867, abs=1e-4)
    assert comp.t_ci_low == pytest.approx(-6.0164, abs=1e-3)
    assert comp.t_ci_high == pytest.approx(1.5202, abs=1e-3)
    assert comp.sign_wins == 2
    assert comp.sign_losses == 3
    assert comp.verdict == "INCONCLUSIVE"


def test_pooled_within_seed_sd_and_seed_subset_partitioning() -> None:
    # Seed 101 replicates: [90, 92, 94] -> sd=2.0 (ss=8, df=2)
    # Seed 301 replicates: [80, 86, 86] -> mean=84, ss=16+4+4=24, df=2
    # Pooled within-seed variance = (8 + 24) / (2 + 2) = 8.0 -> sd = sqrt(8)
    obs = [
        _make_obs(seed=101, replicate=1, arm="SAS", score=90.0),
        _make_obs(seed=101, replicate=2, arm="SAS", score=92.0),
        _make_obs(seed=101, replicate=3, arm="SAS", score=94.0),
        _make_obs(seed=301, replicate=1, arm="SAS", score=80.0),
        _make_obs(seed=301, replicate=2, arm="SAS", score=86.0),
        _make_obs(seed=301, replicate=3, arm="SAS", score=86.0),
        _make_obs(seed=101, replicate=1, arm="MAS-Guided-T1", score=95.0),
        _make_obs(seed=101, replicate=2, arm="MAS-Guided-T1", score=95.0),
        _make_obs(seed=101, replicate=3, arm="MAS-Guided-T1", score=95.0),
        _make_obs(seed=301, replicate=1, arm="MAS-Guided-T1", score=91.0),
        _make_obs(seed=301, replicate=2, arm="MAS-Guided-T1", score=91.0),
        _make_obs(seed=301, replicate=3, arm="MAS-Guided-T1", score=91.0),
    ]
    by_arm = compute_seed_replicate_summaries(obs)
    assert by_arm["SAS"][101].mean == pytest.approx(92.0)
    assert by_arm["SAS"][101].sd == pytest.approx(2.0)
    assert compute_pooled_within_seed_sd(by_arm["SAS"]) == pytest.approx(math.sqrt(8.0))
    assert compute_pooled_within_seed_sd(by_arm["MAS-Guided-T1"]) == pytest.approx(0.0)

    summary = summarize_tier_observations(
        obs,
        arms=("SAS", "MAS-Guided-T1"),
        spec_seeds=(101,),
        heldout_seeds=(301,),
    )
    assert set(summary.keys()) == {"spec_seeds", "heldout_seeds", "pooled_seeds"}
    # Single-seed subsets must remain INCONCLUSIVE; 2-seed pooled set has positive margin
    assert (
        summary["spec_seeds"]["paired_comparisons"]["MAS-Guided-T1_minus_SAS"]["verdict"]
        == "INCONCLUSIVE"
    )
    assert (
        summary["pooled_seeds"]["paired_comparisons"]["MAS-Guided-T1_minus_SAS"]["verdict"]
        == "MAS_BETTER"
    )


def test_heldout_seeds_isolated_from_source_and_valid_in_netflow() -> None:
    assert NETFLOW_HELDOUT_SEEDS == (301, 302, 303, 304, 305)
    forbidden = set(NETFLOW_HELDOUT_SEEDS)
    for sub in ("arms", "llm", "scheduler"):
        root = REPO_ROOT / "src" / "swarmbench" / sub
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, int)
                    and not isinstance(node.value, bool)
                ):
                    assert node.value not in forbidden, (
                        f"Held-out seed literal {node.value} leaked into {py_file}"
                    )

    for seed in NETFLOW_HELDOUT_SEEDS:
        env = NetFlowEnv(seed=seed)
        init_sc = env.score_final_oracle(env.initial_state())
        gt_sc = env.score_final_oracle(env.repaired_ground_truth_state())
        assert init_sc.defects_total == 3
        assert init_sc.composite_score == 0.0
        assert gt_sc.invariants_passed is True
        assert gt_sc.composite_score == pytest.approx(100.0, abs=1e-6)
