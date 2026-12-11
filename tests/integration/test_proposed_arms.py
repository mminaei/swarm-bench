from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from swarmbench.arms import (
    ArmConfig,
    ArmRunResult,
    MASGuidedArm,
    MASProseArm,
    MASTypedGateArm,
)
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.envs.base import AdjointDisabledError
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockAgentCapability, MockLLMClient
from swarmbench.scheduler.sensitivity import SensitivityTier


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _run_arm(
    runner: MASTypedGateArm | MASGuidedArm | MASProseArm,
    arm_name: ArmName,
    *,
    seed: int = 101,
    tier: BudgetTier = BudgetTier.MEDIUM,
    cap: BudgetCap | None = None,
    exact_adjoint_enabled: bool = True,
    capability: MockAgentCapability | None = None,
    run_dir: Path | None = None,
    max_steps: int = 40,
) -> tuple[ArmRunResult, BudgetLedger]:
    pricing = _pricing()
    eff_cap = cap if cap is not None else get_budget_cap("netflow", tier)
    ledger_path = (run_dir / "ledger.jsonl") if run_dir is not None else None
    trace_path = (run_dir / "traces.jsonl") if run_dir is not None else None
    env = NetFlowEnv(seed=seed, exact_adjoint_enabled=exact_adjoint_enabled)
    ledger = BudgetLedger(
        cap=eff_cap,
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        ledger_path=ledger_path,
    )
    llm = MockLLMClient(
        seed=seed,
        pricing=pricing,
        capability=capability,
        trace_path=trace_path,
    )
    cfg = ArmConfig(
        arm_name=arm_name,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=tier,
        budget_cap=eff_cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=max_steps,
        run_dir=run_dir,
    )
    res = runner.run(env, llm, ledger, cfg)
    return res, ledger


def test_mas_typed_gate_commits_cleanly_with_zero_corruption_and_billed_merge_gate(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "typed_gate"
    res, ledger = _run_arm(
        MASTypedGateArm(),
        ArmName.MAS_TYPED_GATE,
        seed=101,
        tier=BudgetTier.MEDIUM,
        run_dir=run_dir,
    )
    assert res.corrupted_commits == 0
    assert (run_dir / "gate_audit.jsonl").exists()
    assert (run_dir / "commits.jsonl").exists()

    audit_lines = [
        json.loads(line)
        for line in (run_dir / "gate_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    commit_lines = [
        json.loads(line)
        for line in (run_dir / "commits.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audit_lines) >= 1
    assert len(commit_lines) >= 1

    merge_gate_roles = [e for e in ledger.entries() if e.role == "merge_gate"]
    assert len(merge_gate_roles) >= 1

    cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    snap = res.budget_snapshot
    assert snap.spent_usd <= cap.max_usd
    assert snap.spent_solver_units <= cap.max_solver_units
    assert not snap.overdraft_detected
    assert res.llm_dispatch_count == snap.total_llm_calls
    assert sum(res.env_call_counts.values()) == snap.total_solver_calls


def test_mas_typed_gate_reduces_coordination_token_share_by_at_least_60_percent() -> None:
    prose, _ = _run_arm(MASProseArm(), ArmName.MAS_PROSE, seed=101, tier=BudgetTier.MEDIUM)
    typed, _ = _run_arm(MASTypedGateArm(), ArmName.MAS_TYPED_GATE, seed=101, tier=BudgetTier.MEDIUM)

    assert typed.coordination_token_share > 0.0
    assert prose.coordination_token_share > 0.0
    reduction = 1.0 - (typed.coordination_token_share / prose.coordination_token_share)
    assert reduction >= 0.60


def test_mas_guided_t1_targets_top_sensitivity_branches_and_respects_budget() -> None:
    res, _ = _run_arm(
        MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
        ArmName.MAS_GUIDED_T1,
        seed=101,
        tier=BudgetTier.MEDIUM,
    )
    cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    snap = res.budget_snapshot
    assert snap.spent_usd <= cap.max_usd
    assert snap.spent_solver_units <= cap.max_solver_units
    assert not snap.overdraft_detected
    assert res.corrupted_commits == 0
    assert res.env_call_counts["adjoint"] >= 1
    assert sum(res.env_call_counts.values()) == snap.total_solver_calls

    sens = res.initial_branch_sensitivities
    assert len(sens) == 4
    full_worker_su = {bid: su for bid, su in res.branch_solver_units.items() if bid in sens}
    assert sum(full_worker_su.values()) > 0.0

    # Verify initial-sensitivity targeting on the pre-reallocation window (before
    # post-convergence dynamic reallocation under budget-driven rounds shifts compute
    # toward secondary active branches).
    res_early, _ = _run_arm(
        MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
        ArmName.MAS_GUIDED_T1,
        seed=101,
        tier=BudgetTier.MEDIUM,
        max_steps=6,
    )
    early_sens = res_early.initial_branch_sensitivities
    assert len(early_sens) == 4
    ranked = sorted(early_sens.keys(), key=lambda bid: (-early_sens[bid], bid))
    top_k = math.ceil(len(ranked) / 2)
    top_ids = set(ranked[:top_k])
    worker_su = {bid: su for bid, su in res_early.branch_solver_units.items() if bid in early_sens}
    top_spent = sum(worker_su.get(bid, 0.0) for bid in top_ids)
    total_worker_spent = sum(worker_su.values())
    assert total_worker_spent > 0.0
    assert (top_spent / total_worker_spent) > 0.50


def test_mas_guided_t2_runs_with_adjoints_disabled_and_bills_coarse_evals() -> None:
    res, _ = _run_arm(
        MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX),
        ArmName.MAS_GUIDED_T2,
        seed=101,
        tier=BudgetTier.MEDIUM,
        exact_adjoint_enabled=False,
    )
    cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    snap = res.budget_snapshot
    assert res.env_call_counts["adjoint"] == 0
    assert res.env_call_counts["coarse"] > 0
    assert snap.spent_usd <= cap.max_usd
    assert snap.spent_solver_units <= cap.max_solver_units
    assert not snap.overdraft_detected
    assert res.corrupted_commits == 0


def test_proposed_arms_bit_for_bit_reproducible() -> None:
    cases = [
        (MASTypedGateArm(), ArmName.MAS_TYPED_GATE, True),
        (
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
            ArmName.MAS_GUIDED_T1,
            True,
        ),
        (
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX),
            ArmName.MAS_GUIDED_T2,
            False,
        ),
    ]
    for runner, arm_name, adj_on in cases:
        r1, _ = _run_arm(
            runner,
            arm_name,
            seed=102,
            tier=BudgetTier.MEDIUM,
            exact_adjoint_enabled=adj_on,
        )
        r2, _ = _run_arm(
            runner,
            arm_name,
            seed=102,
            tier=BudgetTier.MEDIUM,
            exact_adjoint_enabled=adj_on,
        )
        assert r1.final_state_hash == r2.final_state_hash
        assert r1.oracle_score.composite_score == r2.oracle_score.composite_score
        assert r1.budget_snapshot.spent_usd == r2.budget_snapshot.spent_usd


def test_mas_guided_t1_fails_fast_if_adjoints_disabled() -> None:
    with pytest.raises(AdjointDisabledError):
        _run_arm(
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
            ArmName.MAS_GUIDED_T1,
            seed=101,
            tier=BudgetTier.MEDIUM,
            exact_adjoint_enabled=False,
        )


def test_proposed_arms_zero_overdraft_under_tiny_budget() -> None:
    tiny_cap = BudgetCap(max_usd=0.02, max_solver_units=4.0)
    cases = [
        (MASTypedGateArm(), ArmName.MAS_TYPED_GATE, True),
        (
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
            ArmName.MAS_GUIDED_T1,
            True,
        ),
        (
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX),
            ArmName.MAS_GUIDED_T2,
            False,
        ),
    ]
    for runner, arm_name, adj_on in cases:
        res, _ = _run_arm(
            runner,
            arm_name,
            seed=101,
            tier=BudgetTier.LOW,
            cap=tiny_cap,
            exact_adjoint_enabled=adj_on,
        )
        snap = res.budget_snapshot
        assert snap.total_llm_calls >= 1
        assert res.status == "BUDGET_EXHAUSTED"
        assert snap.spent_usd <= 0.02
        assert snap.spent_solver_units <= 4.0
        assert not snap.overdraft_detected


def test_proposed_arms_reject_slipping_worker_patches_and_keep_main_clean(
    tmp_path: Path,
) -> None:
    slip_cap = MockAgentCapability(silent_slip_prob=0.50)
    cases = [
        (MASTypedGateArm(), ArmName.MAS_TYPED_GATE, "typed"),
        (
            MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT),
            ArmName.MAS_GUIDED_T1,
            "guided",
        ),
    ]
    for runner, arm_name, sub in cases:
        r_dir = tmp_path / sub
        res, _ = _run_arm(
            runner,
            arm_name,
            seed=101,
            tier=BudgetTier.MEDIUM,
            capability=slip_cap,
            run_dir=r_dir,
        )
        audit_records = [
            json.loads(line)
            for line in (r_dir / "gate_audit.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(rec.get("accepted") is False for rec in audit_records)
        assert any(rec.get("accepted") is True for rec in audit_records)
        assert res.corrupted_commits == 0
        assert res.oracle_score.invariants_passed is True
