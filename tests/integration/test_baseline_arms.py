from __future__ import annotations

from pathlib import Path

from swarmbench.arms import ArmConfig, ArmRunResult, MASProseArm, SASArm
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger, EntryKind
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _run_arm(
    arm_cls: type[SASArm | MASProseArm],
    arm_name: ArmName,
    *,
    seed: int = 101,
    tier: BudgetTier = BudgetTier.MEDIUM,
    cap: BudgetCap | None = None,
    exact_adjoint_enabled: bool = True,
    run_dir: Path | None = None,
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
    llm = MockLLMClient(seed=seed, pricing=pricing, trace_path=trace_path)
    cfg = ArmConfig(
        arm_name=arm_name,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=tier,
        budget_cap=eff_cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        run_dir=run_dir,
    )
    runner = arm_cls()
    res = runner.run(env, llm, ledger, cfg)
    return res, ledger


def test_sas_end_to_end_continuous_kv_cache_and_zero_overdraft(tmp_path: Path) -> None:
    low_dir = tmp_path / "sas_low"
    res_low, _ = _run_arm(
        SASArm,
        ArmName.SAS,
        seed=101,
        tier=BudgetTier.LOW,
        run_dir=low_dir,
    )
    snap_low = res_low.budget_snapshot
    low_cap = get_budget_cap("netflow", BudgetTier.LOW)
    assert snap_low.spent_usd <= low_cap.max_usd
    assert snap_low.spent_solver_units <= low_cap.max_solver_units
    assert not snap_low.overdraft_detected
    assert res_low.status == "COMPLETED" or (
        max(
            snap_low.spent_usd / low_cap.max_usd,
            snap_low.spent_solver_units / low_cap.max_solver_units,
        )
        >= 0.75
    )

    med_dir = tmp_path / "sas_med"
    res_med, _ = _run_arm(
        SASArm,
        ArmName.SAS,
        seed=101,
        tier=BudgetTier.MEDIUM,
        run_dir=med_dir,
    )
    snap_med = res_med.budget_snapshot
    med_cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    assert snap_med.spent_usd <= med_cap.max_usd
    assert snap_med.spent_solver_units <= med_cap.max_solver_units
    assert res_med.cached_input_token_share >= 0.50
    assert res_med.llm_dispatch_count == snap_med.total_llm_calls
    assert sum(res_med.env_call_counts.values()) == snap_med.total_solver_calls
    assert (med_dir / "provenance.json").exists()
    assert (med_dir / "ledger.jsonl").exists()


def test_sas_beats_initial_state_proving_non_strawman_baseline() -> None:
    env = NetFlowEnv(seed=101)
    init_score = env.score_final_oracle(env.initial_state()).composite_score
    assert init_score == 0.0

    res, _ = _run_arm(SASArm, ArmName.SAS, seed=101, tier=BudgetTier.MEDIUM)
    assert res.oracle_score.invariants_passed is True
    assert res.oracle_score.composite_score > 30.0


def test_mas_prose_end_to_end_bills_orchestrator_handoffs_and_judge() -> None:
    res_sas, _ = _run_arm(SASArm, ArmName.SAS, seed=101, tier=BudgetTier.MEDIUM)
    res_prose, ledger = _run_arm(MASProseArm, ArmName.MAS_PROSE, seed=101, tier=BudgetTier.MEDIUM)

    roles = {e.role for e in ledger.entries() if e.kind == EntryKind.LLM_CALL}
    assert {"orchestrator", "worker", "judge"}.issubset(roles)
    assert res_prose.coordination_token_share > 0.20
    assert res_sas.cached_input_token_share > res_prose.cached_input_token_share

    snap = res_prose.budget_snapshot
    cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    assert snap.spent_usd <= cap.max_usd
    assert snap.spent_solver_units <= cap.max_solver_units
    assert not snap.overdraft_detected
    assert res_prose.llm_dispatch_count == snap.total_llm_calls
    assert sum(res_prose.env_call_counts.values()) == snap.total_solver_calls


def test_baseline_arms_reproducible_bit_for_bit() -> None:
    for arm_cls, arm_name in ((SASArm, ArmName.SAS), (MASProseArm, ArmName.MAS_PROSE)):
        r1, _ = _run_arm(arm_cls, arm_name, seed=101, tier=BudgetTier.MEDIUM)
        r2, _ = _run_arm(arm_cls, arm_name, seed=101, tier=BudgetTier.MEDIUM)
        assert r1.final_state_hash == r2.final_state_hash
        assert r1.oracle_score.composite_score == r2.oracle_score.composite_score
        assert r1.budget_snapshot.spent_usd == r2.budget_snapshot.spent_usd


def test_sas_respects_adjoint_disabled_flag() -> None:
    res, _ = _run_arm(
        SASArm,
        ArmName.SAS,
        seed=101,
        tier=BudgetTier.MEDIUM,
        exact_adjoint_enabled=False,
    )
    assert res.env_call_counts["adjoint"] == 0
    assert res.oracle_score.invariants_passed is True


def test_tiny_budget_terminates_both_arms_cleanly_with_zero_overdraft() -> None:
    tiny_cap = BudgetCap(max_usd=0.015, max_solver_units=3.0)
    for arm_cls, arm_name in ((SASArm, ArmName.SAS), (MASProseArm, ArmName.MAS_PROSE)):
        res, _ = _run_arm(arm_cls, arm_name, seed=101, tier=BudgetTier.LOW, cap=tiny_cap)
        snap = res.budget_snapshot
        assert snap.total_llm_calls >= 1
        assert res.status == "BUDGET_EXHAUSTED"
        assert snap.spent_usd <= 0.015
        assert snap.spent_solver_units <= 3.0
        assert not snap.overdraft_detected


def test_updates_dict_to_patch_ops_handles_live_llm_payload_formats() -> None:
    from swarmbench.arms.mas_prose import _parse_judge_approval
    from swarmbench.arms.tools import updates_dict_to_patch_ops

    env = NetFlowEnv(seed=101)
    s = env.initial_state()

    # Quoted flat keys
    ops_quoted = updates_dict_to_patch_ops(s, {'"controls.pump_0"': 0.5, '"params.g_00"': 1.25})
    assert {op.qualified_key() for op in ops_quoted} == {"controls.pump_0", "params.g_00"}

    # Nested section dicts + numeric coercion on string discrete key unit_scale_s2
    ops_nested = updates_dict_to_patch_ops(
        s,
        {
            "controls": {"pump_1": 0.4},
            "discrete": {
                "unit_scale_s2": 1.0,
                "check_valve_s1": 1.0,
                "legacy_alias_lock_s0": "false",
            },
        },
    )
    by_k = {op.qualified_key(): op.value for op in ops_nested}
    assert by_k["controls.pump_1"] == 0.4
    assert by_k["discrete.unit_scale_s2"] == "1.0"
    assert isinstance(by_k["discrete.unit_scale_s2"], str)
    assert by_k["discrete.check_valve_s1"] == 1
    assert by_k["discrete.legacy_alias_lock_s0"] is False

    # JSON string updates
    ops_str = updates_dict_to_patch_ops(s, '{"params": {"g_01": 1.5}}')
    assert len(ops_str) == 1 and ops_str[0].qualified_key() == "params.g_01"

    # Markdown-fenced JSON verdict parsing
    fenced = 'Sure! Here is my verdict:\n```json\n{"approved": true, "rationale": "clean"}\n```'
    assert _parse_judge_approval(fenced) is True
    fenced_no = '```json\n{"approved": false, "rationale": "bad"}\n```'
    assert _parse_judge_approval(fenced_no) is False
