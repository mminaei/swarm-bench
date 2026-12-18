"""Task 28 Phase 0: Track 1 ressim compatibility, MergeGate recovery, and CLI tests."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from benchmarks.live.rematch import RematchConfig, run_live_rematch

from swarmbench.cli import main
from swarmbench.config import (
    CONSERVATION_RESIDUAL_TOL,
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    NETFLOW_BENCHMARK_SEEDS,
    RESSIM_HELDOUT_SEEDS,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.ressim import RESSIM_NOT_INSTALLED, ResSimEnv, is_ressim_available
from swarmbench.gates import MergeGate, ReplayEvalOutput
from swarmbench.ledger import BudgetLedger, PricingTable
from swarmbench.state import PatchOp, PatchOpKind, StatePatch, TypedStateStore


def _make_ledger(max_usd: float = 5.0, max_su: float = 50.0) -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=max_usd, max_solver_units=max_su),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_ressim_spec_and_heldout_seeds_and_fine_coarse_compute_gradient() -> None:
    import ressim
    from ressim.adjoint import (
        PermMultiplierSpec,
        WellControlSpec,
        WellControlTarget,
        compute_gradient,
    )

    from swarmbench.envs.ressim.instances import PRODUCER_NAMES, generate_ressim_instance

    for seed in (*NETFLOW_BENCHMARK_SEEDS, *RESSIM_HELDOUT_SEEDS):
        inst = generate_ressim_instance(seed)
        assert len(inst.ground_truth_defects) == 3
        env = ResSimEnv(seed=seed)
        init_sc = env.score_final_oracle(env.initial_state())
        gt_sc = env.score_final_oracle(env.repaired_ground_truth_state())
        assert init_sc.defects_total == 3
        assert init_sc.composite_score == 0.0
        assert gt_sc.invariants_passed is True
        assert gt_sc.composite_score == pytest.approx(100.0, abs=1e-6)

    env = ResSimEnv(seed=101, exact_adjoint_enabled=True)
    gt = env.repaired_ground_truth_state()
    misfit_obj, npv_obj = env._objectives()
    for coarse, exp_mat in (
        (False, env.instance.expansion_fine),
        (True, env.instance.expansion_coarse),
    ):
        case_opt, _, bhp_pa, inj_m3d, _ = env._build_case(
            gt, coarse=coarse, use_hist_controls=False
        )
        case_cal, _, _, _, _ = env._build_case(gt, coarse=coarse, use_hist_controls=True)
        with tempfile.TemporaryDirectory() as tmpd:
            res = ressim.run_case(case_opt, tmpd)
        assert res.material_balance_max_rel < CONSERVATION_RESIDUAL_TOL
        perm_spec = PermMultiplierSpec(values=np.ones(4), expansion_matrix=exp_mat)
        wc_targets = (
            *(
                WellControlTarget(well_name=w, period_index=None, quantity="bhp_limit")
                for w in PRODUCER_NAMES
            ),
            WellControlTarget(well_name="I1", period_index=None, quantity="target_rate"),
        )
        wc_spec = WellControlSpec(
            values=np.array([*bhp_pa.tolist(), inj_m3d / 86400.0], dtype=np.float64),
            targets=wc_targets,
        )
        g_cal = compute_gradient(case_cal, misfit_obj, [perm_spec], on_unverified="error")
        g_opt = compute_gradient(case_opt, npv_obj, [perm_spec, wc_spec], on_unverified="error")
        assert np.all(np.isfinite(g_cal.gradients["perm_multiplier"]))
        assert np.all(np.isfinite(g_opt.gradients["perm_multiplier"]))
        assert np.all(np.isfinite(g_opt.gradients["well_control"]))


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_merge_gate_sub_tolerance_mass_residual_unlocks_ressim_multi_branch_repair() -> None:
    env = ResSimEnv(seed=302)
    ledger = _make_ledger()
    init = env.initial_state()

    # Both single-branch discrete repairs on seed 302 must be accepted despite sub-1e-4 Newton dust.
    for patch_id, branch_id, ops in (
        (
            "fix-q0",
            "quad-0",
            (
                PatchOp(op=PatchOpKind.SET_DISCRETE, key="minpv_enabled", value=True),
                PatchOp(op=PatchOpKind.SET_DISCRETE, key="bhp_unit_mode", value="SI_MPA"),
            ),
        ),
        (
            "fix-q3",
            "quad-3",
            (PatchOp(op=PatchOpKind.SET_DISCRETE, key="producer_control_mode_P3", value="BHP"),),
        ),
    ):
        store = TypedStateStore(init)
        gate = MergeGate(env, ledger)
        patch = StatePatch(
            patch_id=patch_id,
            base_commit=store.head().commit_id,
            branch_id=branch_id,
            agent_id=f"worker-{branch_id}",
            ops=ops,
        )
        outcome = store.commit(patch, gate_fn=gate.verify)
        assert outcome.status == "COMMITTED", f"{patch_id} unexpectedly rejected: {outcome}"

    # Guard: gate still rejects crossing >= CONSERVATION_RESIDUAL_TOL or worsening >= tol.
    gate_check = MergeGate(env, ledger)
    clean_head = ReplayEvalOutput(
        metrics={"scalar_objective": 0.0},
        mass_residual=3e-13,
        energy_residual=None,
        all_finite=True,
        dynamic_bounds_ok=False,
        dynamic_bound_violations=("A", "B"),
        active_node_count=225,
        expected_node_count=225,
        saturation_sum_error=0.0,
    )
    dirty_cand = ReplayEvalOutput(
        metrics={"scalar_objective": 0.0},
        mass_residual=2e-4,
        energy_residual=None,
        all_finite=True,
        dynamic_bounds_ok=False,
        dynamic_bound_violations=("B",),
        active_node_count=225,
        expected_node_count=225,
        saturation_sum_error=0.0,
    )
    assert gate_check._allows_initial_fault_recovery(dirty_cand, clean_head) is False

    viol_head = ReplayEvalOutput(
        metrics={"scalar_objective": 0.0},
        mass_residual=5e-3,
        energy_residual=None,
        all_finite=True,
        dynamic_bounds_ok=False,
        dynamic_bound_violations=("A", "B"),
        active_node_count=225,
        expected_node_count=225,
        saturation_sum_error=0.0,
    )
    worse_cand = ReplayEvalOutput(
        metrics={"scalar_objective": 0.0},
        mass_residual=6e-3,
        energy_residual=None,
        all_finite=True,
        dynamic_bounds_ok=False,
        dynamic_bound_violations=("B",),
        active_node_count=225,
        expected_node_count=225,
        saturation_sum_error=0.0,
    )
    assert gate_check._allows_initial_fault_recovery(worse_cand, viol_head) is False


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_live_rematch_cli_ressim_heldout_partition_and_four_arms_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[RematchConfig] = []

    def _fake_run(cfg: RematchConfig) -> Any:
        captured.append(cfg)
        raise ValueError("intercepted_after_parse")

    monkeypatch.setattr("benchmarks.live.rematch.run_live_rematch", _fake_run)
    rc = main(
        [
            "live-rematch",
            "--mode",
            "mock",
            "--track",
            "ressim",
            "--arms",
            "SAS",
            "MAS-Guided-T1",
            "--tier",
            "MEDIUM",
            "--seeds",
            "101,102",
            "--heldout",
            "--replicates",
            "1",
            "--max-total-usd",
            "5.00",
            "--out",
            str(tmp_path / "cli_check"),
        ]
    )
    assert rc == 2
    assert len(captured) == 1
    assert captured[0].track == "ressim"
    assert captured[0].seeds == (101, 102)
    assert captured[0].heldout_seeds == RESSIM_HELDOUT_SEEDS
    monkeypatch.undo()

    # End-to-end offline execution of all 4 arms (plus Tier-2) on 2 ressim seeds (spec + heldout)
    t1_dir = tmp_path / "ressim_t1_4arms"
    t1_res = run_live_rematch(
        RematchConfig(
            arms=(
                ArmName.SAS,
                ArmName.MAS_PROSE,
                ArmName.MAS_TYPED_GATE,
                ArmName.MAS_GUIDED_T1,
            ),
            tiers=(BudgetTier.LOW,),
            seeds=(101,),
            heldout_seeds=(302,),
            replicates=1,
            track="ressim",
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            max_total_usd=0.64,
            out_dir=t1_dir,
        )
    )
    t1_data = json.loads(t1_res.summary_json_path.read_text(encoding="utf-8"))
    assert t1_data["config"]["track"] == "ressim"
    assert t1_data["integrity"]["total_overdrafts"] == 0
    assert t1_data["integrity"]["all_replays_verified"] is True
    assert t1_data["cost_guard"]["completed_runs"] == 8
    assert set(t1_data["tiers"]["LOW"].keys()) == {
        "spec_seeds",
        "heldout_seeds",
        "pooled_seeds",
    }

    t2_dir = tmp_path / "ressim_t2"
    t2_res = run_live_rematch(
        RematchConfig(
            arms=(ArmName.SAS, ArmName.MAS_GUIDED_T2),
            tiers=(BudgetTier.LOW,),
            seeds=(101,),
            heldout_seeds=(302,),
            replicates=1,
            track="ressim",
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            max_total_usd=0.32,
            out_dir=t2_dir,
            exact_adjoint_enabled=False,
        )
    )
    t2_data = json.loads(t2_res.summary_json_path.read_text(encoding="utf-8"))
    assert t2_data["integrity"]["total_overdrafts"] == 0
    assert t2_data["integrity"]["all_replays_verified"] is True
    assert t2_data["cost_guard"]["completed_runs"] == 4
