from __future__ import annotations

import sys

import pytest

from swarmbench.config import DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.envs import (
    RESSIM_NOT_INSTALLED,
    NetFlowEnv,
    ResSimEnv,
    RessimNotInstalledError,
    is_ressim_available,
)
from swarmbench.gates import MergeGate
from swarmbench.ledger import BudgetLedger, PricingTable
from swarmbench.state import ModelState, PatchOp, PatchOpKind, StatePatch, TypedStateStore


def _make_ledger() -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=50.0),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def _clean_ressim_state(env: ResSimEnv) -> ModelState:
    init = env.initial_state()
    disc = dict(init.discrete)
    disc["minpv_enabled"] = True
    disc["bhp_unit_mode"] = "SI_MPA"
    for k in range(4):
        disc[f"producer_control_mode_P{k}"] = "BHP"
    return init.model_copy(update={"discrete": disc})


def test_graceful_degradation_when_ressim_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ressim", None)
    assert is_ressim_available() is False
    with pytest.raises(RessimNotInstalledError, match=RESSIM_NOT_INSTALLED):
        ResSimEnv(seed=201)

    # Track 2 NetFlowEnv continues to work cleanly without ressim
    nf = NetFlowEnv(seed=101)
    assert nf.initial_state().env_name == "netflow"


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_ressim_forward_solve_fast_and_mass_conserving() -> None:
    env = ResSimEnv(seed=201)
    ledger = _make_ledger()
    clean = env.repaired_ground_truth_state()
    fwd = env.evaluate_forward(clean, ledger, agent_id="t", branch_id="g", role="t")
    assert fwd.wall_time_s < 2.0
    assert fwd.mass_residual < 1e-4
    assert fwd.all_finite is True
    assert fwd.saturation_sum_error <= 1e-6
    assert ledger.snapshot().spent_solver_units == pytest.approx(1.0, abs=1e-12)


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_ressim_exact_adjoint_and_coarse_proxy() -> None:
    env = ResSimEnv(seed=201, exact_adjoint_enabled=True)
    ledger = _make_ledger()
    clean = _clean_ressim_state(env)
    adj = env.evaluate_adjoint(clean, ledger, agent_id="t", branch_id="g", role="t")
    assert ledger.snapshot().spent_solver_units == pytest.approx(1.5, abs=1e-12)

    # Central FD consistency check on perm_mult_q0
    h = 1e-4
    p_plus = {**clean.params, "perm_mult_q0": clean.params["perm_mult_q0"] + h}
    p_minus = {**clean.params, "perm_mult_q0": clean.params["perm_mult_q0"] - h}
    f_plus = env._run_forward_unbilled(clean.model_copy(update={"params": p_plus}))
    f_minus = env._run_forward_unbilled(clean.model_copy(update={"params": p_minus}))
    fd_grad = (f_plus.scalar_objective - f_minus.scalar_objective) / (2.0 * h)
    g_adj = adj.grad_scalar_objective["params.perm_mult_q0"]
    rel_err = abs(g_adj - fd_grad) / max(abs(g_adj), abs(fd_grad), 1e-8)
    assert rel_err < 1e-4

    coarse = env.evaluate_coarse(clean, ledger, agent_id="t", branch_id="g", role="t")
    assert coarse.all_finite is True
    assert coarse.wall_time_s < 0.5
    assert ledger.snapshot().spent_solver_units == pytest.approx(1.75, abs=1e-12)


@pytest.mark.ressim
@pytest.mark.skipif(not is_ressim_available(), reason=RESSIM_NOT_INSTALLED)
def test_ressim_silent_traps_fail_merge_gate_and_oracle() -> None:
    env = ResSimEnv(seed=201)
    ledger = _make_ledger()
    gt = env.repaired_ground_truth_state()
    assert env.score_final_oracle(gt).composite_score >= 95.0

    # Initial un-repaired state carries all 3 traps -> fails oracle
    assert env.score_final_oracle(env.initial_state()).composite_score == 0.0

    store = TypedStateStore(gt)
    gate = MergeGate(env, ledger)
    root_id = store.head().commit_id

    for idx, (k, v) in enumerate(
        [
            ("minpv_enabled", False),
            ("bhp_unit_mode", "FIELD_PSI_MISMATCH"),
            ("producer_control_mode_P0", "BACKFLOW_HIGH_BHP"),
        ]
    ):
        patch = StatePatch(
            patch_id=f"trap-{idx}",
            base_commit=root_id,
            branch_id="quad-0",
            agent_id="rogue",
            ops=(PatchOp(op=PatchOpKind.SET_DISCRETE, key=k, value=v),),
        )
        outcome = store.commit(patch, gate_fn=gate.verify)
        assert outcome.status == "GATE_REJECTED"
        assert env.score_final_oracle(
            gt.model_copy(update={"discrete": {**gt.discrete, k: v}})
        ).composite_score == 0.0
