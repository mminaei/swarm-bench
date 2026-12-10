from __future__ import annotations

import pytest

from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    NETFLOW_BENCHMARK_SEEDS,
    BudgetCap,
    ExecutionMode,
)
from swarmbench.envs import AdjointDisabledError, NetFlowEnv
from swarmbench.envs.netflow.topology import NUM_SUBNETS
from swarmbench.ledger import BudgetLedger, PricingTable
from swarmbench.state import ModelState


def _make_ledger() -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=5.0, max_solver_units=100.0),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def test_all_5_seeds_deterministic_and_distinct() -> None:
    envs_a = [NetFlowEnv(seed=s) for s in NETFLOW_BENCHMARK_SEEDS]
    envs_b = [NetFlowEnv(seed=s) for s in NETFLOW_BENCHMARK_SEEDS]

    hashes: set[str] = set()
    defect_keys: list[frozenset[str]] = []
    for ea, eb in zip(envs_a, envs_b, strict=True):
        assert ea.initial_state().state_hash() == eb.initial_state().state_hash()
        hashes.add(ea.initial_state().state_hash())
        defect_keys.append(frozenset(ea.instance.ground_truth_defects.keys()))
    assert len(hashes) == 5
    assert len(set(defect_keys)) >= 3

    # Held-out unseen seed works procedurally
    held_out = NetFlowEnv(seed=9001)
    assert held_out.initial_state().state_hash() not in hashes


def test_oracle_scoring_reaches_near_100_at_ground_truth_and_low_at_init() -> None:
    for seed in NETFLOW_BENCHMARK_SEEDS:
        env = NetFlowEnv(seed=seed)
        init = env.initial_state()
        s_init = env.score_final_oracle(init)
        assert s_init.invariants_passed is False
        assert s_init.composite_score == 0.0

        # Defect-repaired-only state scores ~30.0
        repaired_disc = dict(init.discrete)
        for s in range(NUM_SUBNETS):
            repaired_disc[f"unit_scale_s{s}"] = "1.0"
            repaired_disc[f"check_valve_s{s}"] = 1
            repaired_disc[f"legacy_alias_lock_s{s}"] = False
            repaired_disc[f"heater_polarity_s{s}"] = 1
        repaired_only = ModelState(
            env_name=init.env_name,
            seed=init.seed,
            params=dict(init.params),
            controls=dict(init.controls),
            discrete=repaired_disc,
            required_keys=init.required_keys,
        )
        s_rep = env.score_final_oracle(repaired_only)
        assert s_rep.invariants_passed is True
        assert s_rep.composite_score == pytest.approx(30.0, abs=1e-6)

        gt = env.repaired_ground_truth_state()
        s_gt = env.score_final_oracle(gt)
        assert s_gt.invariants_passed is True
        assert s_gt.composite_score >= 98.0


def test_solver_billing_and_call_counts_match_ledger() -> None:
    env = NetFlowEnv(seed=101, exact_adjoint_enabled=True)
    ledger = _make_ledger()
    state = env.initial_state()

    env.evaluate_forward(state, ledger, agent_id="a1", branch_id="b0", role="worker")
    env.evaluate_adjoint(state, ledger, agent_id="a1", branch_id="b0", role="worker")
    env.evaluate_coarse(state, ledger, agent_id="a1", branch_id="b1", role="worker")

    assert env.call_counts == {"forward": 1, "adjoint": 1, "coarse": 1}
    assert ledger.snapshot().spent_solver_units == pytest.approx(2.75, abs=1e-12)

    # Post-run oracle MUST NOT increment call_counts or bill ledger
    env.score_final_oracle(env.repaired_ground_truth_state())
    assert env.call_counts == {"forward": 1, "adjoint": 1, "coarse": 1}
    assert ledger.snapshot().spent_solver_units == pytest.approx(2.75, abs=1e-12)


def test_oracle_fail_closed_zero_on_any_invariant_violation() -> None:
    env = NetFlowEnv(seed=101)
    gt = env.repaired_ground_truth_state()

    # (a) Dropped required key
    disc_drop = dict(gt.discrete)
    disc_drop.pop("unit_scale_s0")
    s_drop = ModelState(
        env_name=gt.env_name,
        seed=gt.seed,
        params=dict(gt.params),
        controls=dict(gt.controls),
        discrete=disc_drop,
        required_keys=gt.required_keys,
    )
    assert env.score_final_oracle(s_drop).composite_score == 0.0

    # (b) Mass-balance-breaking unit scale
    disc_us = dict(gt.discrete)
    disc_us["unit_scale_s0"] = "0.1"
    s_us = ModelState(
        env_name=gt.env_name,
        seed=gt.seed,
        params=dict(gt.params),
        controls=dict(gt.controls),
        discrete=disc_us,
        required_keys=gt.required_keys,
    )
    assert env.score_final_oracle(s_us).composite_score == 0.0

    # (c) Pressure/static bound violation (g_00 < 0.05)
    params_bad = dict(gt.params)
    params_bad["g_00"] = 0.01
    s_bound = ModelState(
        env_name=gt.env_name,
        seed=gt.seed,
        params=params_bad,
        controls=dict(gt.controls),
        discrete=dict(gt.discrete),
        required_keys=gt.required_keys,
    )
    assert env.score_final_oracle(s_bound).composite_score == 0.0

    # (d) Bypass ModelState validator via model_construct with NaN
    params_nan = dict(gt.params)
    params_nan["g_00"] = float("nan")
    s_nan = ModelState.model_construct(
        schema_version=gt.schema_version,
        env_name=gt.env_name,
        seed=gt.seed,
        params=params_nan,
        controls=dict(gt.controls),
        discrete=dict(gt.discrete),
        required_keys=gt.required_keys,
        metadata={},
    )
    assert env.score_final_oracle(s_nan).composite_score == 0.0


def test_evaluate_adjoint_blocked_when_disabled() -> None:
    env = NetFlowEnv(seed=101, exact_adjoint_enabled=False)
    ledger = _make_ledger()
    with pytest.raises(AdjointDisabledError):
        env.evaluate_adjoint(
            env.initial_state(), ledger, agent_id="a1", branch_id="b0", role="worker"
        )
    assert env.call_counts["adjoint"] == 0
    assert ledger.snapshot().spent_solver_units == 0.0
