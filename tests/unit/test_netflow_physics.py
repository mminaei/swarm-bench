from __future__ import annotations

import math
import time

import numpy as np
from scipy.stats import spearmanr

from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    NETFLOW_BENCHMARK_SEEDS,
    BudgetCap,
    ExecutionMode,
)
from swarmbench.envs import NetFlowEnv
from swarmbench.envs.netflow.topology import (
    EDGES,
    NUM_EDGES,
    NUM_NODES,
    NUM_SUBNETS,
    SUBNET_EDGE_INDICES,
    SUBNET_NODE_RANGES,
)
from swarmbench.gates import MergeGate, RejectionCode
from swarmbench.ledger import BudgetLedger, PricingTable
from swarmbench.scheduler import SensitivityEngine, SensitivityTier, verify_gradient_central_fd
from swarmbench.state import ModelState, PatchOp, PatchOpKind, StatePatch, TypedStateStore


def _make_ledger(max_su: float = 5000.0) -> BudgetLedger:
    return BudgetLedger(
        cap=BudgetCap(max_usd=10.0, max_solver_units=max_su),
        pricing=PricingTable.from_toml(DEFAULT_PRICING_PATH),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )


def _repair_only_unit_scale(env: NetFlowEnv, state: ModelState) -> ModelState:
    disc = dict(state.discrete)
    for s in range(NUM_SUBNETS):
        disc[f"unit_scale_s{s}"] = "1.0"
    return state.model_copy(update={"discrete": disc})


def test_topology_has_20_nodes_32_edges_4_coupled_subnets() -> None:
    assert NUM_NODES == 20
    assert NUM_EDGES == 32
    assert NUM_SUBNETS == 4
    assert len(EDGES) == 32
    all_nodes = [n for grp in SUBNET_NODE_RANGES for n in grp]
    assert sorted(all_nodes) == list(range(20))
    all_edges = [e for grp in SUBNET_EDGE_INDICES for e in grp]
    assert sorted(all_edges) == list(range(32))

    # Count cross-subnet tie-lines
    node_to_sub = {n: s for s, grp in enumerate(SUBNET_NODE_RANGES) for n in grp}
    cross_edges = [e for e, (u, v) in enumerate(EDGES) if node_to_sub[u] != node_to_sub[v]]
    assert len(cross_edges) == 8


def test_newton_solver_converges_fast_with_machine_conservation() -> None:
    for seed in NETFLOW_BENCHMARK_SEEDS:
        env = NetFlowEnv(seed=seed)
        ledger = _make_ledger()

        # Repaired ground truth
        gt_state = env.repaired_ground_truth_state()
        t0 = time.perf_counter()
        fwd_gt = env.evaluate_forward(gt_state, ledger, agent_id="t", branch_id="g", role="t")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 50.0, f"seed={seed}: forward solve took {dt_ms:.2f} ms"
        assert fwd_gt.all_finite is True
        assert fwd_gt.mass_residual < 1e-9
        assert fwd_gt.energy_residual is not None and fwd_gt.energy_residual < 1e-9
        assert fwd_gt.dynamic_bounds_ok is True

        # Repairing ONLY the single SILENT_UNIT_SCALE_DROP on initial state restores conservation
        repaired_us = _repair_only_unit_scale(env, env.initial_state())
        fwd_us = env.evaluate_forward(repaired_us, ledger, agent_id="t", branch_id="g", role="t")
        assert fwd_us.mass_residual < 1e-9
        assert fwd_us.energy_residual is not None and fwd_us.energy_residual < 1e-9
        assert fwd_us.dynamic_bounds_ok is True


def test_exact_adjoint_matches_3step_central_fd_all_5_seeds() -> None:
    for seed in NETFLOW_BENCHMARK_SEEDS:
        env = NetFlowEnv(seed=seed, exact_adjoint_enabled=True)
        # Use a clean state without alias lock so pump controls have active gradients
        state = env.repaired_ground_truth_state()
        # Perturb away from optimum to interior controls so all 40 gradients are active
        perturbed_params = {k: v * 0.78 for k, v in state.params.items()}
        perturbed_controls = {
            **{f"pump_{s}": 1.2 for s in range(NUM_SUBNETS)},
            **{f"valve_{s}": 0.55 for s in range(NUM_SUBNETS)},
        }
        state = ModelState(
            env_name=state.env_name,
            seed=state.seed,
            params=perturbed_params,
            controls=perturbed_controls,
            discrete=dict(state.discrete),
            required_keys=state.required_keys,
        )
        ledger = _make_ledger()

        t0 = time.perf_counter()
        adj = env.evaluate_adjoint(state, ledger, agent_id="t", branch_id="g", role="t")
        adj_ms = (time.perf_counter() - t0) * 1000.0
        assert adj_ms < 100.0, f"seed={seed}: adjoint took {adj_ms:.2f} ms"

        active_count = sum(1 for v in adj.grad_scalar_objective.values() if abs(v) > 1e-4)
        assert active_count >= 36, f"seed={seed}: only {active_count}/40 active gradients"

        res = verify_gradient_central_fd(
            env,
            state,
            ledger,
            target="full_adjoint",
            analytic_grad=adj.grad_scalar_objective,
            step_sizes=(1e-5, 1e-6, 1e-7),
            rel_tol=1e-6,
        )
        assert res.passed is True, f"seed={seed} worst={res.worst_key} err={res.max_rel_error}"
        assert res.max_rel_error < 1e-6


def test_nontrivial_cross_subnet_coupling_breaks_1d_separability() -> None:
    env = NetFlowEnv(seed=101, exact_adjoint_enabled=True)
    state = _repair_only_unit_scale(env, env.initial_state())
    ledger = _make_ledger()

    # Compute Hessian blocks H_{ab} via central FD of exact adjoint gradient dJ/dg
    branches = env.branches()
    subnet_keys = [tuple(f"params.{k}" for k in b.param_keys) for b in branches]
    h_step = 1e-4

    # Build 32x32 Hessian of J wrt g
    H = np.zeros((32, 32), dtype=float)
    for j in range(32):
        gk = f"g_{j:02d}"
        v0 = state.params[gk]
        p_plus = dict(state.params)
        p_plus[gk] = v0 + h_step
        p_minus = dict(state.params)
        p_minus[gk] = v0 - h_step
        s_plus = ModelState(
            env_name=state.env_name,
            seed=state.seed,
            params=p_plus,
            controls=dict(state.controls),
            discrete=dict(state.discrete),
            required_keys=state.required_keys,
        )
        s_minus = ModelState(
            env_name=state.env_name,
            seed=state.seed,
            params=p_minus,
            controls=dict(state.controls),
            discrete=dict(state.discrete),
            required_keys=state.required_keys,
        )
        adj_p = env.evaluate_adjoint(s_plus, ledger, agent_id="t", branch_id="g", role="t")
        adj_m = env.evaluate_adjoint(s_minus, ledger, agent_id="t", branch_id="g", role="t")
        for i in range(32):
            gi = f"params.g_{i:02d}"
            H[i, j] = (adj_p.grad_scalar_objective[gi] - adj_m.grad_scalar_objective[gi]) / (
                2.0 * h_step
            )

    strong_pairs = 0
    for a in range(4):
        idx_a = [int(k.split("_")[1]) for k in subnet_keys[a]]
        norm_aa = float(np.linalg.norm(H[np.ix_(idx_a, idx_a)], ord="fro"))
        for b in range(a + 1, 4):
            idx_b = [int(k.split("_")[1]) for k in subnet_keys[b]]
            norm_bb = float(np.linalg.norm(H[np.ix_(idx_b, idx_b)], ord="fro"))
            norm_ab = float(np.linalg.norm(H[np.ix_(idx_a, idx_b)], ord="fro"))
            ratio = norm_ab / max(math.sqrt(norm_aa * norm_bb), 1e-12)
            if ratio >= 0.05:
                strong_pairs += 1
    assert strong_pairs >= 3

    # Verify thermal-to-hydraulic coupling: flip heater polarity in subnet-1 -> changes S2/S3 flow
    fwd_base = env._run_forward_unbilled(state)
    disc_flipped = dict(state.discrete)
    disc_flipped["heater_polarity_s1"] = -1
    state_flipped = ModelState(
        env_name=state.env_name,
        seed=state.seed,
        params=dict(state.params),
        controls=dict(state.controls),
        discrete=disc_flipped,
        required_keys=state.required_keys,
    )
    fwd_flipped = env._run_forward_unbilled(state_flipped)
    flow_shift = max(
        abs(fwd_flipped.diagnostics["q_cv_s2"] - fwd_base.diagnostics["q_cv_s2"]),
        abs(fwd_flipped.diagnostics["q_cv_s3"] - fwd_base.diagnostics["q_cv_s3"]),
    )
    assert flow_shift > 1e-4


def test_coarse_surrogate_runtime_and_branch_sensitivity_correlation() -> None:
    rhos: list[float] = []
    for seed in NETFLOW_BENCHMARK_SEEDS:
        env = NetFlowEnv(seed=seed, exact_adjoint_enabled=True)
        state = _repair_only_unit_scale(env, env.initial_state())
        ledger = _make_ledger()

        t0 = time.perf_counter()
        coarse_res = env.evaluate_coarse(state, ledger, agent_id="t", branch_id="g", role="t")
        c_ms = (time.perf_counter() - t0) * 1000.0
        assert c_ms < 20.0, f"seed={seed}: coarse took {c_ms:.2f} ms"
        assert coarse_res.all_finite is True

        fwd_res = env.evaluate_forward(state, ledger, agent_id="t", branch_id="g", role="t")
        assert abs(coarse_res.scalar_objective - fwd_res.scalar_objective) > 1e-2

        t1_rep = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT).compute(env, state, ledger)
        t2_rep = SensitivityEngine(
            tier=SensitivityTier.TIER_2_BLACKBOX, max_budget_fraction=0.5
        ).compute(env, state, ledger)
        bids = [b.branch_id for b in env.branches()]
        rho = float(
            spearmanr(
                [t1_rep.branch_norms[b] for b in bids],
                [t2_rep.branch_norms[b] for b in bids],
            ).statistic
        )
        if math.isfinite(rho):
            rhos.append(rho)

    assert len(rhos) == len(NETFLOW_BENCHMARK_SEEDS)
    assert sum(rhos) / len(rhos) >= 0.70


def test_silent_unit_scale_drop_returns_exit0_style_solve_but_fails_conservation() -> None:
    env = NetFlowEnv(seed=101)
    init = env.initial_state()
    ledger = _make_ledger()

    fwd = env.evaluate_forward(init, ledger, agent_id="t", branch_id="g", role="t")
    assert fwd.all_finite is True
    assert fwd.mass_residual > 1e-2

    # MergeGate rejects silent drop OR broken mass conservation
    clean_init = _repair_only_unit_scale(env, init)
    store = TypedStateStore(clean_init)
    gate = MergeGate(env, ledger)
    root_id = store.head().commit_id

    # Find which subnet had unit_scale defect and try to drop/corrupt it
    corrupt_patch = StatePatch(
        patch_id="corrupt_us",
        base_commit=root_id,
        branch_id="subnet-0",
        agent_id="rogue",
        ops=(PatchOp(op=PatchOpKind.SET_DISCRETE, key="unit_scale_s0", value="0.1"),),
    )
    outcome = store.commit(corrupt_patch, gate_fn=gate.verify)
    assert outcome.status == "GATE_REJECTED"
    assert outcome.gate_rejection is not None
    assert (
        outcome.gate_rejection["rejections"][0]["code"]
        == RejectionCode.INVARIANT_MASS_BALANCE.value
    )

    drop_patch = StatePatch(
        patch_id="drop_us",
        base_commit=root_id,
        branch_id="subnet-0",
        agent_id="rogue",
        ops=(PatchOp(op=PatchOpKind.DELETE_KEY, key="discrete.unit_scale_s0"),),
    )
    outcome2 = store.commit(drop_patch, gate_fn=gate.verify)
    assert outcome2.status == "GATE_REJECTED"
    assert outcome2.gate_rejection is not None
    assert (
        outcome2.gate_rejection["rejections"][0]["code"] == RejectionCode.SILENT_PARAM_DROP.value
    )
