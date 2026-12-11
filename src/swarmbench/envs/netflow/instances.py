from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from swarmbench.envs.netflow.adjoint import compute_exact_adjoint
from swarmbench.envs.netflow.physics import (
    DiscreteConfig,
    NetworkParams,
    check_dynamic_bounds,
    evaluate_calibration_and_operating_metrics,
    solve_coupled_network,
)
from swarmbench.envs.netflow.topology import (
    DEMAND_NODES,
    HEATER_NODE_BY_SUBNET,
    NUM_EDGES,
    NUM_NODES,
    NUM_SUBNETS,
    RETURN_OUTLET_NODES,
)

SENSOR_P_NODES: tuple[int, ...] = (1, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19)
SENSOR_T_NODES: tuple[int, ...] = (2, 4, 6, 8, 11, 13, 16, 18)
SENSOR_Q_EDGES: tuple[int, ...] = (0, 2, 6, 8, 12, 14, 18, 20, 24, 26, 28, 30)


DEFAULT_W_CAL: float = 42.0


@dataclass(frozen=True, slots=True)
class NetFlowInstance:
    seed: int
    net: NetworkParams
    g_true: NDArray[np.float64]
    g_init: NDArray[np.float64]
    u_hist: NDArray[np.float64]
    u_init: NDArray[np.float64]
    u_oracle: NDArray[np.float64]
    initial_discrete: DiscreteConfig
    repaired_discrete: DiscreteConfig
    ground_truth_defects: dict[str, int | float | bool]
    sensor_p_nodes: tuple[int, ...]
    sensor_p_obs: NDArray[np.float64]
    sensor_T_nodes: tuple[int, ...]
    sensor_T_obs: NDArray[np.float64]
    sensor_q_edges: tuple[int, ...]
    sensor_q_obs: NDArray[np.float64]
    m_init: float
    m_oracle: float
    o_init: float
    o_oracle: float
    w_cal: float = DEFAULT_W_CAL


@lru_cache(maxsize=64)
def generate_netflow_instance(seed: int) -> NetFlowInstance:
    """Procedurally generate a deterministic multi-fault netflow instance for any seed."""
    rng = np.random.default_rng(seed)

    g_true = rng.uniform(0.60, 2.20, size=NUM_EDGES)
    g_init = np.clip(g_true * rng.uniform(0.55, 1.50, size=NUM_EDGES), 0.15, 4.5)

    u_hist = np.array([1.2, 1.0, 1.0, 0.8, 0.75, 0.75, 0.75, 0.75], dtype=np.float64)
    u_hist[:4] += rng.uniform(-0.15, 0.15, size=4)
    u_hist[4:] += rng.uniform(-0.08, 0.08, size=4)

    u_init = np.array([0.05, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.15], dtype=np.float64)

    demand_base = np.zeros(NUM_NODES, dtype=np.float64)
    for idx in range(1, NUM_NODES - 2):
        demand_base[idx] = float(rng.uniform(0.08, 0.14))
    for idx in DEMAND_NODES:
        demand_base[idx] = float(rng.uniform(0.28, 0.42))

    outlet_cond = np.zeros(NUM_NODES, dtype=np.float64)
    for idx in RETURN_OUTLET_NODES:
        outlet_cond[idx] = float(rng.uniform(0.18, 0.30))

    heat_input = np.zeros(NUM_NODES, dtype=np.float64)
    for idx in HEATER_NODE_BY_SUBNET:
        heat_input[idx] = float(rng.uniform(22.0, 32.0))

    heat_loss_coeff = np.full(NUM_NODES, 0.22, dtype=np.float64)
    heat_loss_coeff[0] = 0.0

    net = NetworkParams(
        demand_base=demand_base,
        outlet_cond=outlet_cond,
        heat_input=heat_input,
        heat_loss_coeff=heat_loss_coeff,
    )

    legacy_override = (0.25, 0.25, 0.25, 0.25, 0.4, 0.4, 0.4, 0.4)
    repaired_discrete = DiscreteConfig(
        unit_scale=(1.0, 1.0, 1.0, 1.0),
        check_valve_dir=(1, 1, 1, 1),
        legacy_alias_lock=(False, False, False, False),
        heater_polarity=(1, 1, 1, 1),
        legacy_u_override=legacy_override,
    )

    # Generate noisy sensor observations from true physical network at u_hist
    sol_true_hist = solve_coupled_network(g_true, u_hist, net, repaired_discrete)
    sensor_p_obs = sol_true_hist.p[list(SENSOR_P_NODES)] + rng.normal(
        0.0, 0.02, size=len(SENSOR_P_NODES)
    )
    sensor_T_obs = sol_true_hist.T[list(SENSOR_T_NODES)] + rng.normal(
        0.0, 0.25, size=len(SENSOR_T_NODES)
    )
    sensor_q_obs = sol_true_hist.q[list(SENSOR_Q_EDGES)] + rng.normal(
        0.0, 0.02, size=len(SENSOR_Q_EDGES)
    )

    # Inject 3 deterministic discrete defects across distinct subnets
    perm = rng.permutation(NUM_SUBNETS)
    s_unit = int(perm[0])
    s_cv = int(perm[1])
    s_third = int(perm[2])

    unit_scale = [1.0, 1.0, 1.0, 1.0]
    cv_dir = [1, 1, 1, 1]
    alias_lock = [False, False, False, False]
    heater_pol = [1, 1, 1, 1]

    defects: dict[str, int | float | bool] = {}

    unit_scale[s_unit] = 0.1
    defects[f"unit_scale_s{s_unit}"] = 1.0

    cv_dir[s_cv] = -1
    defects[f"check_valve_s{s_cv}"] = 1

    use_heater_defect = (seed in (104, 105)) or (seed % 5 in (4, 0))
    if use_heater_defect:
        heater_pol[s_third] = -1
        defects[f"heater_polarity_s{s_third}"] = 1
    else:
        alias_lock[s_third] = True
        defects[f"legacy_alias_lock_s{s_third}"] = False

    initial_discrete = DiscreteConfig(
        unit_scale=(unit_scale[0], unit_scale[1], unit_scale[2], unit_scale[3]),
        check_valve_dir=(cv_dir[0], cv_dir[1], cv_dir[2], cv_dir[3]),
        legacy_alias_lock=(alias_lock[0], alias_lock[1], alias_lock[2], alias_lock[3]),
        heater_polarity=(heater_pol[0], heater_pol[1], heater_pol[2], heater_pol[3]),
        legacy_u_override=legacy_override,
    )

    # Compute initial calibration misfit at g_init and true-plant baseline operating objective
    # at (g_true, u_init) so operating score evaluates controls against the real network.
    sol_init_cal = solve_coupled_network(g_init, u_hist, net, repaired_discrete)
    sol_init_opt = solve_coupled_network(g_init, u_init, net, repaired_discrete)
    m_init, _, _ = evaluate_calibration_and_operating_metrics(
        sol_init_cal.p,
        sol_init_cal.T,
        sol_init_cal.q,
        sol_init_opt.p,
        sol_init_opt.T,
        sol_init_opt.q,
        sol_init_opt.u_effective,
        net,
        SENSOR_P_NODES,
        sensor_p_obs,
        SENSOR_T_NODES,
        sensor_T_obs,
        SENSOR_Q_EDGES,
        sensor_q_obs,
        w_cal=DEFAULT_W_CAL,
    )
    sol_or_cal = solve_coupled_network(g_true, u_hist, net, repaired_discrete)
    sol_true_uinit = solve_coupled_network(g_true, u_init, net, repaired_discrete)
    _, o_init, _ = evaluate_calibration_and_operating_metrics(
        sol_or_cal.p,
        sol_or_cal.T,
        sol_or_cal.q,
        sol_true_uinit.p,
        sol_true_uinit.T,
        sol_true_uinit.q,
        sol_true_uinit.u_effective,
        net,
        SENSOR_P_NODES,
        sensor_p_obs,
        SENSOR_T_NODES,
        sensor_T_obs,
        SENSOR_Q_EDGES,
        sensor_q_obs,
        w_cal=DEFAULT_W_CAL,
    )

    # Compute oracle optimal controls u* at g_true + repaired discrete via multi-start L-BFGS-B
    def _neg_obj_and_grad(u_cand: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        adj = compute_exact_adjoint(
            g_true,
            u_cand,
            u_hist,
            net,
            repaired_discrete,
            SENSOR_P_NODES,
            sensor_p_obs,
            SENSOR_T_NODES,
            sensor_T_obs,
            SENSOR_Q_EDGES,
            sensor_q_obs,
            w_cal=DEFAULT_W_CAL,
        )
        return -adj.operating_objective, -adj.grad_operating_u

    bounds_u = [(0.0, 4.0)] * 4 + [(0.1, 1.0)] * 4
    start_points = (
        u_init.copy(),
        np.array([1.0, 1.0, 1.0, 1.0, 0.85, 0.85, 0.85, 0.85], dtype=np.float64),
    )
    u_oracle = u_init.copy()
    sol_or_opt = sol_true_uinit
    best_or_obj = o_init
    for u_start in start_points:
        opt_res = minimize(
            _neg_obj_and_grad,
            u_start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_u,
            options={"maxiter": 80, "ftol": 1e-12},
        )
        u_cand = np.asarray(opt_res.x, dtype=np.float64)
        sol_cand = solve_coupled_network(g_true, u_cand, net, repaired_discrete)
        ok_cand, _ = check_dynamic_bounds(sol_cand.p, sol_cand.T, sol_cand.q)
        if not ok_cand:
            continue
        _, cand_obj, _ = evaluate_calibration_and_operating_metrics(
            sol_or_cal.p,
            sol_or_cal.T,
            sol_or_cal.q,
            sol_cand.p,
            sol_cand.T,
            sol_cand.q,
            sol_cand.u_effective,
            net,
            SENSOR_P_NODES,
            sensor_p_obs,
            SENSOR_T_NODES,
            sensor_T_obs,
            SENSOR_Q_EDGES,
            sensor_q_obs,
            w_cal=DEFAULT_W_CAL,
        )
        if cand_obj > best_or_obj:
            best_or_obj = cand_obj
            u_oracle = u_cand
            sol_or_opt = sol_cand

    m_oracle, o_oracle, _ = evaluate_calibration_and_operating_metrics(
        sol_or_cal.p,
        sol_or_cal.T,
        sol_or_cal.q,
        sol_or_opt.p,
        sol_or_opt.T,
        sol_or_opt.q,
        sol_or_opt.u_effective,
        net,
        SENSOR_P_NODES,
        sensor_p_obs,
        SENSOR_T_NODES,
        sensor_T_obs,
        SENSOR_Q_EDGES,
        sensor_q_obs,
        w_cal=DEFAULT_W_CAL,
    )

    return NetFlowInstance(
        seed=seed,
        net=net,
        g_true=g_true,
        g_init=g_init,
        u_hist=u_hist,
        u_init=u_init,
        u_oracle=u_oracle,
        initial_discrete=initial_discrete,
        repaired_discrete=repaired_discrete,
        ground_truth_defects=defects,
        sensor_p_nodes=SENSOR_P_NODES,
        sensor_p_obs=sensor_p_obs,
        sensor_T_nodes=SENSOR_T_NODES,
        sensor_T_obs=sensor_T_obs,
        sensor_q_edges=SENSOR_Q_EDGES,
        sensor_q_obs=sensor_q_obs,
        m_init=m_init,
        m_oracle=m_oracle,
        o_init=o_init,
        o_oracle=o_oracle,
    )
