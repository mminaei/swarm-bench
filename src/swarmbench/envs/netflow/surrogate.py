from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from swarmbench.envs.netflow.physics import (
    EDGE_U,
    EDGE_V,
    NODE_TO_SUBNET,
    DiscreteConfig,
    EdgeQuantities,
    NetworkParams,
    compute_edge_quantities,
    compute_nodal_demand_and_deriv,
    compute_physical_conservation_residuals,
    evaluate_calibration_and_operating_metrics,
    resolve_effective_controls,
)
from swarmbench.envs.netflow.topology import (
    CP_FLUID,
    NUM_NODES,
    NUM_SUBNETS,
    P_SUPPLY_BAR,
    SUBNET_EDGE_INDICES,
    T_AMB_K,
    T_SUPPLY_K,
)


@dataclass(frozen=True, slots=True)
class CoarseSolveOutput:
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    mass_residual: float
    all_finite: bool
    wall_time_s: float


def _coarsen_conductances(g: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lump each 5-node sub-network's 6 intra-subnet edges into one effective conductance."""
    g_coarse = g.copy()
    for s in range(NUM_SUBNETS):
        intra = list(SUBNET_EDGE_INDICES[s][:6])
        g_slice = np.maximum(g[intra], 1e-6)
        harm = len(g_slice) / float(np.sum(1.0 / g_slice))
        arith = float(np.mean(g_slice))
        g_bar = 0.5 * (harm + arith)
        g_coarse[intra] = g_bar
    return g_coarse


def _solve_decoupled_coarse(
    g_coarse: NDArray[np.float64],
    u_eff: NDArray[np.float64],
    net: NetworkParams,
    discrete: DiscreteConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Solve frozen-viscosity hydraulic pass (20x20) + 1-pass linear thermal pass (20x20)."""
    T_frozen = np.full(NUM_NODES, 335.0, dtype=np.float64)
    T_frozen[0] = T_SUPPLY_K

    unit_scale_node = np.array(
        [discrete.unit_scale[s] for s in NODE_TO_SUBNET],
        dtype=np.float64,
    )
    heater_pol_node = np.array(
        [discrete.heater_polarity[s] for s in NODE_TO_SUBNET],
        dtype=np.float64,
    )

    p = np.linspace(P_SUPPLY_BAR, 4.0, NUM_NODES, dtype=np.float64)
    p[0] = P_SUPPLY_BAR

    def _eval_hydraulic_residual(
        p_vec: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], EdgeQuantities, NDArray[np.float64]]:
        eq_l = compute_edge_quantities(p_vec, T_frozen, g_coarse, u_eff, discrete)
        demand, ddemand_dp, outlet = compute_nodal_demand_and_deriv(p_vec, net)
        rp = np.zeros(NUM_NODES, dtype=np.float64)
        rp[1:] = unit_scale_node[1:] * demand[1:] + outlet[1:]
        np.add.at(rp, EDGE_U, eq_l.q)
        np.add.at(rp, EDGE_V, -eq_l.q)
        rp[0] = p_vec[0] - P_SUPPLY_BAR
        return rp, eq_l, ddemand_dp

    R_p, eq, ddemand_dp = _eval_hydraulic_residual(p)
    r_inf = float(np.max(np.abs(R_p)))

    for _ in range(30):
        if r_inf < 1e-11:
            break

        J_p = np.zeros((NUM_NODES, NUM_NODES), dtype=np.float64)
        J_p[0, 0] = 1.0
        for i in range(1, NUM_NODES):
            J_p[i, i] = unit_scale_node[i] * ddemand_dp[i] + net.outlet_cond[i]
        for e in range(len(EDGE_U)):
            u_i = int(EDGE_U[e])
            v_i = int(EDGE_V[e])
            if u_i >= 1:
                J_p[u_i, u_i] += eq.dq_dp_u[e]
                J_p[u_i, v_i] += eq.dq_dp_v[e]
            if v_i >= 1:
                J_p[v_i, u_i] -= eq.dq_dp_u[e]
                J_p[v_i, v_i] -= eq.dq_dp_v[e]

        dp = np.linalg.solve(J_p, -R_p)
        step_max = float(np.max(np.abs(dp)))
        if step_max > 2.0:
            dp = dp * (2.0 / step_max)

        alpha = 1.0
        for _ in range(12):
            cand = p + alpha * dp
            cand[0] = P_SUPPLY_BAR
            R_c, eq_c, ddemand_c = _eval_hydraulic_residual(cand)
            rc = float(np.max(np.abs(R_c)))
            if np.isfinite(rc) and (rc < r_inf or rc < 1e-11):
                p, R_p, eq, ddemand_dp, r_inf = cand, R_c, eq_c, ddemand_c, rc
                break
            alpha *= 0.5
        else:
            p = p + alpha * dp
            p[0] = P_SUPPLY_BAR
            R_p, eq, ddemand_dp = _eval_hydraulic_residual(p)
            r_inf = float(np.max(np.abs(R_p)))

    # 1-pass decoupled linear thermal solve
    A_T = np.zeros((NUM_NODES, NUM_NODES), dtype=np.float64)
    b_T = np.zeros(NUM_NODES, dtype=np.float64)
    A_T[0, 0] = 1.0
    b_T[0] = T_SUPPLY_K
    for i in range(1, NUM_NODES):
        A_T[i, i] = net.heat_loss_coeff[i]
        b_T[i] = net.heat_loss_coeff[i] * T_AMB_K + heater_pol_node[i] * net.heat_input[i]

    for e in range(len(EDGE_U)):
        u_i = int(EDGE_U[e])
        v_i = int(EDGE_V[e])
        if v_i >= 1:
            A_T[v_i, v_i] += CP_FLUID * eq.q_plus[e]
            A_T[v_i, u_i] -= CP_FLUID * eq.q_plus[e]
        if u_i >= 1:
            A_T[u_i, u_i] += CP_FLUID * eq.q_minus[e]
            A_T[u_i, v_i] -= CP_FLUID * eq.q_minus[e]

    T = np.linalg.solve(A_T, b_T)
    mass_res, _, _, _ = compute_physical_conservation_residuals(p, T, eq, net, discrete)
    return p, T, eq.q, mass_res


def solve_coarse_surrogate(
    g: NDArray[np.float64],
    u: NDArray[np.float64],
    u_hist: NDArray[np.float64],
    net: NetworkParams,
    discrete: DiscreteConfig,
    sensor_p_nodes: tuple[int, ...],
    sensor_p_obs: NDArray[np.float64],
    sensor_T_nodes: tuple[int, ...] = (),
    sensor_T_obs: NDArray[np.float64] | None = None,
    sensor_q_edges: tuple[int, ...] = (),
    sensor_q_obs: NDArray[np.float64] | None = None,
    *,
    w_cal: float = 42.0,
) -> CoarseSolveOutput:
    """Lumped-conductance, decoupled-viscosity coarse proxy (< 2 ms)."""
    t0 = time.perf_counter()
    g_coarse = _coarsen_conductances(g)
    u_eff, _ = resolve_effective_controls(u, discrete)
    u_hist_eff, _ = resolve_effective_controls(u_hist, discrete)

    p_cal, T_cal, q_cal, _ = _solve_decoupled_coarse(g_coarse, u_hist_eff, net, discrete)
    p_opt, T_opt, q_opt, mass_res = _solve_decoupled_coarse(g_coarse, u_eff, net, discrete)

    misfit, op_obj, scalar_j = evaluate_calibration_and_operating_metrics(
        p_cal,
        T_cal,
        q_cal,
        p_opt,
        T_opt,
        q_opt,
        u_eff,
        net,
        sensor_p_nodes,
        sensor_p_obs,
        sensor_T_nodes,
        sensor_T_obs if sensor_T_obs is not None else np.zeros(0, dtype=np.float64),
        sensor_q_edges,
        sensor_q_obs if sensor_q_obs is not None else np.zeros(0, dtype=np.float64),
        w_cal=w_cal,
    )
    wall = time.perf_counter() - t0
    all_finite = bool(
        np.all(np.isfinite(p_opt))
        and np.all(np.isfinite(T_opt))
        and np.isfinite(scalar_j)
    )
    return CoarseSolveOutput(
        calibration_misfit=misfit,
        operating_objective=op_obj,
        scalar_objective=scalar_j,
        mass_residual=mass_res,
        all_finite=all_finite,
        wall_time_s=wall,
    )
