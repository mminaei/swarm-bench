from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from swarmbench.envs.netflow.physics import (
    EDGE_U,
    EDGE_V,
    DiscreteConfig,
    NetworkParams,
    _softplus_scalar,
    compute_edge_quantities,
    compute_nodal_demand_and_deriv,
    evaluate_calibration_and_operating_metrics,
    resolve_effective_controls,
    solve_coupled_network,
)
from swarmbench.envs.netflow.topology import (
    CP_FLUID,
    DEMAND_NODES,
    NUM_CONTROLS,
    NUM_EDGES,
    NUM_NODES,
    NUM_SUBNETS,
    PUMP_EDGE_BY_SUBNET,
    T_AMB_K,
    VALVE_EDGE_BY_SUBNET,
)


@dataclass(frozen=True, slots=True)
class NetFlowAdjointOutput:
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    grad_misfit_g: NDArray[np.float64]
    grad_operating_g: NDArray[np.float64]
    grad_operating_u: NDArray[np.float64]
    grad_scalar_g: NDArray[np.float64]
    grad_scalar_u: NDArray[np.float64]
    wall_time_s: float


def _dR_dg_and_dR_du(
    p: NDArray[np.float64],
    T: NDArray[np.float64],
    g: NDArray[np.float64],
    u_eff: NDArray[np.float64],
    discrete: DiscreteConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact (40, 32) dR/dg and (40, 8) dR/du_eff matrices."""
    eq = compute_edge_quantities(p, T, g, u_eff, discrete)
    dR_dg = np.zeros((2 * NUM_NODES, NUM_EDGES), dtype=np.float64)
    dR_du = np.zeros((2 * NUM_NODES, NUM_CONTROLS), dtype=np.float64)

    for e in range(NUM_EDGES):
        u_i = int(EDGE_U[e])
        v_i = int(EDGE_V[e])
        dq_g = eq.dq_dg[e]
        if u_i >= 1:
            dR_dg[u_i, e] += dq_g
            dR_dg[NUM_NODES + u_i, e] += CP_FLUID * eq.dqm_dq[e] * (T[u_i] - T[v_i]) * dq_g
        if v_i >= 1:
            dR_dg[v_i, e] -= dq_g
            dR_dg[NUM_NODES + v_i, e] += CP_FLUID * eq.dqp_dq[e] * (T[v_i] - T[u_i]) * dq_g

    for s in range(NUM_SUBNETS):
        pe = PUMP_EDGE_BY_SUBNET[s]
        u_i, v_i = int(EDGE_U[pe]), int(EDGE_V[pe])
        dq_p = eq.dq_dpump[s]
        if u_i >= 1:
            dR_du[u_i, s] += dq_p
            dR_du[NUM_NODES + u_i, s] += CP_FLUID * eq.dqm_dq[pe] * (T[u_i] - T[v_i]) * dq_p
        if v_i >= 1:
            dR_du[v_i, s] -= dq_p
            dR_du[NUM_NODES + v_i, s] += CP_FLUID * eq.dqp_dq[pe] * (T[v_i] - T[u_i]) * dq_p

        ve = VALVE_EDGE_BY_SUBNET[s]
        vu_i, vv_i = int(EDGE_U[ve]), int(EDGE_V[ve])
        dq_v = eq.dq_dvalve[s]
        if vu_i >= 1:
            dR_du[vu_i, NUM_SUBNETS + s] += dq_v
            dR_du[NUM_NODES + vu_i, NUM_SUBNETS + s] += (
                CP_FLUID * eq.dqm_dq[ve] * (T[vu_i] - T[vv_i]) * dq_v
            )
        if vv_i >= 1:
            dR_du[vv_i, NUM_SUBNETS + s] -= dq_v
            dR_du[NUM_NODES + vv_i, NUM_SUBNETS + s] += (
                CP_FLUID * eq.dqp_dq[ve] * (T[vv_i] - T[vu_i]) * dq_v
            )

    return dR_dg, dR_du


def compute_exact_adjoint(
    g: NDArray[np.float64],
    u: NDArray[np.float64],
    u_hist: NDArray[np.float64],
    net: NetworkParams,
    discrete: DiscreteConfig,
    sensor_p_nodes: tuple[int, ...],
    sensor_p_obs: NDArray[np.float64],
    sensor_T_nodes: tuple[int, ...],
    sensor_T_obs: NDArray[np.float64],
    sensor_q_edges: tuple[int, ...],
    sensor_q_obs: NDArray[np.float64],
    *,
    w_cal: float = 42.0,
) -> NetFlowAdjointOutput:
    """Exact discrete adjoint for calibration misfit M, operating obj O, and J = O - w_cal*M."""
    t0 = time.perf_counter()

    # 1. Calibration regime (using u_hist directly with repaired/nominal or candidate discrete?
    # Note: calibration forward solve uses discrete config so u_hist respects same physics)
    sol_cal = solve_coupled_network(g, u_hist, net, discrete)
    eq_cal = compute_edge_quantities(sol_cal.p, sol_cal.T, g, sol_cal.u_effective, discrete)

    n_s = max(float(len(sensor_p_nodes) + len(sensor_T_nodes) + len(sensor_q_edges)), 1.0)
    dM_dx = np.zeros(2 * NUM_NODES, dtype=np.float64)
    dM_dg_exp = np.zeros(NUM_EDGES, dtype=np.float64)

    for idx_k, node_i in enumerate(sensor_p_nodes):
        dM_dx[node_i] += (2.0 / n_s) * (sol_cal.p[node_i] - sensor_p_obs[idx_k]) / 4.0
    for idx_k, node_i in enumerate(sensor_T_nodes):
        dM_dx[NUM_NODES + node_i] += (2.0 / n_s) * (sol_cal.T[node_i] - sensor_T_obs[idx_k]) / 225.0
    for idx_k, edge_e in enumerate(sensor_q_edges):
        dM_dq = (2.0 / n_s) * (sol_cal.q[edge_e] - sensor_q_obs[idx_k]) / 4.0
        u_i, v_i = int(EDGE_U[edge_e]), int(EDGE_V[edge_e])
        dM_dx[u_i] += dM_dq * eq_cal.dq_dp_u[edge_e]
        dM_dx[v_i] += dM_dq * eq_cal.dq_dp_v[edge_e]
        dM_dx[NUM_NODES + u_i] += dM_dq * eq_cal.dq_dT_u[edge_e]
        dM_dx[NUM_NODES + v_i] += dM_dq * eq_cal.dq_dT_v[edge_e]
        dM_dg_exp[edge_e] += dM_dq * eq_cal.dq_dg[edge_e]

    dR_dg_cal, _ = _dR_dg_and_dR_du(sol_cal.p, sol_cal.T, g, sol_cal.u_effective, discrete)
    lam_cal = np.linalg.solve(sol_cal.jacobian_x.T, -dM_dx)
    grad_M_g = dM_dg_exp + lam_cal @ dR_dg_cal

    # 2. Operating regime
    sol_opt = solve_coupled_network(g, u, net, discrete)
    u_eff, du_eff_mask = resolve_effective_controls(u, discrete)
    eq_opt = compute_edge_quantities(sol_opt.p, sol_opt.T, g, u_eff, discrete)
    demand_opt, ddemand_dp_opt, _ = compute_nodal_demand_and_deriv(sol_opt.p, net)

    dO_dx = np.zeros(2 * NUM_NODES, dtype=np.float64)
    dO_dg_exp = np.zeros(NUM_EDGES, dtype=np.float64)
    dO_du_exp = np.zeros(NUM_CONTROLS, dtype=np.float64)

    for idx in DEMAND_NODES:
        therm_factor = 1.0 + 0.015 * float(sol_opt.T[idx] - T_AMB_K)
        dO_dx[idx] += 5.5 * ddemand_dp_opt[idx] * therm_factor
        dO_dx[NUM_NODES + idx] += 5.5 * demand_opt[idx] * 0.015

    for s in range(NUM_SUBNETS):
        pe = PUMP_EDGE_BY_SUBNET[s]
        dp_p = float(u_eff[s])
        q_p = float(sol_opt.q[pe])
        q_pos, sig_q = _softplus_scalar(q_p, 10.0)
        dO_du_exp[s] -= 0.12 * (q_pos + 0.90 * dp_p)

        dO_dq_p = -0.12 * dp_p * sig_q
        u_i, v_i = int(EDGE_U[pe]), int(EDGE_V[pe])
        dO_dx[u_i] += dO_dq_p * eq_opt.dq_dp_u[pe]
        dO_dx[v_i] += dO_dq_p * eq_opt.dq_dp_v[pe]
        dO_dx[NUM_NODES + u_i] += dO_dq_p * eq_opt.dq_dT_u[pe]
        dO_dx[NUM_NODES + v_i] += dO_dq_p * eq_opt.dq_dT_v[pe]
        dO_dg_exp[pe] += dO_dq_p * eq_opt.dq_dg[pe]
        dO_du_exp[s] += dO_dq_p * eq_opt.dq_dpump[s]

        # If valve edge happened to equal pump edge (not the case here, but clean)
        ve = VALVE_EDGE_BY_SUBNET[s]
        if ve == pe:
            dO_du_exp[NUM_SUBNETS + s] += dO_dq_p * eq_opt.dq_dvalve[s]

    for i in range(1, NUM_NODES):
        sp_lo, sig_lo = _softplus_scalar(2.2 - float(sol_opt.p[i]), 6.0)
        sp_hi, sig_hi = _softplus_scalar(float(sol_opt.p[i]) - 12.0, 6.0)
        dO_dx[i] -= 4.0 * sp_lo * (-sig_lo)
        dO_dx[i] -= 4.0 * sp_hi * sig_hi

    dR_dg_opt, dR_du_opt = _dR_dg_and_dR_du(sol_opt.p, sol_opt.T, g, u_eff, discrete)
    lam_opt = np.linalg.solve(sol_opt.jacobian_x.T, -dO_dx)
    grad_O_g = dO_dg_exp + lam_opt @ dR_dg_opt
    grad_O_u_eff = dO_du_exp + lam_opt @ dR_du_opt
    grad_O_u = grad_O_u_eff * du_eff_mask

    misfit, op_obj, scalar_j = evaluate_calibration_and_operating_metrics(
        sol_cal.p,
        sol_cal.T,
        sol_cal.q,
        sol_opt.p,
        sol_opt.T,
        sol_opt.q,
        u_eff,
        net,
        sensor_p_nodes,
        sensor_p_obs,
        sensor_T_nodes,
        sensor_T_obs,
        sensor_q_edges,
        sensor_q_obs,
        w_cal=w_cal,
    )

    grad_J_g = grad_O_g - w_cal * grad_M_g
    grad_J_u = grad_O_u
    wall = time.perf_counter() - t0
    return NetFlowAdjointOutput(
        calibration_misfit=misfit,
        operating_objective=op_obj,
        scalar_objective=scalar_j,
        grad_misfit_g=grad_M_g,
        grad_operating_g=grad_O_g,
        grad_operating_u=grad_O_u,
        grad_scalar_g=grad_J_g,
        grad_scalar_u=grad_J_u,
        wall_time_s=wall,
    )
