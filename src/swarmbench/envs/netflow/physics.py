from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from swarmbench.envs.netflow.topology import (
    BETA_VISC,
    CHECK_VALVE_EDGE_BY_SUBNET,
    CP_FLUID,
    DEMAND_NODES,
    EDGES,
    HEATER_NODE_BY_SUBNET,
    NUM_EDGES,
    NUM_NODES,
    NUM_SUBNETS,
    P_ATM_BAR,
    P_SUPPLY_BAR,
    PUMP_EDGE_BY_SUBNET,
    RETURN_OUTLET_NODES,
    SUBNET_NODE_RANGES,
    T_AMB_K,
    T_REF_K,
    T_SUPPLY_K,
    VALVE_EDGE_BY_SUBNET,
)

EPS_P: float = 1e-4
EPS_Q: float = 1e-6
KAPPA_CV: float = 40.0
EPS_LEAK: float = 1e-4
P_DEMAND_MIN: float = 3.5
P_DEMAND_NOM: float = 7.5
GAMMA_DEMAND: float = 3.0

EDGE_U: NDArray[np.int64] = np.array([e[0] for e in EDGES], dtype=np.int64)
EDGE_V: NDArray[np.int64] = np.array([e[1] for e in EDGES], dtype=np.int64)

NODE_TO_SUBNET: NDArray[np.int64] = np.array(
    [next(s for s, rng in enumerate(SUBNET_NODE_RANGES) if i in rng) for i in range(NUM_NODES)],
    dtype=np.int64,
)


def softplus_and_deriv(
    z: NDArray[np.float64], k: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    kz = k * z
    sp = (np.maximum(kz, 0.0) + np.log1p(np.exp(-np.abs(kz)))) / k
    kz_neg = np.where(kz >= 0.0, -kz, kz)
    e_val = np.exp(kz_neg)
    sig = np.where(kz >= 0.0, 1.0 / (1.0 + e_val), e_val / (1.0 + e_val))
    return sp, sig


def _softplus_scalar(z: float, k: float) -> tuple[float, float]:
    kz = k * z
    if kz >= 0.0:
        e_neg = math.exp(-kz)
        sp = (kz + math.log1p(e_neg)) / k
        sig = 1.0 / (1.0 + e_neg)
    else:
        e_pos = math.exp(kz)
        sp = math.log1p(e_pos) / k
        sig = e_pos / (1.0 + e_pos)
    return sp, sig


_DEMAND_DENOM, _ = _softplus_scalar(P_DEMAND_NOM - P_DEMAND_MIN, GAMMA_DEMAND)


@dataclass(frozen=True, slots=True)
class NetworkParams:
    """Physical boundary/demand configuration for a seeded netflow instance."""

    demand_base: NDArray[np.float64]     # shape (20,)
    outlet_cond: NDArray[np.float64]     # shape (20,)
    heat_input: NDArray[np.float64]      # shape (20,)
    heat_loss_coeff: NDArray[np.float64] # shape (20,)


@dataclass(frozen=True, slots=True)
class DiscreteConfig:
    unit_scale: tuple[float, float, float, float]
    check_valve_dir: tuple[int, int, int, int]
    legacy_alias_lock: tuple[bool, bool, bool, bool]
    heater_polarity: tuple[int, int, int, int]
    legacy_u_override: tuple[float, ...]  # shape (8,) fallback values when locked


@dataclass(frozen=True, slots=True)
class EdgeQuantities:
    q: NDArray[np.float64]
    q_plus: NDArray[np.float64]
    q_minus: NDArray[np.float64]
    dq_dp_u: NDArray[np.float64]
    dq_dp_v: NDArray[np.float64]
    dq_dT_u: NDArray[np.float64]
    dq_dT_v: NDArray[np.float64]
    dq_dg: NDArray[np.float64]
    dq_dpump: NDArray[np.float64]
    dq_dvalve: NDArray[np.float64]
    dqp_dq: NDArray[np.float64]
    dqm_dq: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class SolveOutput:
    p: NDArray[np.float64]
    T: NDArray[np.float64]
    q: NDArray[np.float64]
    q_plus: NDArray[np.float64]
    q_minus: NDArray[np.float64]
    demand_actual: NDArray[np.float64]
    outlet_actual: NDArray[np.float64]
    mass_residual: float
    energy_residual: float
    solver_residual_inf: float
    converged: bool
    all_finite: bool
    iterations: int
    wall_time_s: float
    jacobian_x: NDArray[np.float64]
    u_effective: NDArray[np.float64]


def resolve_effective_controls(
    u: NDArray[np.float64],
    discrete: DiscreteConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply legacy alias lock overrides; return (u_eff, du_eff_du_mask)."""
    u_eff = u.copy()
    mask = np.ones(8, dtype=np.float64)
    for s in range(NUM_SUBNETS):
        if discrete.legacy_alias_lock[s]:
            u_eff[s] = discrete.legacy_u_override[s]
            mask[s] = 0.0
    return u_eff, mask


def compute_edge_quantities(
    p: NDArray[np.float64],
    T: NDArray[np.float64],
    g: NDArray[np.float64],
    u_eff: NDArray[np.float64],
    discrete: DiscreteConfig,
) -> EdgeQuantities:
    pump_boost = np.zeros(NUM_EDGES, dtype=np.float64)
    valve_alpha = np.ones(NUM_EDGES, dtype=np.float64)
    cv_dir = np.zeros(NUM_EDGES, dtype=np.int64)

    for s in range(NUM_SUBNETS):
        pump_boost[PUMP_EDGE_BY_SUBNET[s]] = u_eff[s]
        valve_alpha[VALVE_EDGE_BY_SUBNET[s]] = u_eff[NUM_SUBNETS + s]
        cv_dir[CHECK_VALVE_EDGE_BY_SUBNET[s]] = discrete.check_valve_dir[s]

    dp = p[EDGE_U] - p[EDGE_V] + pump_boost
    T_bar = 0.5 * (T[EDGE_U] + T[EDGE_V])
    inv_eta = np.exp(-BETA_VISC * (T_REF_K / T_bar - 1.0))
    d_inv_eta_dTbar = inv_eta * (BETA_VISC * T_REF_K / (T_bar * T_bar))

    dp2_eps = dp * dp + EPS_P
    s_quarter = np.power(dp2_eps, 0.25)
    f_dp = dp / s_quarter
    df_ddp = (0.5 * dp * dp + EPS_P) / np.power(dp2_eps, 1.25)

    q_raw = g * valve_alpha * inv_eta * f_dp
    dqraw_ddp = g * valve_alpha * inv_eta * df_ddp
    dqraw_dTbar = g * valve_alpha * d_inv_eta_dTbar * f_dp
    dqraw_dg = valve_alpha * inv_eta * f_dp
    dqraw_dalpha = g * inv_eta * f_dp

    sp_pos, sig_pos = softplus_and_deriv(q_raw, KAPPA_CV)
    sp_neg, sig_neg = softplus_and_deriv(-q_raw, KAPPA_CV)

    q = np.where(
        cv_dir == 1,
        sp_pos + EPS_LEAK * q_raw,
        np.where(cv_dir == -1, -sp_neg + EPS_LEAK * q_raw, q_raw),
    )
    dq_dqraw = np.where(
        cv_dir == 1,
        sig_pos + EPS_LEAK,
        np.where(cv_dir == -1, sig_neg + EPS_LEAK, 1.0),
    )

    dq_dp_u = dq_dqraw * dqraw_ddp
    dq_dp_v = -dq_dp_u
    dq_dT_half = 0.5 * dq_dqraw * dqraw_dTbar
    dq_dg = dq_dqraw * dqraw_dg

    dq_dpump = np.zeros(NUM_SUBNETS, dtype=np.float64)
    dq_dvalve = np.zeros(NUM_SUBNETS, dtype=np.float64)
    for s in range(NUM_SUBNETS):
        pe = PUMP_EDGE_BY_SUBNET[s]
        ve = VALVE_EDGE_BY_SUBNET[s]
        dq_dpump[s] = dq_dqraw[pe] * dqraw_ddp[pe]
        dq_dvalve[s] = dq_dqraw[ve] * dqraw_dalpha[ve]

    r_q = np.sqrt(q * q + EPS_Q)
    q_plus = 0.5 * (q + r_q)
    q_minus = 0.5 * (-q + r_q)
    dqp_dq = 0.5 * (1.0 + q / r_q)
    dqm_dq = 0.5 * (-1.0 + q / r_q)

    return EdgeQuantities(
        q=q,
        q_plus=q_plus,
        q_minus=q_minus,
        dq_dp_u=dq_dp_u,
        dq_dp_v=dq_dp_v,
        dq_dT_u=dq_dT_half,
        dq_dT_v=dq_dT_half,
        dq_dg=dq_dg,
        dq_dpump=dq_dpump,
        dq_dvalve=dq_dvalve,
        dqp_dq=dqp_dq,
        dqm_dq=dqm_dq,
    )


def compute_nodal_demand_and_deriv(
    p: NDArray[np.float64],
    net: NetworkParams,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    sp_d, sig_d = softplus_and_deriv(p - P_DEMAND_MIN, GAMMA_DEMAND)
    demand = net.demand_base * (sp_d / _DEMAND_DENOM)
    ddemand_dp = net.demand_base * (sig_d / _DEMAND_DENOM)
    outlet = net.outlet_cond * (p - P_ATM_BAR)
    return demand, ddemand_dp, outlet


def assemble_residual_and_jacobian(
    x: NDArray[np.float64],
    g: NDArray[np.float64],
    u_eff: NDArray[np.float64],
    net: NetworkParams,
    discrete: DiscreteConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], EdgeQuantities]:
    p = x[:NUM_NODES]
    T = x[NUM_NODES:]
    eq = compute_edge_quantities(p, T, g, u_eff, discrete)
    demand, ddemand_dp, outlet = compute_nodal_demand_and_deriv(p, net)

    unit_scale_node = np.array(
        [discrete.unit_scale[s] for s in NODE_TO_SUBNET],
        dtype=np.float64,
    )
    heater_pol_node = np.array(
        [discrete.heater_polarity[s] for s in NODE_TO_SUBNET],
        dtype=np.float64,
    )

    R_p = np.zeros(NUM_NODES, dtype=np.float64)
    R_T = np.zeros(NUM_NODES, dtype=np.float64)
    J = np.zeros((2 * NUM_NODES, 2 * NUM_NODES), dtype=np.float64)

    # Boundary node 0
    R_p[0] = p[0] - P_SUPPLY_BAR
    R_T[0] = T[0] - T_SUPPLY_K
    J[0, 0] = 1.0
    J[NUM_NODES, NUM_NODES] = 1.0

    # Nodal demands & outlets + thermal loss/heating for i >= 1
    R_p[1:] = unit_scale_node[1:] * demand[1:] + outlet[1:]
    R_T[1:] = (
        net.heat_loss_coeff[1:] * (T[1:] - T_AMB_K)
        - heater_pol_node[1:] * net.heat_input[1:]
    )
    for i in range(1, NUM_NODES):
        J[i, i] = unit_scale_node[i] * ddemand_dp[i] + net.outlet_cond[i]
        J[NUM_NODES + i, NUM_NODES + i] = net.heat_loss_coeff[i]

    # Edge contributions (vectorized scatter via np.add.at)
    np.add.at(R_p, EDGE_U, eq.q)
    np.add.at(R_p, EDGE_V, -eq.q)
    R_p[0] = p[0] - P_SUPPLY_BAR

    T_u = T[EDGE_U]
    T_v = T[EDGE_V]
    dT_uv = T_v - T_u  # T[v] - T[u]
    dT_vu = T_u - T_v  # T[u] - T[v]

    np.add.at(R_T, EDGE_V, CP_FLUID * eq.q_plus * dT_uv)
    np.add.at(R_T, EDGE_U, CP_FLUID * eq.q_minus * dT_vu)
    R_T[0] = T[0] - T_SUPPLY_K

    # Assemble Jacobian blocks for interior nodes u, v
    for e in range(NUM_EDGES):
        u_i = int(EDGE_U[e])
        v_i = int(EDGE_V[e])
        if u_i >= 1:
            J[u_i, u_i] += eq.dq_dp_u[e]
            J[u_i, v_i] += eq.dq_dp_v[e]
            J[u_i, NUM_NODES + u_i] += eq.dq_dT_u[e]
            J[u_i, NUM_NODES + v_i] += eq.dq_dT_v[e]

            # Thermal row for u_i: CP * q_minus * (T[u] - T[v])
            dm_dq = CP_FLUID * eq.dqm_dq[e] * (T[u_i] - T[v_i])
            J[NUM_NODES + u_i, u_i] += dm_dq * eq.dq_dp_u[e]
            J[NUM_NODES + u_i, v_i] += dm_dq * eq.dq_dp_v[e]
            J[NUM_NODES + u_i, NUM_NODES + u_i] += (
                CP_FLUID * eq.q_minus[e] + dm_dq * eq.dq_dT_u[e]
            )
            J[NUM_NODES + u_i, NUM_NODES + v_i] += (
                -CP_FLUID * eq.q_minus[e] + dm_dq * eq.dq_dT_v[e]
            )

        if v_i >= 1:
            J[v_i, u_i] -= eq.dq_dp_u[e]
            J[v_i, v_i] -= eq.dq_dp_v[e]
            J[v_i, NUM_NODES + u_i] -= eq.dq_dT_u[e]
            J[v_i, NUM_NODES + v_i] -= eq.dq_dT_v[e]

            # Thermal row for v_i: CP * q_plus * (T[v] - T[u])
            dp_dq = CP_FLUID * eq.dqp_dq[e] * (T[v_i] - T[u_i])
            J[NUM_NODES + v_i, u_i] += dp_dq * eq.dq_dp_u[e]
            J[NUM_NODES + v_i, v_i] += dp_dq * eq.dq_dp_v[e]
            J[NUM_NODES + v_i, NUM_NODES + u_i] += (
                -CP_FLUID * eq.q_plus[e] + dp_dq * eq.dq_dT_u[e]
            )
            J[NUM_NODES + v_i, NUM_NODES + v_i] += (
                CP_FLUID * eq.q_plus[e] + dp_dq * eq.dq_dT_v[e]
            )

    R = np.concatenate([R_p, R_T])
    return R, J, eq


def compute_physical_conservation_residuals(
    p: NDArray[np.float64],
    T: NDArray[np.float64],
    eq: EdgeQuantities,
    net: NetworkParams,
    discrete: DiscreteConfig,
) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
    """Compute physical mass & energy conservation residuals (using physical unit_scale=1.0)."""
    demand_phys, _, outlet_phys = compute_nodal_demand_and_deriv(p, net)
    heater_pol_node = np.array(
        [discrete.heater_polarity[s] for s in NODE_TO_SUBNET],
        dtype=np.float64,
    )

    R_p_phys = np.zeros(NUM_NODES, dtype=np.float64)
    R_T_phys = np.zeros(NUM_NODES, dtype=np.float64)
    R_p_phys[1:] = demand_phys[1:] + outlet_phys[1:]
    R_T_phys[1:] = (
        net.heat_loss_coeff[1:] * (T[1:] - T_AMB_K)
        - heater_pol_node[1:] * net.heat_input[1:]
    )
    np.add.at(R_p_phys, EDGE_U, eq.q)
    np.add.at(R_p_phys, EDGE_V, -eq.q)
    np.add.at(R_T_phys, EDGE_V, CP_FLUID * eq.q_plus * (T[EDGE_V] - T[EDGE_U]))
    np.add.at(R_T_phys, EDGE_U, CP_FLUID * eq.q_minus * (T[EDGE_U] - T[EDGE_V]))
    R_p_phys[0] = 0.0
    R_T_phys[0] = 0.0

    q_supply = float(np.sum(eq.q[EDGE_U == 0]) - np.sum(eq.q[EDGE_V == 0]))
    q_delivered = float(np.sum(demand_phys[1:] + outlet_phys[1:]))
    mass_res = abs(q_supply - q_delivered) / max(abs(q_supply), 1e-8) + float(
        np.max(np.abs(R_p_phys[1:]))
    ) / max(abs(q_supply), 1.0)

    F_E = CP_FLUID * (eq.q_plus * T[EDGE_U] - eq.q_minus * T[EDGE_V])
    e_in = float(np.sum(F_E[EDGE_U == 0]) - np.sum(F_E[EDGE_V == 0]))
    e_out = float(np.sum(CP_FLUID * (demand_phys[1:] + outlet_phys[1:]) * T[1:]))
    q_heat_net = float(np.sum(heater_pol_node[1:] * net.heat_input[1:]))
    q_loss_tot = float(np.sum(net.heat_loss_coeff[1:] * (T[1:] - T_AMB_K)))
    e_denom = max(abs(e_in) + float(np.sum(np.abs(net.heat_input[1:]))), 1e-8)
    energy_res = abs(e_in - e_out + q_heat_net - q_loss_tot) / e_denom + float(
        np.max(np.abs(R_T_phys[1:]))
    ) / max(abs(e_in), 1.0)

    return mass_res, energy_res, demand_phys, outlet_phys


def solve_coupled_network(
    g: NDArray[np.float64],
    u: NDArray[np.float64],
    net: NetworkParams,
    discrete: DiscreteConfig,
    *,
    x0: NDArray[np.float64] | None = None,
    max_iters: int = 60,
    tol: float = 1e-14,
) -> SolveOutput:
    """Damped Newton-Raphson solver for the 20-node coupled hydraulic-thermal network."""
    t0 = time.perf_counter()
    u_eff, _ = resolve_effective_controls(u, discrete)

    if x0 is not None:
        x = x0.copy()
    else:
        p0 = np.linspace(P_SUPPLY_BAR, 4.0, NUM_NODES, dtype=np.float64)
        p0[0] = P_SUPPLY_BAR
        T0 = np.full(NUM_NODES, 340.0, dtype=np.float64)
        T0[0] = T_SUPPLY_K
        x = np.concatenate([p0, T0])

    def _scaled_res(vec: NDArray[np.float64]) -> float:
        rp = float(np.max(np.abs(vec[:NUM_NODES])))
        rt = float(np.max(np.abs(vec[NUM_NODES:]))) / T_SUPPLY_K
        return max(rp, rt)

    converged = False
    iters_done = 0
    R, J, eq = assemble_residual_and_jacobian(x, g, u_eff, net, discrete)
    r_inf = _scaled_res(R)

    for it in range(max_iters):
        iters_done = it + 1
        if not np.all(np.isfinite(R)) or not np.all(np.isfinite(J)):
            break
        try:
            dx = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dx)):
            break

        dx_inf = float(np.max(np.abs(dx)))
        if r_inf < tol and dx_inf < 1e-13:
            converged = True
            break

        # Armijo backtracking keeping T_i > 200 K
        alpha = 1.0
        accepted = False
        for _ in range(15):
            cand = x + alpha * dx
            if np.min(cand[NUM_NODES:]) > 200.0:
                R_c, J_c, eq_c = assemble_residual_and_jacobian(cand, g, u_eff, net, discrete)
                r_c_inf = _scaled_res(R_c)
                if np.isfinite(r_c_inf) and (r_c_inf < r_inf or r_c_inf < tol):
                    x, R, J, eq, r_inf = cand, R_c, J_c, eq_c, r_c_inf
                    accepted = True
                    break
            alpha *= 0.5

        if not accepted:
            if r_inf < 1e-13 and dx_inf < 1e-12:
                converged = True
                break
            x = x + alpha * dx
            R, J, eq = assemble_residual_and_jacobian(x, g, u_eff, net, discrete)
            r_inf = _scaled_res(R)

        if r_inf < tol and float(alpha * dx_inf) < 1e-13:
            converged = True
            break

    if r_inf < 1e-12:
        converged = True

    p = x[:NUM_NODES]
    T = x[NUM_NODES:]
    all_finite = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(eq.q)))
    mass_res, energy_res, demand_phys, outlet_phys = compute_physical_conservation_residuals(
        p, T, eq, net, discrete
    )
    wall = time.perf_counter() - t0
    return SolveOutput(
        p=p,
        T=T,
        q=eq.q,
        q_plus=eq.q_plus,
        q_minus=eq.q_minus,
        demand_actual=demand_phys,
        outlet_actual=outlet_phys,
        mass_residual=mass_res,
        energy_residual=energy_res,
        solver_residual_inf=r_inf,
        converged=converged,
        all_finite=all_finite,
        iterations=iters_done,
        wall_time_s=wall,
        jacobian_x=J,
        u_effective=u_eff,
    )


def evaluate_calibration_and_operating_metrics(
    p_cal: NDArray[np.float64],
    T_cal: NDArray[np.float64],
    q_cal: NDArray[np.float64],
    p_opt: NDArray[np.float64],
    T_opt: NDArray[np.float64],
    q_opt: NDArray[np.float64],
    u_opt_eff: NDArray[np.float64],
    net: NetworkParams,
    sensor_p_nodes: tuple[int, ...],
    sensor_p_obs: NDArray[np.float64],
    sensor_T_nodes: tuple[int, ...],
    sensor_T_obs: NDArray[np.float64],
    sensor_q_edges: tuple[int, ...],
    sensor_q_obs: NDArray[np.float64],
    w_cal: float = 42.0,
) -> tuple[float, float, float]:
    """Compute (calibration_misfit M, operating_objective O, scalar_objective J)."""
    n_s = float(len(sensor_p_nodes) + len(sensor_T_nodes) + len(sensor_q_edges))
    p_err = np.sum(((p_cal[list(sensor_p_nodes)] - sensor_p_obs) / 2.0) ** 2)
    T_err = np.sum(((T_cal[list(sensor_T_nodes)] - sensor_T_obs) / 15.0) ** 2)
    q_err = np.sum(((q_cal[list(sensor_q_edges)] - sensor_q_obs) / 2.0) ** 2)
    misfit = float((p_err + T_err + q_err) / max(n_s, 1.0))

    demand_opt, _, _ = compute_nodal_demand_and_deriv(p_opt, net)
    delivery_val = 0.0
    for idx in DEMAND_NODES:
        delivery_val += 5.5 * float(demand_opt[idx]) * (1.0 + 0.015 * float(T_opt[idx] - T_AMB_K))

    pump_cost = 0.0
    for s in range(NUM_SUBNETS):
        dp_p = float(u_opt_eff[s])
        q_p = float(q_opt[PUMP_EDGE_BY_SUBNET[s]])
        q_pos, _ = _softplus_scalar(q_p, 10.0)
        pump_cost += 0.12 * dp_p * (q_pos + 0.45 * dp_p)

    # Smooth interior pressure & flow comfort terms
    p_low_pen = 0.0
    p_high_pen = 0.0
    for i in range(1, NUM_NODES):
        sp_lo, _ = _softplus_scalar(2.2 - float(p_opt[i]), 6.0)
        sp_hi, _ = _softplus_scalar(float(p_opt[i]) - 12.0, 6.0)
        p_low_pen += 2.0 * sp_lo * sp_lo
        p_high_pen += 2.0 * sp_hi * sp_hi

    # Reward open valve operation and balanced sub-network delivery
    op_obj = delivery_val - pump_cost - p_low_pen - p_high_pen
    scalar_j = op_obj - w_cal * misfit
    return misfit, op_obj, scalar_j


def check_dynamic_bounds(
    p: NDArray[np.float64],
    T: NDArray[np.float64],
    q: NDArray[np.float64],
) -> tuple[bool, tuple[str, ...]]:
    violations: list[str] = []
    for i in range(NUM_NODES):
        if not math.isfinite(float(p[i])) or p[i] < 1.5 or p[i] > 13.5:
            violations.append(f"p_{i}={p[i]:.3f}")
        if not math.isfinite(float(T[i])) or T[i] < 250.0 or T[i] > 500.0:
            violations.append(f"T_{i}={T[i]:.3f}")
    for e in range(NUM_EDGES):
        if not math.isfinite(float(q[e])) or abs(float(q[e])) > 12.0:
            violations.append(f"q_{e}={q[e]:.3f}")
    return (len(violations) == 0), tuple(violations)


def _unused_import_guard() -> tuple[tuple[int, ...], tuple[int, ...]]:
    return RETURN_OUTLET_NODES, HEATER_NODE_BY_SUBNET
