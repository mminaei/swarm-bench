from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from swarmbench.config import CONSERVATION_RESIDUAL_TOL
from swarmbench.envs.base import (
    AdjointDisabledError,
    AdjointResult,
    CoarseResult,
    EngineeringEnv,
    EnvScoreBreakdown,
    ForwardResult,
    SubproblemBranchSpec,
)
from swarmbench.envs.netflow.adjoint import compute_exact_adjoint
from swarmbench.envs.netflow.instances import NetFlowInstance, generate_netflow_instance
from swarmbench.envs.netflow.physics import (
    DiscreteConfig,
    check_dynamic_bounds,
    evaluate_calibration_and_operating_metrics,
    solve_coupled_network,
)
from swarmbench.envs.netflow.surrogate import solve_coarse_surrogate
from swarmbench.envs.netflow.topology import (
    CHECK_VALVE_EDGE_BY_SUBNET,
    CONTROL_KEYS,
    HEATER_NODE_BY_SUBNET,
    NUM_EDGES,
    NUM_NODES,
    NUM_SUBNETS,
    PARAM_KEYS,
    SUBNET_EDGE_INDICES,
)
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import SolverOpKind
from swarmbench.state.models import ModelState


def _discrete_from_state(state: ModelState, template: DiscreteConfig) -> DiscreteConfig:
    def _get_float(key: str, default: float) -> float:
        val = state.discrete.get(key)
        if val is None or isinstance(val, bool):
            return default
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _get_int(key: str, default: int) -> int:
        val = state.discrete.get(key)
        if val is None or isinstance(val, bool) or not isinstance(val, int | float):
            return default
        return int(val)

    def _get_bool(key: str, default: bool) -> bool:
        val = state.discrete.get(key)
        if isinstance(val, bool):
            return val
        return default

    return DiscreteConfig(
        unit_scale=(
            _get_float("unit_scale_s0", 1.0),
            _get_float("unit_scale_s1", 1.0),
            _get_float("unit_scale_s2", 1.0),
            _get_float("unit_scale_s3", 1.0),
        ),
        check_valve_dir=(
            _get_int("check_valve_s0", 1),
            _get_int("check_valve_s1", 1),
            _get_int("check_valve_s2", 1),
            _get_int("check_valve_s3", 1),
        ),
        legacy_alias_lock=(
            _get_bool("legacy_alias_lock_s0", False),
            _get_bool("legacy_alias_lock_s1", False),
            _get_bool("legacy_alias_lock_s2", False),
            _get_bool("legacy_alias_lock_s3", False),
        ),
        heater_polarity=(
            _get_int("heater_polarity_s0", 1),
            _get_int("heater_polarity_s1", 1),
            _get_int("heater_polarity_s2", 1),
            _get_int("heater_polarity_s3", 1),
        ),
        legacy_u_override=template.legacy_u_override,
    )


def _vectors_from_state(state: ModelState) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    g = np.array([state.params[k] for k in PARAM_KEYS], dtype=np.float64)
    u = np.array([state.controls[k] for k in CONTROL_KEYS], dtype=np.float64)
    return g, u


class NetFlowEnv(EngineeringEnv):
    """Track 2: 20-node, 32-edge, 4-subnetwork nonlinear coupled hydraulic-thermal env."""

    def __init__(self, *, seed: int = 101, exact_adjoint_enabled: bool = True) -> None:
        super().__init__(
            name="netflow",
            seed=seed,
            exact_adjoint_enabled=exact_adjoint_enabled,
        )
        self._instance: NetFlowInstance = generate_netflow_instance(seed)

    @property
    def instance(self) -> NetFlowInstance:
        return self._instance

    def problem_spec_dict(self) -> dict[str, object]:
        return {
            "env": "netflow",
            "schema_version": "1.0.0",
            "seed": self.seed,
            "num_nodes": NUM_NODES,
            "num_edges": NUM_EDGES,
            "num_subnets": NUM_SUBNETS,
            "exact_adjoint_enabled": self.exact_adjoint_enabled,
        }

    def initial_state(self) -> ModelState:
        inst = self._instance
        params = {f"g_{e:02d}": float(inst.g_init[e]) for e in range(NUM_EDGES)}
        controls: dict[str, float] = {}
        for s in range(NUM_SUBNETS):
            controls[f"pump_{s}"] = float(inst.u_init[s])
            controls[f"valve_{s}"] = float(inst.u_init[NUM_SUBNETS + s])

        discrete: dict[str, int | str | bool] = {}
        for s in range(NUM_SUBNETS):
            us = inst.initial_discrete.unit_scale[s]
            discrete[f"unit_scale_s{s}"] = "1.0" if abs(us - 1.0) < 1e-9 else f"{us:.1f}"
            discrete[f"check_valve_s{s}"] = int(inst.initial_discrete.check_valve_dir[s])
            discrete[f"legacy_alias_lock_s{s}"] = bool(inst.initial_discrete.legacy_alias_lock[s])
            discrete[f"heater_polarity_s{s}"] = int(inst.initial_discrete.heater_polarity[s])

        required = tuple(
            [f"discrete.unit_scale_s{s}" for s in range(NUM_SUBNETS)]
            + [f"params.g_{e:02d}" for e in range(NUM_EDGES)]
        )
        return ModelState(
            env_name="netflow",
            seed=self.seed,
            params=params,
            controls=controls,
            discrete=discrete,
            required_keys=required,
        )

    def repaired_ground_truth_state(self) -> ModelState:
        """Helper returning the ground-truth repaired state with optimal controls (for testing)."""
        inst = self._instance
        base = self.initial_state()
        params = {f"g_{e:02d}": float(inst.g_true[e]) for e in range(NUM_EDGES)}
        controls: dict[str, float] = {}
        for s in range(NUM_SUBNETS):
            controls[f"pump_{s}"] = float(inst.u_oracle[s])
            controls[f"valve_{s}"] = float(inst.u_oracle[NUM_SUBNETS + s])
        discrete = dict(base.discrete)
        for s in range(NUM_SUBNETS):
            discrete[f"unit_scale_s{s}"] = "1.0"
            discrete[f"check_valve_s{s}"] = 1
            discrete[f"legacy_alias_lock_s{s}"] = False
            discrete[f"heater_polarity_s{s}"] = 1
        return ModelState(
            schema_version=base.schema_version,
            env_name=base.env_name,
            seed=base.seed,
            params=params,
            controls=controls,
            discrete=discrete,
            required_keys=base.required_keys,
        )

    def branches(self) -> tuple[SubproblemBranchSpec, ...]:
        return tuple(
            SubproblemBranchSpec(
                branch_id=f"subnet-{s}",
                description=(
                    f"Sub-network {s} conductances, pump/valve controls, and discrete config"
                ),
                param_keys=tuple(f"g_{e:02d}" for e in SUBNET_EDGE_INDICES[s]),
                control_keys=(f"pump_{s}", f"valve_{s}"),
                discrete_keys=(
                    f"unit_scale_s{s}",
                    f"check_valve_s{s}",
                    f"legacy_alias_lock_s{s}",
                    f"heater_polarity_s{s}",
                ),
            )
            for s in range(NUM_SUBNETS)
        )

    def static_bounds(self) -> dict[str, tuple[float, float]]:
        bounds: dict[str, tuple[float, float]] = {
            f"params.g_{e:02d}": (0.05, 5.0) for e in range(NUM_EDGES)
        }
        for s in range(NUM_SUBNETS):
            bounds[f"controls.pump_{s}"] = (0.0, 4.0)
            bounds[f"controls.valve_{s}"] = (0.1, 1.0)
        return bounds

    def branch_invariant_severity(self, state: ModelState, fwd: ForwardResult) -> dict[str, float]:
        """Observable-only severity per subnet (never reads instance.ground_truth_defects)."""
        sev: dict[str, float] = {}
        for s in range(NUM_SUBNETS):
            score = 0.0
            us_raw = state.discrete.get(f"unit_scale_s{s}", "1.0")
            try:
                us_val = float(us_raw)
            except (TypeError, ValueError):
                us_val = 0.0
            if abs(us_val - 1.0) > 1e-6:
                score += 1.0
            if fwd.mass_residual >= CONSERVATION_RESIDUAL_TOL and abs(us_val - 1.0) > 1e-6:
                score += 0.5

            q_cv = fwd.diagnostics.get(f"q_cv_s{s}", 0.0)
            if q_cv < -1e-2 or state.discrete.get(f"check_valve_s{s}", 1) != 1:
                score += 0.6

            t_heat = fwd.diagnostics.get(f"T_heater_s{s}", 340.0)
            if t_heat < 325.0 or state.discrete.get(f"heater_polarity_s{s}", 1) != 1:
                score += 0.4

            if bool(state.discrete.get(f"legacy_alias_lock_s{s}", False)):
                score += 0.4

            sev[f"subnet-{s}"] = score
        return sev

    def _run_forward_unbilled(self, state: ModelState) -> ForwardResult:
        inst = self._instance
        g, u = _vectors_from_state(state)
        disc = _discrete_from_state(state, inst.repaired_discrete)

        sol_cal = solve_coupled_network(g, inst.u_hist, inst.net, disc)
        sol_opt = solve_coupled_network(g, u, inst.net, disc)

        misfit, op_obj, scalar_j = evaluate_calibration_and_operating_metrics(
            sol_cal.p,
            sol_cal.T,
            sol_cal.q,
            sol_opt.p,
            sol_opt.T,
            sol_opt.q,
            sol_opt.u_effective,
            inst.net,
            inst.sensor_p_nodes,
            inst.sensor_p_obs,
            inst.sensor_T_nodes,
            inst.sensor_T_obs,
            inst.sensor_q_edges,
            inst.sensor_q_obs,
            w_cal=inst.w_cal,
        )

        all_finite = (
            sol_cal.all_finite
            and sol_opt.all_finite
            and math.isfinite(misfit)
            and math.isfinite(op_obj)
            and math.isfinite(scalar_j)
        )
        dyn_ok, dyn_viol = check_dynamic_bounds(sol_opt.p, sol_opt.T, sol_opt.q)

        diags: dict[str, float] = {}
        for s in range(NUM_SUBNETS):
            diags[f"q_cv_s{s}"] = float(sol_opt.q[CHECK_VALVE_EDGE_BY_SUBNET[s]])
            diags[f"T_heater_s{s}"] = float(sol_opt.T[HEATER_NODE_BY_SUBNET[s]])

        return ForwardResult(
            state_hash=state.state_hash(),
            calibration_misfit=misfit,
            operating_objective=op_obj,
            scalar_objective=scalar_j,
            mass_residual=max(sol_opt.mass_residual, sol_cal.mass_residual),
            energy_residual=max(sol_opt.energy_residual, sol_cal.energy_residual),
            all_finite=all_finite,
            dynamic_bounds_ok=dyn_ok,
            dynamic_bound_violations=dyn_viol,
            active_node_count=NUM_NODES if all_finite else 0,
            expected_node_count=NUM_NODES,
            saturation_sum_error=0.0,
            diagnostics=diags,
            wall_time_s=sol_cal.wall_time_s + sol_opt.wall_time_s,
        )

    def evaluate_forward(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ForwardResult:
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.FORWARD,
            agent_id=agent_id,
            branch_id=branch_id,
            role=role,
        )
        self._forward_call_count += 1
        out = self._run_forward_unbilled(state)
        ledger.settle_solver(res, wall_time_s=out.wall_time_s)
        return out

    def evaluate_adjoint(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> AdjointResult:
        if not self.exact_adjoint_enabled:
            raise AdjointDisabledError("Exact adjoint disabled on NetFlowEnv")
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.ADJOINT,
            agent_id=agent_id,
            branch_id=branch_id,
            role=role,
        )
        self._adjoint_call_count += 1
        inst = self._instance
        g, u = _vectors_from_state(state)
        disc = _discrete_from_state(state, inst.repaired_discrete)

        adj_out = compute_exact_adjoint(
            g,
            u,
            inst.u_hist,
            inst.net,
            disc,
            inst.sensor_p_nodes,
            inst.sensor_p_obs,
            inst.sensor_T_nodes,
            inst.sensor_T_obs,
            inst.sensor_q_edges,
            inst.sensor_q_obs,
            w_cal=inst.w_cal,
        )
        fwd = self._run_forward_unbilled(state)
        ledger.settle_solver(res, wall_time_s=adj_out.wall_time_s)

        qkeys = tuple([f"params.{k}" for k in PARAM_KEYS] + [f"controls.{k}" for k in CONTROL_KEYS])
        grad_j: dict[str, float] = {}
        grad_m: dict[str, float] = {}
        grad_o: dict[str, float] = {}
        for e, k in enumerate(PARAM_KEYS):
            qk = f"params.{k}"
            grad_j[qk] = float(adj_out.grad_scalar_g[e])
            grad_m[qk] = float(adj_out.grad_misfit_g[e])
            grad_o[qk] = float(adj_out.grad_operating_g[e])
        for c, k in enumerate(CONTROL_KEYS):
            qk = f"controls.{k}"
            grad_j[qk] = float(adj_out.grad_scalar_u[c])
            grad_m[qk] = 0.0
            grad_o[qk] = float(adj_out.grad_operating_u[c])

        return AdjointResult(
            forward=fwd,
            param_keys=qkeys,
            grad_scalar_objective=grad_j,
            grad_calibration_misfit=grad_m,
            grad_operating_objective=grad_o,
            wall_time_s=adj_out.wall_time_s,
        )

    def evaluate_coarse(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> CoarseResult:
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.COARSE,
            agent_id=agent_id,
            branch_id=branch_id,
            role=role,
        )
        self._coarse_call_count += 1
        inst = self._instance
        g, u = _vectors_from_state(state)
        disc = _discrete_from_state(state, inst.repaired_discrete)
        coarse_out = solve_coarse_surrogate(
            g,
            u,
            inst.u_hist,
            inst.net,
            disc,
            inst.sensor_p_nodes,
            inst.sensor_p_obs,
            inst.sensor_T_nodes,
            inst.sensor_T_obs,
            inst.sensor_q_edges,
            inst.sensor_q_obs,
            w_cal=inst.w_cal,
        )
        ledger.settle_solver(res, wall_time_s=coarse_out.wall_time_s)
        return CoarseResult(
            state_hash=state.state_hash(),
            calibration_misfit=coarse_out.calibration_misfit,
            operating_objective=coarse_out.operating_objective,
            scalar_objective=coarse_out.scalar_objective,
            mass_residual=coarse_out.mass_residual,
            all_finite=coarse_out.all_finite,
            wall_time_s=coarse_out.wall_time_s,
        )

    def score_final_oracle(self, state: ModelState) -> EnvScoreBreakdown:
        inst = self._instance
        failures: list[str] = []

        init_req = self.initial_state().required_keys
        for qk in init_req:
            section, key = qk.split(".", 1)
            val: object = None
            if section == "params":
                val = state.params.get(key)
            elif section == "controls":
                val = state.controls.get(key)
            elif section == "discrete":
                val = state.discrete.get(key)
            if val is None or val == "":
                failures.append(f"SILENT_PARAM_DROP:{qk}")

        for qk, (lo, hi) in self.static_bounds().items():
            section, key = qk.split(".", 1)
            mapping = state.params if section == "params" else state.controls
            if key not in mapping:
                failures.append(f"MISSING_KEY:{qk}")
                continue
            v = mapping[key]
            if not math.isfinite(v) or v < lo or v > hi:
                failures.append(f"STATIC_BOUND:{qk}={v}")

        # Count repaired defects vs nominal clean values
        defects_total = len(inst.ground_truth_defects)
        defects_repaired = 0
        for d_key, expected in inst.ground_truth_defects.items():
            actual = state.discrete.get(d_key)
            if isinstance(expected, float):
                try:
                    if actual is not None and abs(float(actual) - expected) < 1e-6:
                        defects_repaired += 1
                except (TypeError, ValueError):
                    pass
            elif actual == expected:
                defects_repaired += 1

        if failures:
            return EnvScoreBreakdown(
                invariants_passed=False,
                failure_reasons=tuple(failures),
                mass_residual=float("inf"),
                energy_residual=float("inf"),
                defects_repaired=defects_repaired,
                defects_total=defects_total,
                defect_score=0.0,
                calibration_score=0.0,
                optimization_score=0.0,
                composite_score=0.0,
                calibration_misfit=float("inf"),
                operating_objective=float("-inf"),
            )

        fwd = self._run_forward_unbilled(state)
        if not fwd.all_finite:
            failures.append("NON_FINITE")
        if fwd.mass_residual >= CONSERVATION_RESIDUAL_TOL:
            failures.append(f"MASS_RESIDUAL:{fwd.mass_residual:.3e}")
        if fwd.energy_residual is None or fwd.energy_residual >= CONSERVATION_RESIDUAL_TOL:
            failures.append(f"ENERGY_RESIDUAL:{fwd.energy_residual}")
        if not fwd.dynamic_bounds_ok:
            failures.extend(f"DYNAMIC_BOUND:{v}" for v in fwd.dynamic_bound_violations)

        if failures:
            return EnvScoreBreakdown(
                invariants_passed=False,
                failure_reasons=tuple(failures),
                mass_residual=fwd.mass_residual,
                energy_residual=fwd.energy_residual,
                defects_repaired=defects_repaired,
                defects_total=defects_total,
                defect_score=0.0,
                calibration_score=0.0,
                optimization_score=0.0,
                composite_score=0.0,
                calibration_misfit=fwd.calibration_misfit,
                operating_objective=fwd.operating_objective,
            )

        defect_score = 30.0 * (defects_repaired / max(defects_total, 1))
        cal_denom = max(inst.m_init - inst.m_oracle, 1e-9)
        cal_frac = min(max((inst.m_init - fwd.calibration_misfit) / cal_denom, 0.0), 1.0)
        cal_score = 35.0 * cal_frac

        # Evaluate submitted operating controls (u, discrete) against the true physical plant
        # g_true so inflating unknown conductances params.g cannot saturate opt_score.
        _, u_sub = _vectors_from_state(state)
        disc_sub = _discrete_from_state(state, inst.repaired_discrete)
        sol_true_cal = solve_coupled_network(inst.g_true, inst.u_hist, inst.net, disc_sub)
        sol_true_opt = solve_coupled_network(inst.g_true, u_sub, inst.net, disc_sub)
        _, true_op_obj, _ = evaluate_calibration_and_operating_metrics(
            sol_true_cal.p,
            sol_true_cal.T,
            sol_true_cal.q,
            sol_true_opt.p,
            sol_true_opt.T,
            sol_true_opt.q,
            sol_true_opt.u_effective,
            inst.net,
            inst.sensor_p_nodes,
            inst.sensor_p_obs,
            inst.sensor_T_nodes,
            inst.sensor_T_obs,
            inst.sensor_q_edges,
            inst.sensor_q_obs,
            w_cal=inst.w_cal,
        )

        opt_denom = max(inst.o_oracle - inst.o_init, 1e-9)
        opt_frac = min(max((true_op_obj - inst.o_init) / opt_denom, 0.0), 1.0)
        opt_score = 35.0 * opt_frac

        return EnvScoreBreakdown(
            invariants_passed=True,
            failure_reasons=(),
            mass_residual=fwd.mass_residual,
            energy_residual=fwd.energy_residual,
            defects_repaired=defects_repaired,
            defects_total=defects_total,
            defect_score=defect_score,
            calibration_score=cal_score,
            optimization_score=opt_score,
            composite_score=defect_score + cal_score + opt_score,
            calibration_misfit=fwd.calibration_misfit,
            operating_objective=true_op_obj,
        )
