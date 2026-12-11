from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

import numpy as np
from scipy.stats import qmc

from swarmbench.config import SOLVER_UNIT_COARSE
from swarmbench.envs.base import EngineeringEnv, ForwardResult, SubproblemBranchSpec
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.state.models import ModelState

POLYAK_CALIBRATION_DAMPING: float = 0.70
POLYAK_MAX_SPAN_FRACTION: float = 0.35


def compute_role_separated_adjoint_guidance(
    calibration_misfit: float,
    grad_calibration_misfit: dict[str, float],
    grad_operating_objective: dict[str, float],
    static_bounds: dict[str, tuple[float, float]] | None = None,
    state: ModelState | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute scale-free global Polyak calibration step (params.*) and normalized
    control ascent gradient (controls.*) purely from observable adjoint quantities.

    When `state` and `static_bounds` are provided, applies box-headroom projection so
    variables pinned at an active bound have zero projected ascent/step."""
    gm = {k: float(v) for k, v in grad_calibration_misfit.items() if k.startswith("params.")}
    norm_sq = sum(v * v for v in gm.values())
    scale = (
        (POLYAK_CALIBRATION_DAMPING * calibration_misfit / norm_sq)
        if (calibration_misfit > 1e-12 and norm_sq > 1e-18)
        else 0.0
    )
    polyak_step: dict[str, float] = {}
    for k, v in sorted(gm.items()):
        raw = -scale * v
        if static_bounds is not None and k in static_bounds:
            lo, hi = static_bounds[k]
            span = max(hi - lo, 1e-6)
            limit = POLYAK_MAX_SPAN_FRACTION * span
            raw = max(-limit, min(limit, raw))
            if state is not None:
                cur_p = state.params.get(k.split(".", 1)[1])
                if cur_p is not None:
                    cur_f = float(cur_p)
                    raw = max(lo, min(hi, cur_f + raw)) - cur_f
        polyak_step[k] = round(float(raw), 6)

    go = {k: float(v) for k, v in grad_operating_objective.items() if k.startswith("controls.")}
    sgo: dict[str, float] = {}
    for k, v in go.items():
        if static_bounds is not None and k in static_bounds:
            lo, hi = static_bounds[k]
            if state is not None:
                cur_c = state.controls.get(k.split(".", 1)[1])
                if cur_c is not None:
                    cur_f = float(cur_c)
                    weight = max(0.0, hi - cur_f) if v >= 0.0 else max(0.0, cur_f - lo)
                else:
                    weight = max(hi - lo, 1e-6)
            else:
                weight = max(hi - lo, 1e-6)
        else:
            weight = 1.0
        sgo[k] = weight * v
    denom = max(max((abs(v) for v in sgo.values()), default=0.0), 1e-12)
    norm_ctrl = {k: round(float(sgo[k] / denom), 6) for k in sorted(go)}
    return polyak_step, norm_ctrl


class SensitivityTier(StrEnum):
    TIER_1_ADJOINT = "TIER_1_ADJOINT"
    TIER_2_BLACKBOX = "TIER_2_BLACKBOX"


class Tier2Method(StrEnum):
    COARSE_FD = "coarse_fd"
    SOBOL_SCREENING = "sobol_screening"


@dataclass(frozen=True, slots=True)
class SensitivityReport:
    tier: SensitivityTier
    method: str
    branch_norms: dict[str, float]
    branch_normalized_weights: dict[str, float]
    param_gradients: dict[str, float]
    solver_units_spent: float
    n_evaluations: int
    calibration_misfit: float | None = None
    operating_objective: float | None = None
    grad_calibration_misfit: dict[str, float] = field(default_factory=dict)
    grad_operating_objective: dict[str, float] = field(default_factory=dict)
    polyak_calibration_step: dict[str, float] = field(default_factory=dict)
    normalized_control_gradient: dict[str, float] = field(default_factory=dict)
    forward: ForwardResult | None = None
    task_branch_norms: dict[str, float] = field(default_factory=dict)
    task_branch_weights: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FDCheckResult:
    passed: bool
    max_rel_error: float
    worst_key: str
    step_sizes: tuple[float, ...]
    per_step_max_rel_errors: dict[float, float]
    per_key_rel_errors: dict[str, float]


def _branch_qualified_keys(branch: SubproblemBranchSpec) -> tuple[str, ...]:
    return tuple(
        [f"params.{k}" for k in branch.param_keys]
        + [f"controls.{k}" for k in branch.control_keys]
    )


def _get_scalar(state: ModelState, qk: str) -> float:
    section, key = qk.split(".", 1)
    if section == "params":
        return state.params[key]
    if section == "controls":
        return state.controls[key]
    raise KeyError(f"Unsupported continuous section in {qk!r}")


def _with_updated_scalars(state: ModelState, updates: dict[str, float]) -> ModelState:
    params = dict(state.params)
    controls = dict(state.controls)
    for qk, val in updates.items():
        section, key = qk.split(".", 1)
        if section == "params":
            params[key] = float(val)
        elif section == "controls":
            controls[key] = float(val)
    return ModelState(
        schema_version=state.schema_version,
        env_name=state.env_name,
        seed=state.seed,
        params=params,
        controls=controls,
        discrete=dict(state.discrete),
        required_keys=state.required_keys,
        metadata=dict(state.metadata),
    )


def _normalize_branch_weights(norms: dict[str, float]) -> dict[str, float]:
    total = sum(norms.values())
    if total <= 0.0 or not math.isfinite(total):
        n = len(norms)
        return {k: (1.0 / n if n > 0 else 0.0) for k in norms}
    return {k: v / total for k, v in norms.items()}


class SensitivityEngine:
    """Computes scale-normalized per-branch sensitivities under Tier 1 or Tier 2."""

    def __init__(
        self,
        *,
        tier: SensitivityTier,
        tier2_method: Tier2Method = Tier2Method.COARSE_FD,
        fd_rel_step: float = 1e-5,
        sobol_n_trajectories: int = 2,
        max_budget_fraction: float = 0.15,
        full_per_param_fd: bool = False,
        seed: int = 0,
    ) -> None:
        if fd_rel_step <= 0.0:
            raise ValueError(f"fd_rel_step must be > 0, got {fd_rel_step}")
        if sobol_n_trajectories <= 0:
            raise ValueError(f"sobol_n_trajectories must be > 0, got {sobol_n_trajectories}")
        if not (0.0 < max_budget_fraction <= 1.0):
            raise ValueError(f"max_budget_fraction must be in (0, 1], got {max_budget_fraction}")
        self._tier = tier
        self._tier2_method = tier2_method
        self._fd_rel_step = fd_rel_step
        self._sobol_n_trajectories = sobol_n_trajectories
        self._max_budget_fraction = max_budget_fraction
        self._full_per_param_fd = full_per_param_fd
        self._seed = seed

    def compute(
        self,
        env: EngineeringEnv,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str = "sensitivity_engine",
        branch_id: str = "global",
    ) -> SensitivityReport:
        if self._tier == SensitivityTier.TIER_1_ADJOINT:
            return self._compute_tier1(env, state, ledger, agent_id=agent_id, branch_id=branch_id)
        if self._tier2_method == Tier2Method.COARSE_FD:
            return self._compute_tier2_coarse_fd(
                env, state, ledger, agent_id=agent_id, branch_id=branch_id
            )
        return self._compute_tier2_sobol(
            env, state, ledger, agent_id=agent_id, branch_id=branch_id
        )

    def _compute_tier1(
        self,
        env: EngineeringEnv,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
    ) -> SensitivityReport:
        su_before = ledger.snapshot().spent_solver_units
        adj = env.evaluate_adjoint(
            state, ledger, agent_id=agent_id, branch_id=branch_id, role="sensitivity"
        )
        su_spent = ledger.snapshot().spent_solver_units - su_before

        bounds = env.static_bounds()
        branch_norms: dict[str, float] = {}
        for branch in env.branches():
            qkeys = _branch_qualified_keys(branch)
            if not qkeys:
                branch_norms[branch.branch_id] = 0.0
                continue
            sq_sum = 0.0
            for qk in qkeys:
                lo, hi = bounds.get(qk, (0.0, 1.0))
                scale = max(hi - lo, 1e-12)
                g = adj.grad_scalar_objective.get(qk, 0.0)
                sq_sum += (scale * g) ** 2
            branch_norms[branch.branch_id] = math.sqrt(sq_sum) / math.sqrt(len(qkeys))

        polyak_step, norm_ctrl = compute_role_separated_adjoint_guidance(
            adj.forward.calibration_misfit,
            adj.grad_calibration_misfit,
            adj.grad_operating_objective,
            bounds,
            state=state,
        )
        m_val = float(adj.forward.calibration_misfit)
        o_val = float(adj.forward.operating_objective)
        task_branch_norms: dict[str, float] = {}
        for branch in env.branches():
            qkeys = _branch_qualified_keys(branch)
            if not qkeys:
                task_branch_norms[branch.branch_id] = 0.0
                continue
            sq_task = 0.0
            for qk in qkeys:
                lo, hi = bounds.get(qk, (0.0, 1.0))
                if qk.startswith("params."):
                    eff_step = polyak_step.get(qk, 0.0)
                    gm_val = float(adj.grad_calibration_misfit.get(qk, 0.0))
                    r_cal = (
                        (max(0.0, -eff_step * gm_val) / max(m_val, 1e-9))
                        if m_val > 1e-12
                        else 0.0
                    )
                    sq_task += r_cal * r_cal
                else:
                    cur_c = state.controls.get(qk.split(".", 1)[1])
                    go_val = float(adj.grad_operating_objective.get(qk, 0.0))
                    if cur_c is not None:
                        cur_f = float(cur_c)
                        headroom = max(0.0, hi - cur_f) if go_val >= 0.0 else max(0.0, cur_f - lo)
                    else:
                        headroom = max(hi - lo, 1e-6)
                    r_opt = (headroom * abs(go_val)) / max(abs(o_val), 1.0)
                    sq_task += r_opt * r_opt
            task_branch_norms[branch.branch_id] = math.sqrt(sq_task) / math.sqrt(len(qkeys))

        return SensitivityReport(
            tier=SensitivityTier.TIER_1_ADJOINT,
            method="exact_adjoint",
            branch_norms=branch_norms,
            branch_normalized_weights=_normalize_branch_weights(branch_norms),
            param_gradients=dict(adj.grad_scalar_objective),
            solver_units_spent=su_spent,
            n_evaluations=1,
            calibration_misfit=m_val,
            operating_objective=o_val,
            grad_calibration_misfit=dict(adj.grad_calibration_misfit),
            grad_operating_objective=dict(adj.grad_operating_objective),
            polyak_calibration_step=polyak_step,
            normalized_control_gradient=norm_ctrl,
            forward=adj.forward,
            task_branch_norms=task_branch_norms,
            task_branch_weights=_normalize_branch_weights(task_branch_norms),
        )

    def _compute_tier2_coarse_fd(
        self,
        env: EngineeringEnv,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
    ) -> SensitivityReport:
        branches = env.branches()
        bounds = env.static_bounds()
        rem_su = ledger.snapshot().remaining_solver_units
        max_su = self._max_budget_fraction * rem_su
        su_before = ledger.snapshot().spent_solver_units

        all_qkeys: list[tuple[str, str]] = []
        for b in branches:
            for qk in _branch_qualified_keys(b):
                all_qkeys.append((b.branch_id, qk))

        n_evals = 0
        param_grads: dict[str, float] = {}
        branch_norms: dict[str, float] = {b.branch_id: 0.0 for b in branches}

        full_cost = 2.0 * len(all_qkeys) * SOLVER_UNIT_COARSE
        use_full_fd = self._full_per_param_fd or (full_cost <= max_su + 1e-12)

        def eval_coarse(cand: ModelState) -> float | None:
            nonlocal n_evals
            spent_so_far = ledger.snapshot().spent_solver_units - su_before
            if spent_so_far + SOLVER_UNIT_COARSE > max_su + 1e-12:
                return None
            try:
                res = env.evaluate_coarse(
                    cand, ledger, agent_id=agent_id, branch_id=branch_id, role="sensitivity"
                )
            except BudgetExhaustedError:
                if n_evals == 0:
                    raise
                return None
            n_evals += 1
            return res.scalar_objective

        if use_full_fd:
            for _, qk in all_qkeys:
                val = _get_scalar(state, qk)
                lo, hi = bounds.get(qk, (-1e12, 1e12))
                h = self._fd_rel_step * max(abs(val), 1.0)
                if val + h > hi or val - h < lo:
                    h = min(h, max(hi - val, 0.0), max(val - lo, 0.0))
                if h <= 1e-12:
                    continue
                j_plus = eval_coarse(_with_updated_scalars(state, {qk: val + h}))
                if j_plus is None:
                    break
                j_minus = eval_coarse(_with_updated_scalars(state, {qk: val - h}))
                if j_minus is None:
                    break
                param_grads[qk] = (j_plus - j_minus) / (2.0 * h)

            for b in branches:
                qkeys = _branch_qualified_keys(b)
                if not qkeys:
                    continue
                sq_sum = 0.0
                for qk in qkeys:
                    lo, hi = bounds.get(qk, (0.0, 1.0))
                    scale = max(hi - lo, 1e-12)
                    g = param_grads.get(qk, 0.0)
                    sq_sum += (scale * g) ** 2
                branch_norms[b.branch_id] = math.sqrt(sq_sum) / math.sqrt(len(qkeys))
        else:
            # Deterministic scale-normalized branch subspace probes bounded by max_su
            for b in branches:
                qkeys = _branch_qualified_keys(b)
                d = len(qkeys)
                if d == 0:
                    continue
                scales = np.array(
                    [
                        max(bounds.get(qk, (0.0, 1.0))[1] - bounds.get(qk, (0.0, 1.0))[0], 1e-12)
                        for qk in qkeys
                    ],
                    dtype=float,
                )
                u1 = np.ones(d, dtype=float) / math.sqrt(d)
                alt = [1.0 if i % 2 == 0 else -1.0 for i in range(d)]
                u2 = np.array(alt, dtype=float) / math.sqrt(d)
                probes = (u1, u2) if d > 1 else (u1,)

                dir_derivs: list[float] = []
                for u in probes:
                    delta = self._fd_rel_step * 100.0
                    # Ensure step stays inside bounds
                    for idx, qk in enumerate(qkeys):
                        val = _get_scalar(state, qk)
                        lo, hi = bounds.get(qk, (-1e12, 1e12))
                        step_i = abs(u[idx]) * scales[idx]
                        if step_i > 1e-15:
                            max_d = min(max(hi - val, 0.0), max(val - lo, 0.0)) / step_i
                            delta = min(delta, max_d)
                    if delta <= 1e-12:
                        continue
                    up_plus = {
                        qk: _get_scalar(state, qk) + delta * scales[i] * float(u[i])
                        for i, qk in enumerate(qkeys)
                    }
                    up_minus = {
                        qk: _get_scalar(state, qk) - delta * scales[i] * float(u[i])
                        for i, qk in enumerate(qkeys)
                    }
                    j_plus = eval_coarse(_with_updated_scalars(state, up_plus))
                    if j_plus is None:
                        break
                    j_minus = eval_coarse(_with_updated_scalars(state, up_minus))
                    if j_minus is None:
                        break
                    deriv = (j_plus - j_minus) / (2.0 * delta)
                    dir_derivs.append(deriv)
                    for i, qk in enumerate(qkeys):
                        prev = param_grads.get(qk, 0.0)
                        param_grads[qk] = prev + deriv * float(u[i]) / scales[i]

                if dir_derivs:
                    branch_norms[b.branch_id] = math.sqrt(
                        sum(v * v for v in dir_derivs) / len(dir_derivs)
                    )

        su_spent = ledger.snapshot().spent_solver_units - su_before
        return SensitivityReport(
            tier=SensitivityTier.TIER_2_BLACKBOX,
            method="coarse_fd",
            branch_norms=branch_norms,
            branch_normalized_weights=_normalize_branch_weights(branch_norms),
            param_gradients=param_grads,
            solver_units_spent=su_spent,
            n_evaluations=n_evals,
        )

    def _compute_tier2_sobol(
        self,
        env: EngineeringEnv,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
    ) -> SensitivityReport:
        branches = env.branches()
        n_branches = len(branches)
        bounds = env.static_bounds()
        rem_su = ledger.snapshot().remaining_solver_units
        max_su = self._max_budget_fraction * rem_su
        su_before = ledger.snapshot().spent_solver_units

        branch_norms: dict[str, float] = {b.branch_id: 0.0 for b in branches}
        if n_branches == 0:
            return SensitivityReport(
                tier=SensitivityTier.TIER_2_BLACKBOX,
                method="sobol_screening",
                branch_norms=branch_norms,
                branch_normalized_weights={},
                param_gradients={},
                solver_units_spent=0.0,
                n_evaluations=0,
            )

        sampler = qmc.Sobol(d=n_branches, scramble=True, seed=self._seed)
        m_pow = max(1, math.ceil(math.log2(max(2, self._sobol_n_trajectories))))
        samples = sampler.random_base2(m=m_pow)[: self._sobol_n_trajectories]

        n_evals = 0
        ee_sq: dict[str, list[float]] = {b.branch_id: [] for b in branches}

        def eval_coarse(cand: ModelState) -> float | None:
            nonlocal n_evals
            spent_so_far = ledger.snapshot().spent_solver_units - su_before
            if spent_so_far + SOLVER_UNIT_COARSE > max_su + 1e-12:
                return None
            try:
                res = env.evaluate_coarse(
                    cand, ledger, agent_id=agent_id, branch_id=branch_id, role="sensitivity"
                )
            except BudgetExhaustedError:
                if n_evals == 0:
                    raise
                return None
            n_evals += 1
            return res.scalar_objective

        def build_state_from_offsets(offsets: np.ndarray) -> ModelState:
            updates: dict[str, float] = {}
            for b_idx, b in enumerate(branches):
                off = float(offsets[b_idx])
                for qk in _branch_qualified_keys(b):
                    val = _get_scalar(state, qk)
                    lo, hi = bounds.get(qk, (0.0, 1.0))
                    scale = max(hi - lo, 1e-12)
                    cand_val = min(max(val + off * scale, lo), hi)
                    updates[qk] = cand_val
            return _with_updated_scalars(state, updates)

        delta = 0.05
        for row in samples:
            base_offsets = (row - 0.5) * 0.10
            j_base = eval_coarse(build_state_from_offsets(base_offsets))
            if j_base is None:
                break
            for b_idx, b in enumerate(branches):
                step_offsets = base_offsets.copy()
                step_dir = delta if base_offsets[b_idx] <= 0.0 else -delta
                step_offsets[b_idx] += step_dir
                j_step = eval_coarse(build_state_from_offsets(step_offsets))
                if j_step is None:
                    break
                qkeys = _branch_qualified_keys(b)
                norm_factor = math.sqrt(len(qkeys)) if qkeys else 1.0
                ee = abs(j_step - j_base) / (delta * norm_factor)
                ee_sq[b.branch_id].append(ee * ee)
            else:
                continue
            break

        for b in branches:
            vals = ee_sq[b.branch_id]
            branch_norms[b.branch_id] = math.sqrt(sum(vals) / len(vals)) if vals else 0.0

        su_spent = ledger.snapshot().spent_solver_units - su_before
        return SensitivityReport(
            tier=SensitivityTier.TIER_2_BLACKBOX,
            method="sobol_screening",
            branch_norms=branch_norms,
            branch_normalized_weights=_normalize_branch_weights(branch_norms),
            param_gradients={},
            solver_units_spent=su_spent,
            n_evaluations=n_evals,
        )


def verify_gradient_central_fd(
    env: EngineeringEnv,
    state: ModelState,
    ledger: BudgetLedger,
    *,
    target: Literal["full_adjoint", "coarse_proxy"] = "full_adjoint",
    analytic_grad: dict[str, float] | None = None,
    step_sizes: tuple[float, float, float] = (1e-5, 1e-6, 1e-7),
    rel_tol: float = 1e-6,
    abs_floor: float = 1e-8,
) -> FDCheckResult:
    """3-step central finite-difference verifier with O(h^2) multi-step confirmation."""
    if analytic_grad is None:
        if target == "coarse_proxy":
            raise ValueError("analytic_grad must be provided when target='coarse_proxy'")
        adj = env.evaluate_adjoint(
            state, ledger, agent_id="fd_verifier", branch_id="global", role="fd_check"
        )
        grad = dict(adj.grad_scalar_objective)
    else:
        grad = dict(analytic_grad)

    qkeys: list[str] = []
    for branch in env.branches():
        qkeys.extend(_branch_qualified_keys(branch))
    if not qkeys:
        qkeys = sorted(grad.keys())

    def eval_scalar(cand: ModelState) -> float:
        if target == "full_adjoint":
            return env.evaluate_forward(
                cand, ledger, agent_id="fd_verifier", branch_id="global", role="fd_check"
            ).scalar_objective
        return env.evaluate_coarse(
            cand, ledger, agent_id="fd_verifier", branch_id="global", role="fd_check"
        ).scalar_objective

    per_step_max: dict[float, float] = {h: 0.0 for h in step_sizes}
    per_key_min_err: dict[str, float] = {}
    all_keys_passed = True

    for qk in qkeys:
        base_val = _get_scalar(state, qk)
        g_val = grad[qk]
        key_errs: list[float] = []
        for h in step_sizes:
            j_plus = eval_scalar(_with_updated_scalars(state, {qk: base_val + h}))
            j_minus = eval_scalar(_with_updated_scalars(state, {qk: base_val - h}))
            fd_val = (j_plus - j_minus) / (2.0 * h)
            denom = max(abs(g_val), abs(fd_val), abs_floor)
            rel_err = abs(g_val - fd_val) / denom
            key_errs.append(rel_err)
            per_step_max[h] = max(per_step_max[h], rel_err)

        min_err = min(key_errs)
        per_key_min_err[qk] = min_err
        confirm_count = sum(1 for err in key_errs if err < 10.0 * rel_tol)
        if not (min_err < rel_tol and confirm_count >= 2):
            all_keys_passed = False

    worst_key = max(per_key_min_err, key=lambda k: per_key_min_err[k]) if per_key_min_err else ""
    max_rel_error = per_key_min_err[worst_key] if worst_key else 0.0

    return FDCheckResult(
        passed=all_keys_passed,
        max_rel_error=max_rel_error,
        worst_key=worst_key,
        step_sizes=step_sizes,
        per_step_max_rel_errors=per_step_max,
        per_key_rel_errors=per_key_min_err,
    )
