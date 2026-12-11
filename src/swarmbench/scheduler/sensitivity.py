from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Literal

import numpy as np
from scipy.stats import qmc

from swarmbench.config import SOLVER_UNIT_COARSE
from swarmbench.envs.base import CoarseResult, EngineeringEnv, ForwardResult, SubproblemBranchSpec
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


def compute_task_branch_norms(
    branches: Sequence[SubproblemBranchSpec],
    state: ModelState,
    bounds: dict[str, tuple[float, float]],
    polyak_step: dict[str, float],
    grad_calibration_misfit: dict[str, float],
    grad_operating_objective: dict[str, float],
    calibration_misfit: float,
    operating_objective: float,
    *,
    ref_misfit: float | None = None,
) -> dict[str, float]:
    """Compute scale-stable dimensionless task sensitivity norms per branch.

    Uses a reference misfit denominator so calibration norms shrink smoothly toward
    0 as calibration_misfit vanishes instead of self-canceling, and combines branch
    calibration progress with box-headroom-projected control RMS sensitivity.
    """
    m_denom = max(float(ref_misfit) if ref_misfit is not None else 0.0, calibration_misfit, 0.020)
    o_denom = max(abs(operating_objective), 1.0)
    out: dict[str, float] = {}
    for branch in branches:
        pkeys = [f"params.{pk}" for pk in branch.param_keys]
        ckeys = [f"controls.{ck}" for ck in branch.control_keys]
        if not pkeys and not ckeys:
            out[branch.branch_id] = 0.0
            continue
        cal_gain = sum(
            (
                max(
                    0.0,
                    -polyak_step.get(qk, 0.0) * float(grad_calibration_misfit.get(qk, 0.0)),
                )
                / m_denom
            )
            if calibration_misfit > 1e-12
            else 0.0
            for qk in pkeys
        )
        sq_opt = 0.0
        for qk in ckeys:
            lo, hi = bounds.get(qk, (0.0, 1.0))
            cur_c = state.controls.get(qk.split(".", 1)[1])
            go_val = float(grad_operating_objective.get(qk, 0.0))
            if cur_c is not None:
                cur_f = float(cur_c)
                headroom = max(0.0, hi - cur_f) if go_val >= 0.0 else max(0.0, cur_f - lo)
            else:
                headroom = max(hi - lo, 1e-6)
            ro = (headroom * abs(go_val)) / o_denom
            sq_opt += ro * ro
        rms_opt = (math.sqrt(sq_opt) / math.sqrt(len(ckeys))) if ckeys else 0.0
        out[branch.branch_id] = math.hypot(0.24 * cal_gain, rms_opt)
    return out


def reproject_sensitivity_report(
    report: SensitivityReport,
    branches: Sequence[SubproblemBranchSpec],
    base_state: ModelState,
    current_state: ModelState,
    bounds: dict[str, tuple[float, float]],
    *,
    current_misfit: float | None = None,
    current_operating: float | None = None,
    ref_misfit: float | None = None,
) -> SensitivityReport:
    """Zero-SU algebraic reprojection of a sensitivity report onto current_state."""
    if not report.polyak_calibration_step and not report.normalized_control_gradient:
        return report
    rem_polyak: dict[str, float] = {}
    for qk, orig_dp in report.polyak_calibration_step.items():
        pkey = qk.split(".", 1)[1]
        if pkey in base_state.params and pkey in current_state.params:
            lo, hi = bounds.get(qk, (-1e12, 1e12))
            target = min(hi, max(lo, float(base_state.params[pkey]) + float(orig_dp)))
            rem_polyak[qk] = round(float(target - float(current_state.params[pkey])), 6)
        else:
            rem_polyak[qk] = orig_dp
    _, norm_ctrl = compute_role_separated_adjoint_guidance(
        0.0,
        {},
        report.grad_operating_objective,
        bounds,
        state=current_state,
    )
    m_val = float(
        current_misfit if current_misfit is not None else (report.calibration_misfit or 0.0)
    )
    o_val = float(
        current_operating if current_operating is not None else (report.operating_objective or 0.0)
    )
    task_norms = compute_task_branch_norms(
        branches,
        current_state,
        bounds,
        rem_polyak,
        report.grad_calibration_misfit,
        report.grad_operating_objective,
        m_val,
        o_val,
        ref_misfit=ref_misfit,
    )
    return replace(
        report,
        calibration_misfit=m_val,
        operating_objective=o_val,
        polyak_calibration_step=rem_polyak,
        normalized_control_gradient=norm_ctrl,
        task_branch_norms=task_norms,
        task_branch_weights=_normalize_branch_weights(task_norms),
    )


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
        known_fine_misfit: float | None = None,
        ref_misfit: float | None = None,
    ) -> SensitivityReport:
        if self._tier == SensitivityTier.TIER_1_ADJOINT:
            return self._compute_tier1(
                env,
                state,
                ledger,
                agent_id=agent_id,
                branch_id=branch_id,
                ref_misfit=ref_misfit,
            )
        if self._tier2_method == Tier2Method.COARSE_FD:
            return self._compute_tier2_coarse_fd(
                env,
                state,
                ledger,
                agent_id=agent_id,
                branch_id=branch_id,
                known_fine_misfit=known_fine_misfit,
                ref_misfit=ref_misfit,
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
        ref_misfit: float | None = None,
    ) -> SensitivityReport:
        su_before = ledger.snapshot().spent_solver_units
        adj = env.evaluate_adjoint(
            state, ledger, agent_id=agent_id, branch_id=branch_id, role="sensitivity"
        )
        su_spent = ledger.snapshot().spent_solver_units - su_before

        bounds = env.static_bounds()
        branches = env.branches()
        branch_norms: dict[str, float] = {}
        for branch in branches:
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
        task_branch_norms = compute_task_branch_norms(
            branches,
            state,
            bounds,
            polyak_step,
            adj.grad_calibration_misfit,
            adj.grad_operating_objective,
            m_val,
            o_val,
            ref_misfit=ref_misfit,
        )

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
        known_fine_misfit: float | None = None,
        ref_misfit: float | None = None,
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
        grad_m: dict[str, float] = {}
        grad_o: dict[str, float] = {}
        branch_norms: dict[str, float] = {b.branch_id: 0.0 for b in branches}

        full_cost = 2.0 * len(all_qkeys) * SOLVER_UNIT_COARSE
        use_full_fd = self._full_per_param_fd or (full_cost <= max_su + 1e-12)

        def eval_coarse(cand: ModelState) -> CoarseResult | None:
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
            return res

        base_m: float | None = None
        base_o: float | None = None

        if use_full_fd:
            for _, qk in all_qkeys:
                val = _get_scalar(state, qk)
                lo, hi = bounds.get(qk, (-1e12, 1e12))
                h = self._fd_rel_step * max(abs(val), 1.0)
                if val + h > hi or val - h < lo:
                    h = min(h, max(hi - val, 0.0), max(val - lo, 0.0))
                if h <= 1e-12:
                    continue
                r_plus = eval_coarse(_with_updated_scalars(state, {qk: val + h}))
                if r_plus is None:
                    break
                r_minus = eval_coarse(_with_updated_scalars(state, {qk: val - h}))
                if r_minus is None:
                    break
                if base_m is None:
                    base_m = 0.5 * (r_plus.calibration_misfit + r_minus.calibration_misfit)
                    base_o = 0.5 * (r_plus.operating_objective + r_minus.operating_objective)
                param_grads[qk] = (r_plus.scalar_objective - r_minus.scalar_objective) / (2.0 * h)
                grad_m[qk] = (r_plus.calibration_misfit - r_minus.calibration_misfit) / (2.0 * h)
                grad_o[qk] = (r_plus.operating_objective - r_minus.operating_objective) / (2.0 * h)
        else:
            # Role-separated coarse FD: 1 shared baseline + exact unaliased per-control probes
            # + 2 orthogonal Walsh probes per branch over params.* only.
            c_base = eval_coarse(state)
            if c_base is not None:
                base_m = c_base.calibration_misfit
                base_o = c_base.operating_objective
                for b in branches:
                    for ck in b.control_keys:
                        qk = f"controls.{ck}"
                        val = _get_scalar(state, qk)
                        lo, hi = bounds.get(qk, (-1e12, 1e12))
                        span = max(hi - lo, 1e-6)
                        h = max(self._fd_rel_step * 10.0 * span, 1e-5)
                        step = h if val + h <= hi else (-h if val - h >= lo else 0.0)
                        if abs(step) <= 1e-12:
                            continue
                        c_pert = eval_coarse(_with_updated_scalars(state, {qk: val + step}))
                        if c_pert is None:
                            break
                        param_grads[qk] = (c_pert.scalar_objective - c_base.scalar_objective) / step
                        grad_m[qk] = (
                            c_pert.calibration_misfit - c_base.calibration_misfit
                        ) / step
                        grad_o[qk] = (
                            c_pert.operating_objective - c_base.operating_objective
                        ) / step

                walsh2: tuple[tuple[float, ...], ...] = (
                    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                    (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0),
                )
                for b in branches:
                    pkeys = [f"params.{pk}" for pk in b.param_keys]
                    d = len(pkeys)
                    if d == 0:
                        continue
                    scales = np.array(
                        [
                            max(
                                bounds.get(qk, (0.0, 1.0))[1] - bounds.get(qk, (0.0, 1.0))[0],
                                1e-12,
                            )
                            for qk in pkeys
                        ],
                        dtype=float,
                    )
                    probes = walsh2 if d > 1 else (walsh2[0],)
                    for w in probes:
                        u = np.array([w[i % len(w)] for i in range(d)], dtype=float) / math.sqrt(d)
                        delta = self._fd_rel_step * 100.0
                        up: dict[str, float] = {}
                        adu = np.zeros(d, dtype=float)
                        for i, qk in enumerate(pkeys):
                            val = _get_scalar(state, qk)
                            lo, hi = bounds.get(qk, (-1e12, 1e12))
                            cv = min(hi, max(lo, val + delta * scales[i] * float(u[i])))
                            if abs(cv - val) < 1e-12:
                                cv = min(hi, max(lo, val - delta * scales[i] * float(u[i])))
                            up[qk] = cv
                            adu[i] = (cv - val) / scales[i]
                        unorm = float(np.dot(adu, adu))
                        if unorm <= 1e-24:
                            continue
                        c_pert = eval_coarse(_with_updated_scalars(state, up))
                        if c_pert is None:
                            break
                        dj = c_pert.scalar_objective - c_base.scalar_objective
                        dm = c_pert.calibration_misfit - c_base.calibration_misfit
                        do = c_pert.operating_objective - c_base.operating_objective
                        for i, qk in enumerate(pkeys):
                            coef = float(adu[i]) / (unorm * float(scales[i]))
                            param_grads[qk] = param_grads.get(qk, 0.0) + dj * coef
                            grad_m[qk] = grad_m.get(qk, 0.0) + dm * coef
                            grad_o[qk] = grad_o.get(qk, 0.0) + do * coef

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

        m_eff = float(base_m or 0.0)
        if known_fine_misfit is not None:
            m_eff = min(m_eff, float(known_fine_misfit))
        o_eff = float(base_o or 0.0)
        polyak_step, norm_ctrl = compute_role_separated_adjoint_guidance(
            m_eff,
            grad_m,
            grad_o,
            bounds,
            state=state,
        )
        task_branch_norms = compute_task_branch_norms(
            branches,
            state,
            bounds,
            polyak_step,
            grad_m,
            grad_o,
            m_eff,
            o_eff,
            ref_misfit=ref_misfit,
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
            calibration_misfit=m_eff,
            operating_objective=o_eff,
            grad_calibration_misfit=grad_m,
            grad_operating_objective=grad_o,
            polyak_calibration_step=polyak_step,
            normalized_control_gradient=norm_ctrl,
            task_branch_norms=task_branch_norms,
            task_branch_weights=_normalize_branch_weights(task_branch_norms),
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
