from __future__ import annotations

import json
from typing import Any

from swarmbench.envs.base import (
    AdjointResult,
    CoarseResult,
    EngineeringEnv,
    ForwardResult,
    SubproblemBranchSpec,
)
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.models import ToolSchema
from swarmbench.scheduler.sensitivity import (
    POLYAK_CALIBRATION_DAMPING,
    POLYAK_MAX_SPAN_FRACTION,
    compute_role_separated_adjoint_guidance,
)
from swarmbench.state.diff import apply_patch_pure
from swarmbench.state.models import ModelState, PatchOp, PatchOpKind, StatePatch

_TOOL_READ_STATE = ToolSchema(
    name="read_state",
    description=(
        "Read compact JSON view of active parameters, controls, discrete flags, and static bounds."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {"branch_id": {"type": "string"}},
    },
)

_TOOL_RUN_FORWARD = ToolSchema(
    name="run_forward",
    description="Execute coupled forward physical simulation (costs 1.0 solver unit).",
    parameters_json_schema={"type": "object", "properties": {}},
)

_TOOL_RUN_ADJOINT = ToolSchema(
    name="run_adjoint",
    description="Evaluate exact discrete adjoint gradients for objective J (1.5 solver units).",
    parameters_json_schema={"type": "object", "properties": {}},
)

_TOOL_RUN_COARSE = ToolSchema(
    name="run_coarse",
    description=(
        "Evaluate coarse surrogate and optional directional finite-difference probes (0.25 SU)."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {
            "probe_keys": {"type": "array", "items": {"type": "string"}},
        },
    },
)

_TOOL_APPLY_EDIT = ToolSchema(
    name="apply_edit",
    description="Apply updates using flat qualified keys (e.g. 'params.g_00', 'controls.pump_0').",
    parameters_json_schema={
        "type": "object",
        "required": ["updates"],
        "properties": {
            "updates": {"type": "object"},
            "rationale": {"type": "string"},
        },
    },
)

_TOOL_PROPOSE_PATCH = ToolSchema(
    name="propose_patch",
    description="Propose MVCC StatePatch with flat qualified keys and optional claim_metrics.",
    parameters_json_schema={
        "type": "object",
        "required": ["updates"],
        "properties": {
            "updates": {"type": "object"},
            "description": {"type": "string"},
            "rationale": {"type": "string"},
            "claim_metrics": {"type": "object"},
        },
    },
)

_TOOL_REVERT_LOCAL = ToolSchema(
    name="revert_local",
    description="Revert candidate state back to the best verified local state.",
    parameters_json_schema={"type": "object", "properties": {}},
)

_TOOL_FINISH = ToolSchema(
    name="finish",
    description="Complete optimization and submit verified state.",
    parameters_json_schema={
        "type": "object",
        "properties": {"summary": {"type": "string"}},
    },
)

TOOL_SCHEMAS_ALL: tuple[ToolSchema, ...] = (
    _TOOL_READ_STATE,
    _TOOL_RUN_FORWARD,
    _TOOL_RUN_ADJOINT,
    _TOOL_RUN_COARSE,
    _TOOL_APPLY_EDIT,
    _TOOL_REVERT_LOCAL,
    _TOOL_FINISH,
)

TOOL_SCHEMAS_NO_ADJOINT: tuple[ToolSchema, ...] = (
    _TOOL_READ_STATE,
    _TOOL_RUN_FORWARD,
    _TOOL_RUN_COARSE,
    _TOOL_APPLY_EDIT,
    _TOOL_REVERT_LOCAL,
    _TOOL_FINISH,
)

TOOL_SCHEMAS_TYPED_ALL: tuple[ToolSchema, ...] = (
    _TOOL_READ_STATE,
    _TOOL_RUN_FORWARD,
    _TOOL_RUN_ADJOINT,
    _TOOL_RUN_COARSE,
    _TOOL_PROPOSE_PATCH,
    _TOOL_FINISH,
)

TOOL_SCHEMAS_TYPED_NO_ADJOINT: tuple[ToolSchema, ...] = (
    _TOOL_READ_STATE,
    _TOOL_RUN_FORWARD,
    _TOOL_RUN_COARSE,
    _TOOL_PROPOSE_PATCH,
    _TOOL_FINISH,
)


def branch_qualified_keys(branch: SubproblemBranchSpec) -> set[str]:
    """Return canonical '<section>.<key>' identifiers for a SubproblemBranchSpec."""
    out: set[str] = set()
    for k in branch.param_keys:
        out.add(k if k.startswith("params.") else f"params.{k}")
    for k in branch.control_keys:
        out.add(k if k.startswith("controls.") else f"controls.{k}")
    for k in branch.discrete_keys:
        out.add(k if k.startswith("discrete.") else f"discrete.{k}")
    return out


def tool_schemas_for_env(
    env: EngineeringEnv, *, typed_patch: bool = False
) -> tuple[ToolSchema, ...]:
    """Return parity-matched tool schemas respecting env.exact_adjoint_enabled."""
    if typed_patch:
        return (
            TOOL_SCHEMAS_TYPED_ALL
            if env.exact_adjoint_enabled
            else TOOL_SCHEMAS_TYPED_NO_ADJOINT
        )
    return TOOL_SCHEMAS_ALL if env.exact_adjoint_enabled else TOOL_SCHEMAS_NO_ADJOINT


def _coerce_discrete_value(existing: Any, val: Any) -> int | str | bool | None:
    if isinstance(existing, bool):
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in {"true", "1", "yes"}:
                return True
            if low in {"false", "0", "no"}:
                return False
        if isinstance(val, (int, float)):
            return bool(val)
        return None
    if isinstance(existing, str):
        if isinstance(val, str):
            return val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return "1.0" if abs(float(val) - 1.0) < 1e-12 else str(float(val))
        return None
    if isinstance(existing, int):
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, str):
            try:
                f = float(val.strip())
                return int(f) if f.is_integer() else None
            except ValueError:
                return None
        return None
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, (int, str, bool)):
        return val
    return None


def _flatten_updates_mapping(updates: dict[str, Any] | str) -> dict[str, Any]:
    raw_map: dict[str, Any]
    if isinstance(updates, str):
        try:
            loaded = json.loads(updates)
        except ValueError:
            return {}
        if not isinstance(loaded, dict):
            return {}
        raw_map = loaded
    elif isinstance(updates, dict):
        raw_map = updates
    else:
        return {}

    flat: dict[str, Any] = {}
    for raw_k, val in sorted(raw_map.items()):
        clean_k = str(raw_k).strip().strip("\"'")
        if clean_k in {"params", "controls", "discrete"} and isinstance(val, dict):
            for sub_k, sub_v in sorted(val.items()):
                sub_clean = str(sub_k).strip().strip("\"'")
                flat[f"{clean_k}.{sub_clean}"] = sub_v
        else:
            flat[clean_k] = val
    return flat


def updates_dict_to_patch_ops(
    state: ModelState,
    updates: dict[str, Any] | str,
    *,
    allowed_keys: set[str] | None = None,
) -> tuple[PatchOp, ...]:
    """Convert qualified, bare, nested, or JSON-string key updates into canonical PatchOps."""
    flat = _flatten_updates_mapping(updates)
    ops_by_qk: dict[str, PatchOp] = {}
    for clean_k, val in sorted(flat.items()):
        if clean_k.startswith("__"):
            continue
        if "." in clean_k:
            section, key = clean_k.split(".", 1)
            key = key.strip().strip("\"'")
        elif clean_k in state.params:
            section, key = "params", clean_k
        elif clean_k in state.controls:
            section, key = "controls", clean_k
        elif clean_k in state.discrete:
            section, key = "discrete", clean_k
        elif clean_k.startswith("params_") and clean_k[len("params_") :] in state.params:
            section, key = "params", clean_k[len("params_") :]
        elif clean_k.startswith("controls_") and clean_k[len("controls_") :] in state.controls:
            section, key = "controls", clean_k[len("controls_") :]
        elif clean_k.startswith("discrete_") and clean_k[len("discrete_") :] in state.discrete:
            section, key = "discrete", clean_k[len("discrete_") :]
        else:
            continue

        qkey = f"{section}.{key}"
        if allowed_keys is not None and qkey not in allowed_keys:
            continue

        if section == "params":
            if key not in state.params or isinstance(val, bool) or not isinstance(val, int | float):
                continue
            ops_by_qk[qkey] = PatchOp(op=PatchOpKind.SET_PARAM, key=key, value=float(val))
        elif section == "controls":
            if key not in state.controls or isinstance(val, bool) or not isinstance(
                val, int | float
            ):
                continue
            ops_by_qk[qkey] = PatchOp(op=PatchOpKind.SET_CONTROL, key=key, value=float(val))
        elif section == "discrete":
            if key not in state.discrete:
                continue
            val_clean = _coerce_discrete_value(state.discrete.get(key), val)
            if val_clean is None:
                continue
            ops_by_qk[qkey] = PatchOp(op=PatchOpKind.SET_DISCRETE, key=key, value=val_clean)
    return tuple(ops_by_qk.values())


def forward_to_compact_dict(fwd: ForwardResult) -> dict[str, Any]:
    return {
        "state_hash": fwd.state_hash,
        "calibration_misfit": round(fwd.calibration_misfit, 6),
        "operating_objective": round(fwd.operating_objective, 6),
        "scalar_objective": round(fwd.scalar_objective, 6),
        "mass_residual": fwd.mass_residual,
        "energy_residual": fwd.energy_residual,
        "all_finite": fwd.all_finite,
        "dynamic_bounds_ok": fwd.dynamic_bounds_ok,
        "dynamic_bound_violations": list(fwd.dynamic_bound_violations),
    }


def adjoint_to_compact_dict(
    adj: AdjointResult,
    *,
    static_bounds: dict[str, tuple[float, float]] | None = None,
    state: ModelState | None = None,
) -> dict[str, Any]:
    polyak_step, norm_ctrl = compute_role_separated_adjoint_guidance(
        adj.forward.calibration_misfit,
        adj.grad_calibration_misfit,
        adj.grad_operating_objective,
        static_bounds,
        state=state,
    )
    return {
        "state_hash": adj.forward.state_hash,
        "forward": forward_to_compact_dict(adj.forward),
        "grad_scalar_objective": {
            k: round(float(v), 6) for k, v in sorted(adj.grad_scalar_objective.items())
        },
        "grad_calibration_misfit": {
            k: round(float(v), 6) for k, v in sorted(adj.grad_calibration_misfit.items())
        },
        "grad_operating_objective": {
            k: round(float(v), 6) for k, v in sorted(adj.grad_operating_objective.items())
        },
        "polyak_calibration_step": polyak_step,
        "normalized_control_gradient": norm_ctrl,
    }


__all_reexports__ = (
    POLYAK_CALIBRATION_DAMPING,
    POLYAK_MAX_SPAN_FRACTION,
    compute_role_separated_adjoint_guidance,
)


class EnvToolBox:
    """Deterministic tool executor binding an EngineeringEnv and scoped/root BudgetLedger."""

    def __init__(
        self,
        env: EngineeringEnv,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> None:
        self._env = env
        self._ledger = ledger
        self._agent_id = agent_id
        self._branch_id = branch_id
        self._role = role
        self._last_coarse_guidance: dict[str, Any] = {}

    @property
    def last_coarse_guidance(self) -> dict[str, Any]:
        """Role-separated coarse guidance computed during the latest `run_coarse` call."""
        return dict(self._last_coarse_guidance)

    def read_state_payload(
        self,
        state: ModelState,
        *,
        allowed_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        bounds = self._env.static_bounds()
        disc_dom = self._env.discrete_domain()
        if allowed_keys is None:
            params = {k: round(float(v), 6) for k, v in state.params.items()}
            controls = {k: round(float(v), 6) for k, v in state.controls.items()}
            discrete = dict(state.discrete)
            b_slice = {k: [lo, hi] for k, (lo, hi) in bounds.items()}
            d_slice = {k: list(vals) for k, vals in disc_dom.items()}
        else:
            params = {
                k: round(float(v), 6)
                for k, v in state.params.items()
                if f"params.{k}" in allowed_keys
            }
            controls = {
                k: round(float(v), 6)
                for k, v in state.controls.items()
                if f"controls.{k}" in allowed_keys
            }
            discrete = {k: v for k, v in state.discrete.items() if f"discrete.{k}" in allowed_keys}
            b_slice = {
                k: [lo, hi] for k, (lo, hi) in bounds.items() if k in allowed_keys
            }
            d_slice = {
                k: list(vals) for k, vals in disc_dom.items() if k in allowed_keys
            }
        payload: dict[str, Any] = {
            "state": {"params": params, "controls": controls, "discrete": discrete},
            "state_hash": state.state_hash(),
            "static_bounds": b_slice,
            "allowed_keys": sorted(allowed_keys) if allowed_keys is not None else None,
        }
        if d_slice:
            payload["discrete_domain"] = d_slice
        return payload

    def run_forward(self, state: ModelState) -> ForwardResult:
        return self._env.evaluate_forward(
            state,
            self._ledger,
            agent_id=self._agent_id,
            branch_id=self._branch_id,
            role=self._role,
        )

    def run_adjoint(self, state: ModelState) -> AdjointResult:
        return self._env.evaluate_adjoint(
            state,
            self._ledger,
            agent_id=self._agent_id,
            branch_id=self._branch_id,
            role=self._role,
        )

    def run_coarse(
        self,
        state: ModelState,
        *,
        probe_keys: list[str] | None = None,
        max_probes: int | None = None,
    ) -> tuple[CoarseResult, dict[str, float]]:
        base = self._env.evaluate_coarse(
            state,
            self._ledger,
            agent_id=self._agent_id,
            branch_id=self._branch_id,
            role=self._role,
        )
        dir_grads: dict[str, float] = {}
        grad_cal: dict[str, float] = {}
        grad_opt: dict[str, float] = {}
        bounds = self._env.static_bounds()
        raw_keys = list(probe_keys or [])
        keys = raw_keys[:max_probes] if max_probes is not None else raw_keys
        for qk in keys:
            if self._ledger.snapshot().remaining_solver_units < 0.25:
                break
            if "." not in qk:
                continue
            section, key = qk.split(".", 1)
            if section not in {"params", "controls"}:
                continue
            lo, hi = bounds.get(qk, (0.0, 1.0))
            span = max(hi - lo, 1e-6)
            delta = max(1e-4, 0.02 * span)
            cur_val = (
                state.params.get(key)
                if section == "params"
                else state.controls.get(key)
            )
            if cur_val is None:
                continue
            step = delta if cur_val + delta <= hi else -delta
            target_val = float(min(hi, max(lo, cur_val + step)))
            actual_step = target_val - float(cur_val)
            if abs(actual_step) < 1e-9:
                continue
            op_kind = PatchOpKind.SET_PARAM if section == "params" else PatchOpKind.SET_CONTROL
            probe_patch = StatePatch(
                patch_id=f"probe-{key}",
                base_commit=state.state_hash(),
                branch_id=self._branch_id,
                agent_id=self._agent_id,
                ops=(PatchOp(op=op_kind, key=key, value=target_val),),
            )
            probe_state = apply_patch_pure(state, probe_patch)
            try:
                probe_res = self._env.evaluate_coarse(
                    probe_state,
                    self._ledger,
                    agent_id=self._agent_id,
                    branch_id=self._branch_id,
                    role=self._role,
                )
            except BudgetExhaustedError:
                break
            dir_grads[qk] = (probe_res.scalar_objective - base.scalar_objective) / actual_step
            grad_cal[qk] = (probe_res.calibration_misfit - base.calibration_misfit) / actual_step
            grad_opt[qk] = (
                probe_res.operating_objective - base.operating_objective
            ) / actual_step

        polyak_step, norm_ctrl = compute_role_separated_adjoint_guidance(
            base.calibration_misfit,
            grad_cal,
            grad_opt,
            bounds,
            state=state,
        )
        self._last_coarse_guidance = {
            "grad_calibration_misfit": {
                k: round(float(v), 6) for k, v in sorted(grad_cal.items())
            },
            "grad_operating_objective": {
                k: round(float(v), 6) for k, v in sorted(grad_opt.items())
            },
            "polyak_calibration_step": polyak_step,
            "normalized_control_gradient": norm_ctrl,
        }
        return base, dir_grads

    def apply_edit(
        self,
        state: ModelState,
        updates: dict[str, Any] | str,
        *,
        allowed_keys: set[str] | None = None,
    ) -> tuple[ModelState, tuple[PatchOp, ...]]:
        ops = updates_dict_to_patch_ops(state, updates, allowed_keys=allowed_keys)
        if not ops:
            return state, ()
        patch = StatePatch(
            patch_id=f"local-{state.state_hash()[:10]}",
            base_commit=state.state_hash(),
            branch_id=self._branch_id,
            agent_id=self._agent_id,
            ops=ops,
        )
        return apply_patch_pure(state, patch), ops
