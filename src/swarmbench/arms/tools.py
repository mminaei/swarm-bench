from __future__ import annotations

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
from swarmbench.state.diff import apply_patch_pure
from swarmbench.state.models import ModelState, PatchOp, PatchOpKind, StatePatch

_TOOL_READ_STATE = ToolSchema(
    name="read_state",
    description=(
        "Read compact JSON view of active parameters, controls, discrete flags, and static bounds."
    ),
    parameters_json_schema={
        "type": "object",
        "properties": {"branch_id": {"type": ["string", "null"]}},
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
    description="Apply typed parameter/control/discrete updates to candidate state.",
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
    description=(
        "Propose an MVCC StatePatch with optional ReplayEvalOutput claims for MergeGate."
    ),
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


def updates_dict_to_patch_ops(
    state: ModelState,
    updates: dict[str, Any],
    *,
    allowed_keys: set[str] | None = None,
) -> tuple[PatchOp, ...]:
    """Convert qualified key updates ('params.k', 'controls.k', 'discrete.k') to PatchOps."""
    ops: list[PatchOp] = []
    for raw_k, val in sorted(updates.items()):
        if raw_k.startswith("__"):
            continue
        if "." in raw_k:
            section, key = raw_k.split(".", 1)
        elif raw_k in state.params:
            section, key = "params", raw_k
        elif raw_k in state.controls:
            section, key = "controls", raw_k
        elif raw_k in state.discrete:
            section, key = "discrete", raw_k
        else:
            continue

        qkey = f"{section}.{key}"
        if allowed_keys is not None and qkey not in allowed_keys:
            continue

        if section == "params":
            if isinstance(val, bool) or not isinstance(val, int | float):
                continue
            ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key=key, value=float(val)))
        elif section == "controls":
            if isinstance(val, bool) or not isinstance(val, int | float):
                continue
            ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key=key, value=float(val)))
        elif section == "discrete":
            if isinstance(val, float) and val.is_integer():
                val_clean: int | str | bool = int(val)
            elif isinstance(val, (int, str, bool)):
                val_clean = val
            else:
                continue
            ops.append(PatchOp(op=PatchOpKind.SET_DISCRETE, key=key, value=val_clean))
    return tuple(ops)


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


def adjoint_to_compact_dict(adj: AdjointResult) -> dict[str, Any]:
    return {
        "state_hash": adj.forward.state_hash,
        "forward": forward_to_compact_dict(adj.forward),
        "grad_scalar_objective": {
            k: round(float(v), 6) for k, v in sorted(adj.grad_scalar_objective.items())
        },
    }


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

    def read_state_payload(
        self,
        state: ModelState,
        *,
        allowed_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        bounds = self._env.static_bounds()
        if allowed_keys is None:
            params = {k: round(float(v), 6) for k, v in state.params.items()}
            controls = {k: round(float(v), 6) for k, v in state.controls.items()}
            discrete = dict(state.discrete)
            b_slice = {k: [lo, hi] for k, (lo, hi) in bounds.items()}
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
        return {
            "state": {"params": params, "controls": controls, "discrete": discrete},
            "state_hash": state.state_hash(),
            "static_bounds": b_slice,
            "allowed_keys": sorted(allowed_keys) if allowed_keys is not None else None,
        }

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
        max_probes: int = 4,
    ) -> tuple[CoarseResult, dict[str, float]]:
        base = self._env.evaluate_coarse(
            state,
            self._ledger,
            agent_id=self._agent_id,
            branch_id=self._branch_id,
            role=self._role,
        )
        dir_grads: dict[str, float] = {}
        bounds = self._env.static_bounds()
        keys = list(probe_keys or [])[:max_probes]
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
        return base, dir_grads

    def apply_edit(
        self,
        state: ModelState,
        updates: dict[str, Any],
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
