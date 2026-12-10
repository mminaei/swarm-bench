from __future__ import annotations

import math

from swarmbench.state.models import ModelState, PatchOp, PatchOpKind, StatePatch


class PatchApplicationError(ValueError):
    """Raised when a patch op is malformed or fails CAS check."""

    def __init__(self, message: str, *, qualified_key: str | None = None) -> None:
        super().__init__(message)
        self.qualified_key = qualified_key


def get_qualified_value(state: ModelState, qualified_key: str) -> float | int | str | bool | None:
    parts = qualified_key.split(".")
    if len(parts) != 2:
        raise ValueError(f"Invalid qualified key: {qualified_key!r}")
    section, key = parts
    if section == "params":
        return state.params.get(key)
    if section == "controls":
        return state.controls.get(key)
    if section == "discrete":
        return state.discrete.get(key)
    raise ValueError(f"Unknown section in qualified key: {qualified_key!r}")


def _check_cas(base_state: ModelState, op: PatchOp) -> None:
    if op.expected_old_value is None:
        return
    qk = op.qualified_key()
    current = get_qualified_value(base_state, qk)
    if current != op.expected_old_value:
        raise PatchApplicationError(
            f"CAS mismatch for {qk}: expected {op.expected_old_value!r}, found {current!r}",
            qualified_key=qk,
        )


def apply_patch_pure(base_state: ModelState, patch: StatePatch) -> ModelState:
    """Return a NEW ModelState with patch.ops applied; NEVER mutates base_state."""
    params = dict(base_state.params)
    controls = dict(base_state.controls)
    discrete = dict(base_state.discrete)

    for op in patch.ops:
        _check_cas(base_state, op)
        if op.op == PatchOpKind.SET_PARAM:
            if isinstance(op.value, bool) or not isinstance(op.value, int | float):
                raise PatchApplicationError(
                    f"set_param {op.key!r} requires numeric value, got {op.value!r}",
                    qualified_key=op.qualified_key(),
                )
            fval = float(op.value)
            if not math.isfinite(fval):
                raise PatchApplicationError(
                    f"set_param {op.key!r} requires finite value, got {op.value!r}",
                    qualified_key=op.qualified_key(),
                )
            params[op.key] = fval
        elif op.op == PatchOpKind.SET_CONTROL:
            if isinstance(op.value, bool) or not isinstance(op.value, int | float):
                raise PatchApplicationError(
                    f"set_control {op.key!r} requires numeric value, got {op.value!r}",
                    qualified_key=op.qualified_key(),
                )
            fval = float(op.value)
            if not math.isfinite(fval):
                raise PatchApplicationError(
                    f"set_control {op.key!r} requires finite value, got {op.value!r}",
                    qualified_key=op.qualified_key(),
                )
            controls[op.key] = fval
        elif op.op == PatchOpKind.SET_DISCRETE:
            if op.value is None or isinstance(op.value, float):
                raise PatchApplicationError(
                    f"set_discrete {op.key!r} requires int/str/bool, got {op.value!r}",
                    qualified_key=op.qualified_key(),
                )
            discrete[op.key] = op.value
        elif op.op == PatchOpKind.DELETE_KEY:
            section, key = op.qualified_key().split(".")
            if section == "params":
                params.pop(key, None)
            elif section == "controls":
                controls.pop(key, None)
            elif section == "discrete":
                discrete.pop(key, None)

    return ModelState(
        schema_version=base_state.schema_version,
        env_name=base_state.env_name,
        seed=base_state.seed,
        params=params,
        controls=controls,
        discrete=discrete,
        required_keys=base_state.required_keys,
        metadata=dict(base_state.metadata),
    )


def touched_keys_between(ancestor: ModelState, descendant: ModelState) -> frozenset[str]:
    """Return all qualified keys whose value was added, deleted, or modified."""
    changed: set[str] = set()
    for section, a_map, d_map in (
        ("params", ancestor.params, descendant.params),
        ("controls", ancestor.controls, descendant.controls),
        ("discrete", ancestor.discrete, descendant.discrete),
    ):
        for key in set(a_map.keys()) | set(d_map.keys()):
            if key not in a_map or key not in d_map or a_map[key] != d_map[key]:
                changed.add(f"{section}.{key}")
    return frozenset(changed)


def patch_touched_keys(patch: StatePatch) -> frozenset[str]:
    """Return all qualified keys touched by patch.ops."""
    return frozenset(op.qualified_key() for op in patch.ops)
