from __future__ import annotations

from swarmbench.state.models import ModelState, PatchOp, PatchOpKind


class MutableWorkspace:
    """Lock-free / last-write-wins mutable shared state baseline (no MVCC, no MergeGate)."""

    def __init__(self, initial_state: ModelState) -> None:
        self._state = initial_state
        self._snapshots: list[ModelState] = [initial_state]
        self._write_log: list[tuple[str, tuple[str, ...]]] = []

    def read(self) -> ModelState:
        return self._state

    def write_ops_unguarded(self, ops: tuple[PatchOp, ...], *, agent_id: str) -> ModelState:
        """Overwrite keys directly onto current state without locking or base_commit checks."""
        curr = self._state
        params = dict(curr.params)
        controls = dict(curr.controls)
        discrete = dict(curr.discrete)
        touched: list[str] = []

        for op in ops:
            qk = op.qualified_key()
            touched.append(qk)
            if op.op == PatchOpKind.SET_PARAM and op.value is not None and not isinstance(
                op.value, bool
            ):
                params[op.key] = float(op.value)
            elif op.op == PatchOpKind.SET_CONTROL and op.value is not None and not isinstance(
                op.value, bool
            ):
                controls[op.key] = float(op.value)
            elif op.op == PatchOpKind.SET_DISCRETE and op.value is not None and not isinstance(
                op.value, float
            ):
                discrete[op.key] = op.value
            elif op.op == PatchOpKind.DELETE_KEY:
                section, key = qk.split(".")
                if section == "params":
                    params.pop(key, None)
                elif section == "controls":
                    controls.pop(key, None)
                elif section == "discrete":
                    discrete.pop(key, None)

        new_state = ModelState(
            schema_version=curr.schema_version,
            env_name=curr.env_name,
            seed=curr.seed,
            params=params,
            controls=controls,
            discrete=discrete,
            required_keys=curr.required_keys,
            metadata=dict(curr.metadata),
        )
        self._state = new_state
        self._snapshots.append(new_state)
        self._write_log.append((agent_id, tuple(touched)))
        return new_state

    def snapshots(self) -> tuple[ModelState, ...]:
        return tuple(self._snapshots)

    def write_log(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        return tuple(self._write_log)
