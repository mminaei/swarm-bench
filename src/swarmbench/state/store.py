from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from swarmbench.state.diff import (
    PatchApplicationError,
    apply_patch_pure,
    get_qualified_value,
    patch_touched_keys,
    touched_keys_between,
)
from swarmbench.state.models import (
    CommitRecord,
    ConflictDetail,
    ModelState,
    PatchOpKind,
    StatePatch,
)


class GateCallbackResult(Protocol):
    @property
    def accepted(self) -> bool: ...
    @property
    def verified_metrics(self) -> dict[str, float]: ...
    @property
    def rejection_payload(self) -> dict[str, Any] | None: ...


GateFn = Callable[[ModelState, StatePatch, ModelState, ModelState, bool], GateCallbackResult]


@dataclass(frozen=True, slots=True)
class CommitOutcome:
    status: Literal["COMMITTED", "CONFLICT", "GATE_REJECTED", "STALE_BASE"]
    commit: CommitRecord | None = None
    conflict: ConflictDetail | None = None
    gate_rejection: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class BisectResult:
    first_bad_commit_id: str
    last_good_commit_id: str
    evaluations_performed: int
    checked_commits: tuple[str, ...]


class TypedStateStore:
    """Thread-safe MVCC commit DAG with optimistic concurrency control."""

    def __init__(
        self,
        initial_state: ModelState,
        *,
        commits_path: Path | None = None,
        allow_disjoint_auto_merge: bool = True,
        max_base_staleness: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._commits_path = commits_path
        self._allow_disjoint_auto_merge = allow_disjoint_auto_merge
        self._max_base_staleness = max_base_staleness
        if self._commits_path is not None:
            self._commits_path.parent.mkdir(parents=True, exist_ok=True)

        self._commit_seq = 0
        root_id = self._next_commit_id()
        root_commit = CommitRecord(
            commit_id=root_id,
            parent_ids=(),
            branch_id="main",
            agent_id="system",
            state_hash=initial_state.state_hash(),
            patch_id=None,
            touched_keys=(),
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        self._commits: dict[str, CommitRecord] = {root_id: root_commit}
        self._states: dict[str, ModelState] = {root_id: initial_state}
        self._heads: dict[str, str] = {"main": root_id}
        self._persist_commit(root_commit)

    def _next_commit_id(self) -> str:
        cid = f"c{self._commit_seq:06d}"
        self._commit_seq += 1
        return cid

    def _persist_commit(self, record: CommitRecord) -> None:
        if self._commits_path is not None:
            with self._commits_path.open("a", encoding="utf-8") as f:
                f.write(record.to_json_line() + "\n")
                f.flush()

    def _first_parent_chain_to(self, commit_id: str) -> tuple[CommitRecord, ...]:
        if commit_id not in self._commits:
            raise KeyError(f"Unknown commit_id: {commit_id!r}")
        chain: list[CommitRecord] = []
        curr: str | None = commit_id
        while curr is not None:
            rec = self._commits[curr]
            chain.append(rec)
            curr = rec.parent_ids[0] if rec.parent_ids else None
        chain.reverse()
        return tuple(chain)

    def head(self, branch: str = "main") -> CommitRecord:
        with self._lock:
            if branch not in self._heads:
                raise KeyError(f"Unknown branch: {branch!r}")
            return self._commits[self._heads[branch]]

    def head_state(self, branch: str = "main") -> ModelState:
        with self._lock:
            return self._states[self.head(branch).commit_id]

    def get_commit(self, commit_id: str) -> CommitRecord:
        with self._lock:
            if commit_id not in self._commits:
                raise KeyError(f"Unknown commit_id: {commit_id!r}")
            return self._commits[commit_id]

    def get_state(self, commit_id: str) -> ModelState:
        with self._lock:
            if commit_id not in self._states:
                raise KeyError(f"Unknown commit_id: {commit_id!r}")
            return self._states[commit_id]

    def history(self, branch: str = "main") -> tuple[CommitRecord, ...]:
        with self._lock:
            return self._first_parent_chain_to(self.head(branch).commit_id)

    def _proposed_values_for_keys(
        self,
        patch: StatePatch,
        keys: tuple[str, ...],
    ) -> dict[str, float | int | str | bool | None]:
        op_by_qk = {op.qualified_key(): op for op in patch.ops}
        out: dict[str, float | int | str | bool | None] = {}
        for qk in keys:
            op = op_by_qk.get(qk)
            if op is None or op.op == PatchOpKind.DELETE_KEY:
                out[qk] = None
            else:
                out[qk] = op.value
        return out

    def commit(
        self,
        patch: StatePatch,
        *,
        gate_fn: GateFn | None = None,
        target_branch: str = "main",
    ) -> CommitOutcome:
        """Optimistic-concurrency commit under threading.RLock."""
        with self._lock:
            if target_branch not in self._heads:
                raise KeyError(f"Unknown target_branch: {target_branch!r}")
            head_rec = self._commits[self._heads[target_branch]]
            head_state = self._states[head_rec.commit_id]
            chain = self._first_parent_chain_to(head_rec.commit_id)
            chain_ids = [c.commit_id for c in chain]

            if patch.base_commit not in self._commits or patch.base_commit not in chain_ids:
                return CommitOutcome(
                    status="STALE_BASE",
                    conflict=ConflictDetail(
                        code="STALE_BASE_COMMIT",
                        base_commit=patch.base_commit,
                        head_commit=head_rec.commit_id,
                        conflicting_keys=(),
                        base_values={},
                        main_values={},
                        proposed_values={},
                    ),
                )

            base_idx = chain_ids.index(patch.base_commit)
            head_idx = len(chain_ids) - 1
            distance = head_idx - base_idx
            base_state = self._states[patch.base_commit]

            if self._max_base_staleness is not None and distance > self._max_base_staleness:
                return CommitOutcome(
                    status="STALE_BASE",
                    conflict=ConflictDetail(
                        code="STALE_BASE_COMMIT",
                        base_commit=patch.base_commit,
                        head_commit=head_rec.commit_id,
                        conflicting_keys=(),
                        base_values={},
                        main_values={},
                        proposed_values={},
                    ),
                )

            # Check intervening revert rollback barrier
            for mid_rec in chain[base_idx + 1 :]:
                if mid_rec.is_revert and mid_rec.reverted_to_commit is not None:
                    rev_target = mid_rec.reverted_to_commit
                    if rev_target in chain_ids and chain_ids.index(rev_target) <= base_idx:
                        return CommitOutcome(
                            status="STALE_BASE",
                            conflict=ConflictDetail(
                                code="STALE_BASE_COMMIT",
                                base_commit=patch.base_commit,
                                head_commit=head_rec.commit_id,
                                conflicting_keys=(),
                                base_values={},
                                main_values={},
                                proposed_values={},
                            ),
                        )

            p_keys = patch_touched_keys(patch)
            if patch.base_commit == head_rec.commit_id:
                is_auto_merge = False
            else:
                # Union of recorded touched_keys along base..head and state diff (ABA safe)
                main_keys_set: set[str] = set(touched_keys_between(base_state, head_state))
                for mid_rec in chain[base_idx + 1 :]:
                    main_keys_set.update(mid_rec.touched_keys)
                overlap = tuple(sorted(main_keys_set & p_keys))
                if overlap:
                    return CommitOutcome(
                        status="CONFLICT",
                        conflict=ConflictDetail(
                            code="CONFLICT_KEY_OVERLAP",
                            base_commit=patch.base_commit,
                            head_commit=head_rec.commit_id,
                            conflicting_keys=overlap,
                            base_values={k: get_qualified_value(base_state, k) for k in overlap},
                            main_values={k: get_qualified_value(head_state, k) for k in overlap},
                            proposed_values=self._proposed_values_for_keys(patch, overlap),
                        ),
                    )
                if not self._allow_disjoint_auto_merge:
                    return CommitOutcome(
                        status="STALE_BASE",
                        conflict=ConflictDetail(
                            code="STALE_BASE_COMMIT",
                            base_commit=patch.base_commit,
                            head_commit=head_rec.commit_id,
                            conflicting_keys=(),
                            base_values={},
                            main_values={},
                            proposed_values={},
                        ),
                    )
                is_auto_merge = True

            try:
                candidate = apply_patch_pure(head_state, patch)
            except PatchApplicationError as exc:
                qkeys = (exc.qualified_key,) if exc.qualified_key else ()
                return CommitOutcome(
                    status="CONFLICT",
                    conflict=ConflictDetail(
                        code="CAS_MISMATCH",
                        base_commit=patch.base_commit,
                        head_commit=head_rec.commit_id,
                        conflicting_keys=qkeys,
                        base_values={k: get_qualified_value(base_state, k) for k in qkeys},
                        main_values={k: get_qualified_value(head_state, k) for k in qkeys},
                        proposed_values=self._proposed_values_for_keys(patch, qkeys),
                    ),
                )

            verified_metrics: dict[str, float] = {}
            if gate_fn is not None:
                gate_res = gate_fn(candidate, patch, base_state, head_state, is_auto_merge)
                if not gate_res.accepted:
                    return CommitOutcome(
                        status="GATE_REJECTED",
                        gate_rejection=gate_res.rejection_payload,
                    )
                verified_metrics = dict(gate_res.verified_metrics)

            parent_ids: tuple[str, ...] = (
                (head_rec.commit_id, patch.base_commit)
                if is_auto_merge
                else (head_rec.commit_id,)
            )
            new_id = self._next_commit_id()
            record = CommitRecord(
                commit_id=new_id,
                parent_ids=parent_ids,
                branch_id=patch.branch_id,
                agent_id=patch.agent_id,
                state_hash=candidate.state_hash(),
                patch_id=patch.patch_id,
                touched_keys=tuple(sorted(p_keys)),
                is_auto_merge=is_auto_merge,
                verified_metrics=verified_metrics,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
            self._commits[new_id] = record
            self._states[new_id] = candidate
            self._heads[target_branch] = new_id
            self._persist_commit(record)
            return CommitOutcome(status="COMMITTED", commit=record)

    def revert(
        self,
        target_commit_id: str,
        *,
        agent_id: str = "system",
        target_branch: str = "main",
    ) -> CommitRecord:
        """Append a new revert commit restoring exact state of target_commit_id."""
        with self._lock:
            if target_branch not in self._heads:
                raise KeyError(f"Unknown target_branch: {target_branch!r}")
            if target_commit_id not in self._states:
                raise KeyError(f"Unknown target_commit_id: {target_commit_id!r}")
            head_rec = self._commits[self._heads[target_branch]]
            head_state = self._states[head_rec.commit_id]
            target_state = self._states[target_commit_id]
            touched = tuple(sorted(touched_keys_between(head_state, target_state)))

            new_id = self._next_commit_id()
            record = CommitRecord(
                commit_id=new_id,
                parent_ids=(head_rec.commit_id,),
                branch_id=target_branch,
                agent_id=agent_id,
                state_hash=target_state.state_hash(),
                patch_id=None,
                touched_keys=touched,
                is_revert=True,
                reverted_to_commit=target_commit_id,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
            self._commits[new_id] = record
            self._states[new_id] = target_state
            self._heads[target_branch] = new_id
            self._persist_commit(record)
            return record

    def bisect(
        self,
        invariant_fn: Callable[[ModelState], bool],
        good_commit_id: str,
        bad_commit_id: str,
    ) -> BisectResult:
        """Deterministic binary search along first-parent chain [good .. bad]."""
        with self._lock:
            chain_full = self._first_parent_chain_to(bad_commit_id)
            chain_ids = [c.commit_id for c in chain_full]
            if good_commit_id not in chain_ids:
                raise ValueError(
                    f"good_commit_id={good_commit_id!r} is not an ancestor of "
                    f"bad_commit_id={bad_commit_id!r}"
                )
            start_idx = chain_ids.index(good_commit_id)
            sub_ids = chain_ids[start_idx:]
            if len(sub_ids) < 2:
                raise ValueError("good_commit_id and bad_commit_id must be distinct")

            good_state = self._states[sub_ids[0]]
            bad_state = self._states[sub_ids[-1]]

            checked: list[str] = [sub_ids[0], sub_ids[-1]]
            evals = 2
            if not invariant_fn(good_state):
                raise ValueError(f"good_commit_id={good_commit_id!r} fails invariant_fn")
            if invariant_fn(bad_state):
                raise ValueError(f"bad_commit_id={bad_commit_id!r} passes invariant_fn")

            lo = 0
            hi = len(sub_ids) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                mid_id = sub_ids[mid]
                checked.append(mid_id)
                evals += 1
                if invariant_fn(self._states[mid_id]):
                    lo = mid
                else:
                    hi = mid

            return BisectResult(
                first_bad_commit_id=sub_ids[hi],
                last_good_commit_id=sub_ids[lo],
                evaluations_performed=evals,
                checked_commits=tuple(checked),
            )
