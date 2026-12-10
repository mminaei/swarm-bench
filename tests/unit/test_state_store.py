from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from swarmbench.state import (
    CommitOutcome,
    ModelState,
    PatchOp,
    PatchOpKind,
    StatePatch,
    TypedStateStore,
    apply_patch_pure,
)


@dataclass(frozen=True, slots=True)
class _StubGateResult:
    accepted: bool
    verified_metrics: dict[str, float]
    rejection_payload: dict[str, Any] | None = None


def _base_state() -> ModelState:
    return ModelState(
        env_name="netflow",
        seed=101,
        params={"g_00": 1.0, "g_01": 2.0, "g_02": 3.0},
        controls={"u_0": 0.5},
        discrete={"valve_0": 1, "unit_scale": 1},
        required_keys=("params.g_00", "discrete.unit_scale"),
    )


def test_canonical_state_hash_order_independent() -> None:
    s1 = ModelState(
        env_name="netflow",
        seed=101,
        params={"g_00": 1.0, "g_01": 2.0},
        controls={"u_1": 0.2, "u_0": 0.1},
    )
    s2 = ModelState(
        env_name="netflow",
        seed=101,
        params={"g_01": 2.0, "g_00": 1.0},
        controls={"u_0": 0.1, "u_1": 0.2},
    )
    assert s1.canonical_json() == s2.canonical_json()
    assert s1.state_hash() == s2.state_hash()


def test_fast_forward_commit_and_commits_jsonl_persistence(tmp_path: Path) -> None:
    commits_path = tmp_path / "commits.jsonl"
    init = _base_state()
    init_hash = init.state_hash()
    store = TypedStateStore(init, commits_path=commits_path)
    root = store.head()

    p1 = StatePatch(
        patch_id="p1",
        base_commit=root.commit_id,
        branch_id="b1",
        agent_id="a1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.5),),
    )
    applied = apply_patch_pure(init, p1)
    assert init.state_hash() == init_hash
    assert applied.params["g_00"] == 1.5

    o1 = store.commit(p1)
    assert o1.status == "COMMITTED"
    assert o1.commit is not None

    p2 = StatePatch(
        patch_id="p2",
        base_commit=o1.commit.commit_id,
        branch_id="b1",
        agent_id="a1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_01", value=2.5),),
    )
    o2 = store.commit(p2)
    assert o2.status == "COMMITTED" and o2.commit is not None

    p3 = StatePatch(
        patch_id="p3",
        base_commit=o2.commit.commit_id,
        branch_id="b1",
        agent_id="a1",
        ops=(PatchOp(op=PatchOpKind.SET_CONTROL, key="u_0", value=0.8),),
    )
    o3 = store.commit(p3)
    assert o3.status == "COMMITTED"

    lines = commits_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    parsed = [json.loads(ln) for ln in lines]
    assert parsed[1]["parent_ids"] == [root.commit_id]
    assert parsed[2]["parent_ids"] == [o1.commit.commit_id]
    assert store.get_state(root.commit_id).state_hash() == init_hash


def test_disjoint_concurrent_edits_auto_merge_when_gate_accepts() -> None:
    store = TypedStateStore(_base_state())
    root_id = store.head().commit_id

    p1 = StatePatch(
        patch_id="p1",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.8),),
    )
    p2 = StatePatch(
        patch_id="p2",
        base_commit=root_id,
        branch_id="b2",
        agent_id="w2",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_01", value=2.8),),
    )

    def accept_gate(
        cand: ModelState,
        patch: StatePatch,
        base: ModelState,
        head: ModelState,
        is_auto_merge: bool,
    ) -> _StubGateResult:
        _ = (cand, patch, base, head, is_auto_merge)
        return _StubGateResult(accepted=True, verified_metrics={"loss": 0.1})

    o1 = store.commit(p1, gate_fn=accept_gate)
    o2 = store.commit(p2, gate_fn=accept_gate)
    assert o1.status == "COMMITTED" and o1.commit is not None
    assert o2.status == "COMMITTED" and o2.commit is not None
    assert o2.commit.is_auto_merge is True
    assert o2.commit.parent_ids == (o1.commit.commit_id, root_id)

    merged = store.head_state()
    assert merged.params["g_00"] == 1.8
    assert merged.params["g_01"] == 2.8


def test_revert_restores_exact_state_hash_append_only() -> None:
    store = TypedStateStore(_base_state())
    commits: list[str] = [store.head().commit_id]
    for i in range(4):
        p = StatePatch(
            patch_id=f"p{i}",
            base_commit=commits[-1],
            branch_id="b0",
            agent_id="w0",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=10.0 + i),),
        )
        out = store.commit(p)
        assert out.commit is not None
        commits.append(out.commit.commit_id)

    c1_state_hash = store.get_state(commits[1]).state_hash()
    hist_before = len(store.history())
    rev = store.revert(commits[1])
    assert rev.is_revert is True
    assert rev.reverted_to_commit == commits[1]
    assert store.head_state().state_hash() == c1_state_hash
    assert len(store.history()) == hist_before + 1


def test_bisect_finds_first_bad_commit_in_log_n() -> None:
    store = TypedStateStore(_base_state())
    chain: list[str] = [store.head().commit_id]
    for i in range(1, 32):
        val = 1.0 if i < 19 else -1.0
        p = StatePatch(
            patch_id=f"p{i}",
            base_commit=chain[-1],
            branch_id="b0",
            agent_id="w0",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=val),),
        )
        out = store.commit(p)
        assert out.commit is not None
        chain.append(out.commit.commit_id)

    def invariant_fn(state: ModelState) -> bool:
        return state.params["g_00"] > 0.0

    r1 = store.bisect(invariant_fn, chain[0], chain[-1])
    r2 = store.bisect(invariant_fn, chain[0], chain[-1])
    assert r1 == r2
    assert r1.first_bad_commit_id == chain[19]
    assert r1.last_good_commit_id == chain[18]
    assert r1.evaluations_performed <= math.ceil(math.log2(32)) + 2


def test_concurrent_overwrite_race_barrier_detects_conflict() -> None:
    store = TypedStateStore(_base_state())
    root_id = store.head().commit_id
    barrier = threading.Barrier(2)
    outcomes: list[CommitOutcome] = []
    lock = threading.Lock()

    def worker(idx: int, new_val: float) -> None:
        patch = StatePatch(
            patch_id=f"race-{idx}",
            base_commit=root_id,
            branch_id=f"b{idx}",
            agent_id=f"w{idx}",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=new_val),),
        )
        barrier.wait(timeout=5.0)
        res = store.commit(patch)
        with lock:
            outcomes.append(res)

    t1 = threading.Thread(target=worker, args=(1, 11.0))
    t2 = threading.Thread(target=worker, args=(2, 22.0))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    committed = [o for o in outcomes if o.status == "COMMITTED"]
    conflicts = [o for o in outcomes if o.status == "CONFLICT"]
    assert len(committed) == 1
    assert len(conflicts) == 1
    detail = conflicts[0].conflict
    assert detail is not None
    assert detail.code == "CONFLICT_KEY_OVERLAP"
    assert detail.conflicting_keys == ("params.g_00",)
    assert detail.base_values == {"params.g_00": 1.0}
    assert detail.main_values != detail.proposed_values


def test_disjoint_auto_merge_rejected_when_gate_rejects() -> None:
    store = TypedStateStore(_base_state())
    root_id = store.head().commit_id

    o1 = store.commit(
        StatePatch(
            patch_id="p1",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        )
    )
    assert o1.commit is not None

    def reject_gate(
        cand: ModelState,
        patch: StatePatch,
        base: ModelState,
        head: ModelState,
        is_auto_merge: bool,
    ) -> _StubGateResult:
        _ = (cand, patch, base, head, is_auto_merge)
        return _StubGateResult(
            accepted=False,
            verified_metrics={},
            rejection_payload={"code": "INVARIANT_MASS_BALANCE"},
        )

    o2 = store.commit(
        StatePatch(
            patch_id="p2",
            base_commit=root_id,
            branch_id="b2",
            agent_id="w2",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_01", value=3.0),),
        ),
        gate_fn=reject_gate,
    )
    assert o2.status == "GATE_REJECTED"
    assert store.head().commit_id == o1.commit.commit_id


def test_stale_unknown_or_non_ancestor_base_commit_rejected() -> None:
    store = TypedStateStore(_base_state(), max_base_staleness=1)
    root_id = store.head().commit_id

    # Unknown base_commit
    o_unknown = store.commit(
        StatePatch(
            patch_id="p_unk",
            base_commit="nonexistent",
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        )
    )
    assert o_unknown.status == "STALE_BASE"
    assert o_unknown.conflict is not None
    assert o_unknown.conflict.code == "STALE_BASE_COMMIT"

    # Build 2 commits so root exceeds max_base_staleness=1
    c1 = store.commit(
        StatePatch(
            patch_id="p1",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        )
    )
    assert c1.commit is not None
    c2 = store.commit(
        StatePatch(
            patch_id="p2",
            base_commit=c1.commit.commit_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.0),),  # ABA back to 1.0!
        )
    )
    assert c2.commit is not None

    o_stale = store.commit(
        StatePatch(
            patch_id="p_stale",
            base_commit=root_id,
            branch_id="b2",
            agent_id="w2",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_01", value=5.0),),
        )
    )
    assert o_stale.status == "STALE_BASE"
    assert o_stale.conflict is not None and o_stale.conflict.code == "STALE_BASE_COMMIT"

    # Separate store without staleness cap for ABA conflict & revert barrier & CAS mismatch
    store2 = TypedStateStore(_base_state())
    r2 = store2.head().commit_id
    s2_c1 = store2.commit(
        StatePatch(
            patch_id="a1",
            base_commit=r2,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=9.0),),
        )
    )
    assert s2_c1.commit is not None
    s2_c2 = store2.commit(
        StatePatch(
            patch_id="a2",
            base_commit=s2_c1.commit.commit_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.0),),
        )
    )
    assert s2_c2.commit is not None
    # Patch based on r2 editing g_00 MUST trigger CONFLICT_KEY_OVERLAP despite ABA return to 1.0
    o_aba = store2.commit(
        StatePatch(
            patch_id="aba",
            base_commit=r2,
            branch_id="b2",
            agent_id="w2",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=4.0),),
        )
    )
    assert o_aba.status == "CONFLICT"
    assert o_aba.conflict is not None
    assert o_aba.conflict.code == "CONFLICT_KEY_OVERLAP"

    # Intervening revert barrier invalidates s2_c1
    store2.revert(r2)
    o_reverted = store2.commit(
        StatePatch(
            patch_id="after_rev",
            base_commit=s2_c1.commit.commit_id,
            branch_id="b2",
            agent_id="w2",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_02", value=7.0),),
        )
    )
    assert o_reverted.status == "STALE_BASE"
    assert o_reverted.conflict is not None and o_reverted.conflict.code == "STALE_BASE_COMMIT"

    # CAS mismatch
    o_cas = store2.commit(
        StatePatch(
            patch_id="cas",
            base_commit=store2.head().commit_id,
            branch_id="b2",
            agent_id="w2",
            ops=(
                PatchOp(
                    op=PatchOpKind.SET_PARAM,
                    key="g_00",
                    value=5.0,
                    expected_old_value=999.0,
                ),
            ),
        )
    )
    assert o_cas.status == "CONFLICT"
    assert o_cas.conflict is not None and o_cas.conflict.code == "CAS_MISMATCH"


def test_rejects_prose_extra_fields_and_nan_values() -> None:
    # Extra prose field in StatePatch
    with pytest.raises(ValidationError):
        StatePatch.model_validate(
            {
                "patch_id": "p1",
                "base_commit": "c0",
                "branch_id": "b1",
                "agent_id": "a1",
                "ops": [{"op": "set_param", "key": "g_00", "value": 1.0}],
                "explanation": "long prose paragraph",
            }
        )

    # Duplicate qualified_key ops in one StatePatch
    with pytest.raises(ValidationError):
        StatePatch(
            patch_id="p1",
            base_commit="c0",
            branch_id="b1",
            agent_id="a1",
            ops=(
                PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.0),
                PatchOp(op=PatchOpKind.DELETE_KEY, key="params.g_00"),
            ),
        )

    # Multi-line / long prose in ModelState.metadata
    with pytest.raises(ValidationError):
        ModelState(env_name="netflow", seed=101, metadata={"note": "line1\nline2"})
    with pytest.raises(ValidationError):
        ModelState(env_name="netflow", seed=101, metadata={"note": "x" * 129})

    # NaN / Inf in params and claim_metrics
    with pytest.raises(ValidationError):
        ModelState(env_name="netflow", seed=101, params={"g_00": float("nan")})
    with pytest.raises(ValidationError):
        ModelState(env_name="netflow", seed=101, params={"g_00": float("inf")})
    with pytest.raises(ValidationError):
        StatePatch(
            patch_id="p1",
            base_commit="c0",
            branch_id="b1",
            agent_id="a1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.0),),
            claim_metrics={"loss": float("nan")},
        )


def test_bisect_rejects_invalid_endpoints() -> None:
    store = TypedStateStore(_base_state())
    c0 = store.head().commit_id
    o1 = store.commit(
        StatePatch(
            patch_id="p1",
            base_commit=c0,
            branch_id="b1",
            agent_id="a1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=-1.0),),
        )
    )
    assert o1.commit is not None
    c1 = o1.commit.commit_id

    # good fails invariant
    with pytest.raises(ValueError):
        store.bisect(lambda s: s.params["g_00"] < 0, c0, c1)
    # bad passes invariant
    with pytest.raises(ValueError):
        store.bisect(lambda s: s.params["g_00"] > -5.0, c0, c1)
    # good is not ancestor of bad
    with pytest.raises(ValueError):
        store.bisect(lambda s: s.params["g_00"] > 0, c1, c0)
