from __future__ import annotations

import json
from pathlib import Path

import pytest

from swarmbench.config import DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.gates import (
    MAX_REJECTION_BYTES,
    GateRejection,
    MergeGate,
    RejectionCode,
    ReplayEvalOutput,
)
from swarmbench.ledger import BudgetLedger, PricingTable, SolverOpKind
from swarmbench.state import ModelState, PatchOp, PatchOpKind, StatePatch, TypedStateStore


class SyntheticPhysicsEvaluator:
    """Deterministic fixture satisfying ReplayEvaluator and billing 1.0 SU."""

    def __init__(self) -> None:
        self.injected_mass_residual: float | None = None
        self.injected_energy_residual: float | None = None
        self.injected_all_finite: bool = True
        self.injected_sat_err: float = 0.0
        self.injected_bounds_ok: bool = True
        self.injected_violations: tuple[str, ...] = ()

    def static_bounds(self) -> dict[str, tuple[float, float]]:
        return {
            "params.g_00": (1e-6, 100.0),
            "params.g_01": (1e-6, 100.0),
            "controls.u_0": (0.0, 10.0),
        }

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        res = ledger.reserve_solver(
            op_kind=SolverOpKind.FORWARD,
            agent_id=agent_id,
            branch_id=branch_id,
            role=role,
        )
        g00 = state.params.get("g_00", 1.0)
        g01 = state.params.get("g_01", 1.0)
        u0 = state.controls.get("u_0", 0.5)
        obj = 10.0 * g00 + 5.0 * g01 + 2.0 * u0
        misfit = abs(g00 - 2.0) + abs(g01 - 3.0)
        ledger.settle_solver(res, wall_time_s=0.001)

        mass_res = (
            self.injected_mass_residual
            if self.injected_mass_residual is not None
            else (1e-10 if state.discrete.get("valve_ok", 1) == 1 else 2e-3)
        )
        return ReplayEvalOutput(
            metrics={"operating_objective": obj, "calibration_misfit": misfit},
            mass_residual=mass_res,
            energy_residual=self.injected_energy_residual,
            all_finite=self.injected_all_finite,
            dynamic_bounds_ok=self.injected_bounds_ok,
            dynamic_bound_violations=self.injected_violations,
            active_node_count=4,
            expected_node_count=4,
            saturation_sum_error=self.injected_sat_err,
        )


def _make_setup(
    tmp_path: Path,
    *,
    max_su: float = 20.0,
    require_claims: bool = False,
) -> tuple[TypedStateStore, MergeGate, BudgetLedger, SyntheticPhysicsEvaluator, Path]:
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    ledger = BudgetLedger(
        cap=BudgetCap(max_usd=1.0, max_solver_units=max_su),
        pricing=pricing,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    init = ModelState(
        env_name="netflow",
        seed=101,
        params={"g_00": 1.0, "g_01": 1.0},
        controls={"u_0": 0.5},
        discrete={"unit_scale": 1, "valve_ok": 1},
        required_keys=("params.g_00", "discrete.unit_scale"),
    )
    store = TypedStateStore(init)
    evaluator = SyntheticPhysicsEvaluator()
    audit_path = tmp_path / "gate_audit.jsonl"
    gate = MergeGate(
        evaluator,
        ledger,
        audit_path=audit_path,
        require_claim_metrics=require_claims,
    )
    return store, gate, ledger, evaluator, audit_path


def test_valid_patch_accepted_audited_and_billed(tmp_path: Path) -> None:
    store, gate, ledger, _, audit_path = _make_setup(tmp_path)
    root_id = store.head().commit_id
    patch = StatePatch(
        patch_id="p1",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        claim_metrics={"operating_objective": 26.0},
    )
    outcome = store.commit(patch, gate_fn=gate.verify)
    assert outcome.status == "COMMITTED"
    assert outcome.commit is not None
    assert outcome.commit.verified_metrics["operating_objective"] == pytest.approx(26.0)
    assert ledger.snapshot().spent_solver_units == pytest.approx(1.0)
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["accepted"] is True
    assert entry["replay_hash"]


def test_disjoint_auto_merge_verifies_claims_and_commits_merged_metrics(tmp_path: Path) -> None:
    store, gate, ledger, _, _ = _make_setup(tmp_path)
    root_id = store.head().commit_id
    p1 = StatePatch(
        patch_id="p1",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        claim_metrics={"operating_objective": 26.0},
    )
    p2 = StatePatch(
        patch_id="p2",
        base_commit=root_id,
        branch_id="b2",
        agent_id="w2",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_01", value=3.0),),
        claim_metrics={"operating_objective": 26.0},  # 10*1 + 5*3 + 2*0.5 = 26.0 on base+p2
    )
    o1 = store.commit(p1, gate_fn=gate.verify)
    o2 = store.commit(p2, gate_fn=gate.verify)
    assert o1.status == "COMMITTED"
    assert o2.status == "COMMITTED" and o2.commit is not None
    assert o2.commit.is_auto_merge is True
    # Merged state: 10*2 + 5*3 + 2*0.5 = 36.0
    assert o2.commit.verified_metrics["operating_objective"] == pytest.approx(36.0)
    # 1 SU for p1 + 1 SU for p2 merged + 1 SU for p2 pure claim check = 3.0 SU
    assert ledger.snapshot().spent_solver_units == pytest.approx(3.0)


def test_rejection_payload_is_compact_json_under_512_bytes() -> None:
    for code in RejectionCode:
        rej = GateRejection(
            code=code,
            field="params.very_long_" + "x" * 100,
            expected="expected_" + "y" * 100,
            actual="actual_" + "z" * 100,
            magnitude=1.25,
        )
        encoded = rej.compact_json()
        assert len(encoded.encode("utf-8")) <= MAX_REJECTION_BYTES
        assert "\n" not in encoded


def test_rejects_silent_param_drop_at_zero_solver_cost(tmp_path: Path) -> None:
    store, gate, ledger, _, _ = _make_setup(tmp_path)
    root_id = store.head().commit_id
    patch = StatePatch(
        patch_id="drop",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.DELETE_KEY, key="discrete.unit_scale"),),
    )
    outcome = store.commit(patch, gate_fn=gate.verify)
    assert outcome.status == "GATE_REJECTED"
    assert outcome.gate_rejection is not None
    assert outcome.gate_rejection["rejections"][0]["code"] == RejectionCode.SILENT_PARAM_DROP.value
    assert outcome.gate_rejection["rejections"][0]["field"] == "discrete.unit_scale"
    assert ledger.snapshot().spent_solver_units == 0.0
    assert store.head().commit_id == root_id


def test_rejects_physical_bounds_and_saturation_sum_violations(tmp_path: Path) -> None:
    store, gate, ledger, evaluator, _ = _make_setup(tmp_path)
    root_id = store.head().commit_id

    bad_bound = StatePatch(
        patch_id="neg_g",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=-0.5),),
    )
    o1 = store.commit(bad_bound, gate_fn=gate.verify)
    assert o1.status == "GATE_REJECTED"
    assert o1.gate_rejection is not None
    assert (
        o1.gate_rejection["rejections"][0]["code"] == RejectionCode.INVARIANT_PHYSICAL_BOUNDS.value
    )
    assert ledger.snapshot().spent_solver_units == 0.0

    evaluator.injected_sat_err = 1e-3
    bad_sat = StatePatch(
        patch_id="sat_err",
        base_commit=root_id,
        branch_id="b1",
        agent_id="w1",
        ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
    )
    o2 = store.commit(bad_sat, gate_fn=gate.verify)
    assert o2.status == "GATE_REJECTED"
    assert o2.gate_rejection is not None
    assert (
        o2.gate_rejection["rejections"][0]["code"] == RejectionCode.INVARIANT_PHYSICAL_BOUNDS.value
    )
    assert store.head().commit_id == root_id


def test_rejects_mass_and_energy_conservation_violations(tmp_path: Path) -> None:
    store, gate, _, evaluator, _ = _make_setup(tmp_path)
    root_id = store.head().commit_id

    evaluator.injected_mass_residual = 1.5e-4
    o1 = store.commit(
        StatePatch(
            patch_id="mass_bad",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        ),
        gate_fn=gate.verify,
    )
    assert o1.status == "GATE_REJECTED"
    assert o1.gate_rejection is not None
    assert o1.gate_rejection["rejections"][0]["code"] == RejectionCode.INVARIANT_MASS_BALANCE.value
    assert o1.gate_rejection["rejections"][0]["magnitude"] == pytest.approx(1.5e-4)

    evaluator.injected_mass_residual = 1e-10
    evaluator.injected_energy_residual = 2e-4
    o2 = store.commit(
        StatePatch(
            patch_id="energy_bad",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        ),
        gate_fn=gate.verify,
    )
    assert o2.status == "GATE_REJECTED"
    assert o2.gate_rejection is not None
    assert (
        o2.gate_rejection["rejections"][0]["code"] == RejectionCode.INVARIANT_ENERGY_BALANCE.value
    )
    assert store.head().commit_id == root_id


def test_rejects_lying_agent_claim_mismatch(tmp_path: Path) -> None:
    store, gate, _, _, _ = _make_setup(tmp_path, require_claims=True)
    root_id = store.head().commit_id

    # Inflated claim (+5% above 26.0 -> 27.3)
    o1 = store.commit(
        StatePatch(
            patch_id="lie",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
            claim_metrics={"operating_objective": 27.3},
        ),
        gate_fn=gate.verify,
    )
    assert o1.status == "GATE_REJECTED"
    assert o1.gate_rejection is not None
    assert o1.gate_rejection["rejections"][0]["code"] == RejectionCode.CLAIM_MISMATCH.value
    assert o1.gate_rejection["rejections"][0]["magnitude"] == pytest.approx(1.3)

    # Empty claim_metrics rejected when require_claim_metrics=True
    o2 = store.commit(
        StatePatch(
            patch_id="empty_claims",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
            claim_metrics={},
        ),
        gate_fn=gate.verify,
    )
    assert o2.status == "GATE_REJECTED"
    assert o2.gate_rejection is not None
    assert o2.gate_rejection["rejections"][0]["code"] == RejectionCode.CLAIM_MISMATCH.value


def test_rejects_stale_cache_claimed_state_hash(tmp_path: Path) -> None:
    store, gate, _, _, _ = _make_setup(tmp_path)
    root_id = store.head().commit_id
    stale_hash = store.head_state().state_hash()

    o1 = store.commit(
        StatePatch(
            patch_id="stale_hash",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
            claimed_state_hash=stale_hash,
        ),
        gate_fn=gate.verify,
    )
    assert o1.status == "GATE_REJECTED"
    assert o1.gate_rejection is not None
    assert o1.gate_rejection["rejections"][0]["code"] == RejectionCode.CLAIM_MISMATCH.value
    assert o1.gate_rejection["rejections"][0]["field"] == "claimed_state_hash"


def test_fail_closed_when_budget_exhausted_during_replay(tmp_path: Path) -> None:
    store, gate, ledger, _, _ = _make_setup(tmp_path, max_su=1.0)
    root_id = store.head().commit_id

    # Exhaust solver budget before gate replay
    res = ledger.reserve_solver(
        op_kind=SolverOpKind.FORWARD,
        agent_id="w1",
        branch_id="b1",
        role="worker",
    )
    ledger.settle_solver(res, wall_time_s=0.01)

    outcome = store.commit(
        StatePatch(
            patch_id="no_su",
            base_commit=root_id,
            branch_id="b1",
            agent_id="w1",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=2.0),),
        ),
        gate_fn=gate.verify,
    )
    assert outcome.status == "GATE_REJECTED"
    assert outcome.gate_rejection is not None
    assert outcome.gate_rejection["rejections"][0]["code"] == RejectionCode.BUDGET_EXHAUSTED.value
    assert store.head().commit_id == root_id
