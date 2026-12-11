"""Task 15: budget-driven MAS-Guided rounds and gradient-gated typed-worker tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from swarmbench.arms import ArmConfig, MASGuidedArm
from swarmbench.arms import mas_guided as mas_guided_mod
from swarmbench.arms.base import MERGE_GATE_RESERVE_SU
from swarmbench.arms.mas_typed_gate import BranchProposalResult, run_typed_worker_branch
from swarmbench.arms.tools import branch_qualified_keys
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.scheduler.credit import CreditScheduler, RoundAllocation
from swarmbench.scheduler.sensitivity import (
    SensitivityEngine,
    SensitivityReport,
    SensitivityTier,
    Tier2Method,
)
from swarmbench.state.models import PatchOp, PatchOpKind, StatePatch

_SEED = 101


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _config(cap: BudgetCap, max_steps: int = 40) -> ArmConfig:
    return ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=max_steps,
    )


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=ExecutionMode.MOCK_MECHANICS)


# ---------------------------------------------------------------- (i) rounds


class _RoundScript:
    """Replaces worker + commit stages of MASGuidedArm to drive the round loop."""

    def __init__(
        self,
        *,
        accept: bool = True,
        patch: bool = True,
        rel_gain: float = 0.5,
        root_ledger: BudgetLedger | None = None,
        env: NetFlowEnv | None = None,
    ) -> None:
        self.accept = accept
        self.patch = patch
        self.rel_gain = rel_gain
        self.root_ledger = root_ledger
        self.env = env
        self.rounds = 0

    def worker(self, **kw: Any) -> BranchProposalResult:
        branch = kw["branch"]
        patch = (
            StatePatch(
                patch_id=f"{branch.branch_id}-r{kw['round_idx']}",
                base_commit=kw["base_commit"],
                branch_id=branch.branch_id,
                agent_id="fake",
                ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="x", value=0.0),),
                claim_metrics={},
            )
            if self.patch
            else None
        )
        if self.root_ledger is not None and self.env is not None:
            # Charge real solver units against the root ledger each round.
            self.env.evaluate_forward(
                kw["base_state"],
                self.root_ledger,
                agent_id="fake",
                branch_id="global",
                role="worker",
            )
        return BranchProposalResult(
            branch_id=branch.branch_id,
            agent_id="fake",
            patch=patch,
            cand_hash=None,
            usd_spent=0.0,
            exploration_su_spent=0.0,
            simulated_latency_s=0.0,
            exhausted=False,
        )

    def commit(self, **kw: Any) -> tuple[dict[str, Any], bool]:
        self.rounds += 1
        out = {p.branch_id: (self.accept, None, 0.0, self.rel_gain) for p, _ in kw["proposals"]}
        return out, False


def _run_scripted(
    monkeypatch: pytest.MonkeyPatch,
    script: _RoundScript,
    cap: BudgetCap,
    ledger: BudgetLedger,
    env: NetFlowEnv,
    max_steps: int = 40,
) -> Any:
    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", script.worker)
    monkeypatch.setattr(mas_guided_mod, "commit_branch_proposals_deterministically", script.commit)
    llm = MockLLMClient(seed=_SEED, pricing=_pricing())
    return MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env, llm, ledger, _config(cap, max_steps)
    )


def test_mas_guided_continues_past_ten_rounds_while_budget_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    script = _RoundScript()
    res = _run_scripted(monkeypatch, script, cap, _ledger(cap), env)
    assert script.rounds > 10
    assert script.rounds == 40  # only the max_steps backstop stops it
    assert res.status == "COMPLETED"


def test_mas_guided_backstop_never_exceeds_max_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    script = _RoundScript()
    _run_scripted(monkeypatch, script, cap, _ledger(cap), env, max_steps=13)
    assert script.rounds == 13


def test_mas_guided_stops_on_budget_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=30.0)
    env = NetFlowEnv(seed=_SEED)
    ledger = _ledger(cap)
    script = _RoundScript(root_ledger=ledger, env=env)
    res = _run_scripted(monkeypatch, script, cap, ledger, env)
    assert res.status == "BUDGET_EXHAUSTED"
    assert 1 <= script.rounds < 40
    assert not res.budget_snapshot.overdraft_detected
    assert res.budget_snapshot.spent_solver_units <= cap.max_solver_units


def test_mas_guided_stops_when_all_branches_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    # Zero invariant severity + zero gain lets every branch PLATEAU (spec 4.3).
    monkeypatch.setattr(
        env,
        "branch_invariant_severity",
        lambda *_a, **_k: {b.branch_id: 0.0 for b in env.branches()},
    )
    script = _RoundScript(accept=True, patch=True, rel_gain=0.0)
    res = _run_scripted(monkeypatch, script, cap, _ledger(cap), env)
    assert 1 <= script.rounds < 40
    assert res.status == "COMPLETED"


def test_mas_guided_stops_on_round_with_no_accepted_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    script = _RoundScript(accept=False, patch=False)
    res = _run_scripted(monkeypatch, script, cap, _ledger(cap), env)
    assert script.rounds == 2
    assert res.status == "COMPLETED"


def test_mas_guided_stops_when_gate_rejects_every_patch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    script = _RoundScript(accept=False, patch=True)
    _run_scripted(monkeypatch, script, cap, _ledger(cap), env)
    assert script.rounds == 2


# ------------------------------------------------------ (ii)/(iii) tool gate


class _ScriptedClient(LLMClient):
    """Replays a fixed list of tool calls and records the schemas offered each turn."""

    def __init__(self, script: list[tuple[str, dict[str, Any]]]) -> None:
        super().__init__()
        self._script = script
        self._i = 0
        self.offered: list[set[str]] = []

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        self.offered.append({s.name for s in request.tool_schemas})
        self._dispatch_count += 1
        calls: tuple[ToolCall, ...] = ()
        if self._i < len(self._script):
            name, args = self._script[self._i]
            calls = (ToolCall(call_id=f"c{self._i}", name=name, arguments=args),)
        self._i += 1
        return LLMResponse(
            call_id=f"r{self._i}",
            model_id=request.model_id,
            content="ok",
            tool_calls=calls,
            thinking_text="",
            usage=TokenUsage(input_tokens_uncached=200, input_tokens_cached=0, output_tokens=20),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
        )


def _worker_setup() -> tuple[NetFlowEnv, Any, dict[str, float], str]:
    env = NetFlowEnv(seed=_SEED)
    state = env.initial_state()
    big = BudgetCap(max_usd=5.0, max_solver_units=500.0)
    report = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=_SEED).compute(
        env, state, _ledger(big), agent_id="s", branch_id="global"
    )
    for branch in env.branches():
        keys = sorted(
            k
            for k in branch_qualified_keys(branch)
            if k.startswith(("params.", "controls.")) and k in _qualified(report.param_gradients)
        )
        if keys:
            return env, branch, _qualified(report.param_gradients), keys[0]
    raise AssertionError("no branch with a continuous gradient key")


def _qualified(grads: dict[str, float]) -> dict[str, float]:
    return dict(grads)


def _run_worker(
    env: NetFlowEnv,
    branch: Any,
    llm: _ScriptedClient,
    grad: dict[str, float] | None,
) -> tuple[BranchProposalResult, BudgetLedger]:
    cap = BudgetCap(max_usd=1.0, max_solver_units=50.0)
    ledger = _ledger(cap)
    state = env.initial_state()
    res = run_typed_worker_branch(
        env=env,
        llm=llm,
        branch_ledger=ledger,
        branch=branch,
        base_commit="c0",
        base_state=state,
        round_idx=0,
        config=_config(cap),
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=grad,
    )
    return res, ledger


def _patch_args(env: NetFlowEnv, key: str) -> dict[str, Any]:
    section, name = key.split(".", 1)
    cur = getattr(env.initial_state(), section)[name]
    return {"updates": {key: float(cur) + 0.01}}


def test_gradient_in_context_hides_sensitivity_tools_and_proposes_without_calling_them() -> None:
    env, branch, grad, key = _worker_setup()
    base_counts = dict(env.call_counts)
    llm = _ScriptedClient([("propose_patch", _patch_args(env, key))])
    res, ledger = _run_worker(env, branch, llm, grad)

    assert res.patch is not None
    assert llm.offered, "worker never called the LLM"
    for offered in llm.offered:
        assert "propose_patch" in offered
        assert "run_forward" not in offered
        assert "run_coarse" not in offered
    assert env.call_counts == base_counts
    assert ledger.snapshot().spent_solver_units == 0.0


def test_gradient_in_context_refuses_attempted_sensitivity_calls_unbilled() -> None:
    env, branch, grad, key = _worker_setup()
    base_counts = dict(env.call_counts)
    llm = _ScriptedClient(
        [("run_forward", {}), ("run_coarse", {}), ("propose_patch", _patch_args(env, key))]
    )
    res, ledger = _run_worker(env, branch, llm, grad)

    assert env.call_counts == base_counts
    assert ledger.snapshot().spent_solver_units == 0.0
    assert all(e.role != "solver" or e.solver_units == 0.0 for e in ledger.entries())
    assert res.exploration_su_spent == 0.0


def test_no_gradient_in_context_keeps_run_forward_and_run_coarse() -> None:
    env, branch, _, key = _worker_setup()
    llm = _ScriptedClient([("run_forward", {}), ("propose_patch", _patch_args(env, key))])
    base = dict(env.call_counts)
    res, ledger = _run_worker(env, branch, llm, None)

    assert {"run_forward", "run_coarse", "propose_patch"} <= llm.offered[0]
    assert env.call_counts["forward"] == base["forward"] + 1
    assert ledger.snapshot().spent_solver_units > 0.0
    assert res.exploration_su_spent > 0.0


def test_no_gradient_worker_can_execute_run_coarse() -> None:
    env, branch, _, _ = _worker_setup()
    llm = _ScriptedClient([("run_coarse", {})])
    base = dict(env.call_counts)
    _run_worker(env, branch, llm, None)
    assert env.call_counts["coarse"] > base["coarse"]


# ------------------------------------------------- status reconciliation (Part A)


def test_mas_guided_t2_tiny_cap_ends_budget_exhausted() -> None:
    cap = BudgetCap(max_usd=0.02, max_solver_units=4.0)
    env = NetFlowEnv(seed=_SEED, exact_adjoint_enabled=False)
    ledger = _ledger(cap)
    llm = MockLLMClient(seed=_SEED, pricing=_pricing())
    res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX).run(
        env, llm, ledger, _config(cap)
    )
    assert res.status == "BUDGET_EXHAUSTED"
    assert not res.budget_snapshot.overdraft_detected


def test_mas_guided_plateau_with_healthy_budget_ends_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    monkeypatch.setattr(
        env,
        "branch_invariant_severity",
        lambda *_a, **_k: {b.branch_id: 0.0 for b in env.branches()},
    )
    script = _RoundScript(accept=True, patch=True, rel_gain=0.0)
    res = _run_scripted(monkeypatch, script, cap, _ledger(cap), env)
    snap = res.budget_snapshot
    assert snap.remaining_usd > 0.0
    assert snap.remaining_solver_units >= 1.25 * 100
    assert res.status == "COMPLETED"


# ------------------------------------ covered 2-round no-progress stop (final)


def test_mas_guided_t2_seed_104_medium_survives_round_0_and_passes_invariants(
    tmp_path: Path,
) -> None:
    cap = get_budget_cap("netflow", BudgetTier.MEDIUM)
    env = NetFlowEnv(seed=104, exact_adjoint_enabled=False)
    run_dir = tmp_path / "t2_s104_med"
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(
        cap=cap,
        pricing=_pricing(),
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        ledger_path=run_dir / "ledger.jsonl",
    )
    llm = MockLLMClient(seed=104, pricing=_pricing())
    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T2,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=40,
        run_dir=run_dir,
    )
    res = MASGuidedArm(
        sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX,
        tier2_method=Tier2Method.COARSE_FD,
    ).run(env, llm, ledger, cfg)

    audit_records = [
        json.loads(line)
        for line in (run_dir / "gate_audit.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    commit_records = [
        json.loads(line)
        for line in (run_dir / "commits.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    r0_records = [rec for rec in audit_records if "-r0-" in str(rec.get("patch_id", ""))]
    assert r0_records, "expected round-0 gate audit entries"
    # Damped coarse Newton + Round-0 severity detection now repairs unit_scale_s3 on Round 0.
    assert any(rec["accepted"] is True for rec in r0_records)
    assert len(audit_records) > len(r0_records), "run must survive past round 0"
    assert any(rec["accepted"] is True for rec in audit_records)
    assert len(commit_records) >= 2
    assert res.oracle_score.invariants_passed is True
    assert res.invariant_violations == 0
    assert res.corrupted_commits == 0
    assert not res.budget_snapshot.overdraft_detected


def test_mas_guided_stall_after_all_branches_funded_and_two_no_accept_rounds_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)
    env = NetFlowEnv(seed=_SEED)
    all_bids = {b.branch_id for b in env.branches()}
    funded_seen: set[str] = set()
    script = _RoundScript(accept=True, patch=True, rel_gain=0.5)

    def _worker(**kw: Any) -> BranchProposalResult:
        funded_seen.add(kw["branch"].branch_id)
        return script.worker(**kw)

    def _commit(**kw: Any) -> tuple[dict[str, Any], bool]:
        # Round 0 accepts (counter resets to 0); rounds 1 and 2 accept nothing.
        accepted = script.rounds == 0
        script.rounds += 1
        out = {p.branch_id: (accepted, None, 0.0, 0.5) for p, _ in kw["proposals"]}
        return out, False

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _worker)
    monkeypatch.setattr(mas_guided_mod, "commit_branch_proposals_deterministically", _commit)
    llm = MockLLMClient(seed=_SEED, pricing=_pricing())
    res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env, llm, _ledger(cap), _config(cap)
    )

    assert funded_seen == all_bids
    assert script.rounds == 3
    assert res.budget_snapshot.remaining_usd > 0.0
    assert res.budget_snapshot.remaining_solver_units >= MERGE_GATE_RESERVE_SU
    assert res.status == "COMPLETED"


def test_mas_guided_waits_for_unfunded_active_branch_and_covers_unfunded_terminal_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=100.0, max_solver_units=10_000.0)

    # Sub-case A: one active branch is withheld from grants during rounds 0 and 1,
    # then funded in round 2. Even though rounds 0 and 1 accept nothing, the run
    # must NOT stop after round 1 until that active branch has been funded.
    env_a = NetFlowEnv(seed=_SEED)
    held_branch = env_a.branches()[-1].branch_id
    orig_allocate = CreditScheduler.allocate_round

    def _withholding_allocate(
        self: CreditScheduler,
        round_index: int,
        snapshot: Any,
        **kw: Any,
    ) -> RoundAllocation:
        alloc = orig_allocate(self, round_index, snapshot, **kw)
        if round_index < 2:
            kept = tuple(g for g in alloc.grants if g.branch_id != held_branch)
            return RoundAllocation(
                round_index=alloc.round_index,
                grants=kept,
                terminated_branches=alloc.terminated_branches,
                total_usd_granted=sum(g.max_usd for g in kept),
                total_solver_units_granted=sum(g.max_solver_units for g in kept),
            )
        return alloc

    monkeypatch.setattr(CreditScheduler, "allocate_round", _withholding_allocate)
    script_a = _RoundScript(accept=False, patch=True)
    res_a = _run_scripted(monkeypatch, script_a, cap, _ledger(cap), env_a)
    assert script_a.rounds == 3
    assert res_a.status == "COMPLETED"

    # Sub-case B: one branch transitions directly to CONVERGED unfunded on round 0
    # (zero normalized sensitivity and zero invariant severity). The unfunded
    # terminal branch counts as covered so 2 straight no-accept rounds stop cleanly
    # without deadlocking to max_steps.
    monkeypatch.setattr(CreditScheduler, "allocate_round", orig_allocate)
    env_b = NetFlowEnv(seed=_SEED)
    terminal_bid = env_b.branches()[-1].branch_id
    orig_compute = SensitivityEngine.compute

    def _zero_one_branch_sens(
        self: SensitivityEngine,
        env_arg: Any,
        state: Any,
        ledger_arg: Any,
        **kw: Any,
    ) -> SensitivityReport:
        rep = orig_compute(self, env_arg, state, ledger_arg, **kw)
        norms = dict(rep.branch_norms)
        weights = dict(rep.branch_normalized_weights)
        norms[terminal_bid] = 0.0
        weights[terminal_bid] = 0.0
        return SensitivityReport(
            tier=rep.tier,
            method=rep.method,
            branch_norms=norms,
            branch_normalized_weights=weights,
            param_gradients=rep.param_gradients,
            solver_units_spent=rep.solver_units_spent,
            n_evaluations=rep.n_evaluations,
        )

    orig_inv_sev = env_b.branch_invariant_severity
    monkeypatch.setattr(SensitivityEngine, "compute", _zero_one_branch_sens)
    monkeypatch.setattr(
        env_b,
        "branch_invariant_severity",
        lambda st, fwd: {
            bid: (0.0 if bid == terminal_bid else val)
            for bid, val in orig_inv_sev(st, fwd).items()
        },
    )
    funded_b: set[str] = set()
    script_b = _RoundScript(accept=False, patch=True)

    def _worker_b(**kw: Any) -> BranchProposalResult:
        funded_b.add(kw["branch"].branch_id)
        return script_b.worker(**kw)

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _worker_b)
    monkeypatch.setattr(
        mas_guided_mod, "commit_branch_proposals_deterministically", script_b.commit
    )
    llm_b = MockLLMClient(seed=_SEED, pricing=_pricing())
    res_b = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env_b, llm_b, _ledger(cap), _config(cap)
    )
    assert terminal_bid not in funded_b
    assert script_b.rounds == 2
    assert res_b.status == "COMPLETED"
