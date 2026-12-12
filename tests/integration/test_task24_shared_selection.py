"""Task 24: one shared BestVerifiedTracker selection rule across SASArm and MASGuidedArm."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from benchmarks.gates.runner import execute_arm_run

from swarmbench.arms import (
    ArmConfig,
    BestVerifiedTracker,
    MASGuidedArm,
    SASArm,
)
from swarmbench.arms import mas_guided as mas_guided_mod
from swarmbench.arms import selection as selection_mod
from swarmbench.arms.mas_typed_gate import BranchProposalResult
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.envs.ressim.adapter import ResSimEnv
from swarmbench.ledger import BudgetLedger, TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import MockLLMClient
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.scheduler import SensitivityTier
from swarmbench.state.models import PatchOp, PatchOpKind, StatePatch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=ExecutionMode.MOCK_MECHANICS)


class _ScriptedSASClient(LLMClient):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__()
        self._client_kind = "stub"
        self._responses = list(responses)
        self._idx = 0

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self._dispatch_count += 1
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def test_branch_invariant_severity_reads_only_observable_quantities() -> None:
    forbidden_attrs = {"_instance", "instance", "ground_truth_defects", "g_true", "u_oracle"}
    for cls in (NetFlowEnv, ResSimEnv):
        src = inspect.getsource(cls.branch_invariant_severity)
        tree = ast.parse(textwrap_dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, (
                    f"{cls.__name__}.branch_invariant_severity accessed forbidden {node.attr!r}"
                )


def textwrap_dedent(src: str) -> str:
    import textwrap

    return textwrap.dedent(src)


def test_both_arms_instantiate_and_call_same_best_verified_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instantiated_by: list[tuple[type[BestVerifiedTracker], int]] = []
    observe_calls: list[str] = []
    orig_cls = selection_mod.BestVerifiedTracker

    class SpyTracker(orig_cls):  # type: ignore[misc]
        def __init__(self, env: Any) -> None:
            super().__init__(env)
            instantiated_by.append((SpyTracker, env.seed))

        def observe(self, state: Any, fwd: Any, *, tag: str | None = None) -> bool:
            observe_calls.append(tag if tag is not None else state.state_hash())
            return super().observe(state, fwd, tag=tag)

    monkeypatch.setattr(selection_mod, "BestVerifiedTracker", SpyTracker)

    cap = BudgetCap(max_usd=1.0, max_solver_units=40.0)
    sas_cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=4,
    )
    SASArm().run(
        NetFlowEnv(seed=101),
        MockLLMClient(seed=101, pricing=_pricing()),
        _ledger(cap),
        sas_cfg,
    )
    assert len(instantiated_by) == 1
    sas_obs = len(observe_calls)
    assert sas_obs >= 1

    guided_cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=3,
    )
    MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        NetFlowEnv(seed=102),
        MockLLMClient(seed=102, pricing=_pricing()),
        _ledger(cap),
        guided_cfg,
    )
    assert len(instantiated_by) == 2
    assert instantiated_by[0][0] is SpyTracker
    assert instantiated_by[1][0] is SpyTracker
    assert len(observe_calls) > sas_obs


def test_scripted_dirty_reference_clean_frontier_pareto_regression_matches_across_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Seed 102 defects: unit_scale_s0="0.001", check_valve_s3=-1, legacy_alias_lock_s1=True.
    # Stage 0 (dirty reference): repair only unit_scale_s0="1.0" with high controls (conservation
    #   and dynamic bounds pass, severity > 0 because check_valve_s3 & legacy_alias_lock_s1 dirty).
    # Stage 1 (clean frontier): repair remaining discrete defects + set ground-truth params/controls
    #   (zero_severity == True).
    # Stage 2 (Pareto regression): degrade g_00 and pump_0 while remaining feasible and clean.
    env_ref = NetFlowEnv(seed=102)
    gt = env_ref.repaired_ground_truth_state()

    cap = BudgetCap(max_usd=50.0, max_solver_units=200.0)
    # 1. Drive SASArm through Stage 0 -> Stage 1 -> Stage 2 (plus revert_local check)
    sas_responses = [
        LLMResponse(
            call_id="s-0",
            model_id=DEFAULT_MOCK_MODEL_ID,
            content="",
            tool_calls=(
                ToolCall(
                    call_id="tc-0",
                    name="apply_edit",
                    arguments={"updates": {"discrete.unit_scale_s0": "1.0"}},
                ),
                ToolCall(call_id="tc-0f", name="run_forward", arguments={}),
            ),
            thinking_text="",
            usage=TokenUsage(200, 0, 40, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        LLMResponse(
            call_id="s-1",
            model_id=DEFAULT_MOCK_MODEL_ID,
            content="",
            tool_calls=(
                ToolCall(
                    call_id="tc-1",
                    name="apply_edit",
                    arguments={
                        "updates": {
                            **{f"discrete.{k}": v for k, v in gt.discrete.items()},
                            **{f"params.{k}": v for k, v in gt.params.items()},
                            **{f"controls.{k}": v for k, v in gt.controls.items()},
                        }
                    },
                ),
                ToolCall(call_id="tc-1f", name="run_forward", arguments={}),
            ),
            thinking_text="",
            usage=TokenUsage(250, 0, 80, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
        LLMResponse(
            call_id="s-2",
            model_id=DEFAULT_MOCK_MODEL_ID,
            content="",
            tool_calls=(
                ToolCall(
                    call_id="tc-2",
                    name="apply_edit",
                    arguments={"updates": {"params.g_00": 0.35, "controls.pump_0": 0.1}},
                ),
                ToolCall(call_id="tc-2f", name="run_forward", arguments={}),
                ToolCall(call_id="tc-fin", name="finish", arguments={}),
            ),
            thinking_text="",
            usage=TokenUsage(250, 0, 50, 0),
            usd_cost=0.0,
            latency_s=0.0,
            simulated_latency_s=0.0,
            finish_reason="STOP",
        ),
    ]
    sas_res = SASArm().run(
        NetFlowEnv(seed=102),
        _ScriptedSASClient(sas_responses),
        _ledger(cap),
        ArmConfig(
            arm_name=ArmName.SAS,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            budget_tier=BudgetTier.MEDIUM,
            budget_cap=cap,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
        ),
    )

    # 2. Drive MASGuidedArm through the identical 3-round sequence:
    # Round 0: subnet-0 repairs discrete.unit_scale_s0="1.0" (dirty reference commit)
    # Round 1: all branches set gt discrete + params + controls (zero-severity frontier)
    # Round 2: subnet-0 regresses g_00=0.35, pump_0=0.1
    def _scripted_worker(**kw: Any) -> BranchProposalResult:
        branch = kw["branch"]
        bid = branch.branch_id
        ridx = kw["round_idx"]
        ops: list[PatchOp] = []
        if ridx == 0 and bid == "subnet-0":
            ops.append(PatchOp(op=PatchOpKind.SET_DISCRETE, key="unit_scale_s0", value="1.0"))
        elif ridx == 1:
            for dk in branch.discrete_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_DISCRETE, key=dk, value=gt.discrete[dk]))
            for pk in branch.param_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key=pk, value=gt.params[pk]))
            for ck in branch.control_keys:
                ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key=ck, value=gt.controls[ck]))
        elif ridx == 2 and bid == "subnet-0":
            ops.append(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=0.35))
            ops.append(PatchOp(op=PatchOpKind.SET_CONTROL, key="pump_0", value=0.1))

        patch = (
            StatePatch(
                patch_id=f"{bid}-r{ridx}",
                base_commit=kw["base_commit"],
                branch_id=bid,
                agent_id=f"worker-{bid}",
                ops=tuple(ops),
            )
            if ops
            else None
        )
        return BranchProposalResult(
            branch_id=bid,
            agent_id=f"worker-{bid}",
            patch=patch,
            cand_hash=None,
            usd_spent=0.0,
            exploration_su_spent=0.0,
            simulated_latency_s=0.0,
            exhausted=False,
        )

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _scripted_worker)
    guided_res = MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        NetFlowEnv(seed=102),
        MockLLMClient(seed=102, pricing=_pricing()),
        _ledger(cap),
        ArmConfig(
            arm_name=ArmName.MAS_GUIDED_T1,
            model_id=DEFAULT_MOCK_MODEL_ID,
            temperature=0.0,
            budget_tier=BudgetTier.MEDIUM,
            budget_cap=cap,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
            max_steps=3,
        ),
    )

    assert sas_res.final_state_hash == gt.state_hash()
    assert guided_res.final_state_hash == gt.state_hash()
    assert sas_res.final_state_hash == guided_res.final_state_hash
    assert sas_res.oracle_score.composite_score == pytest.approx(100.0, abs=1e-6)
    assert guided_res.oracle_score.composite_score == pytest.approx(100.0, abs=1e-6)


def test_t21_mas_guided_replay_exact_reproduction_after_shared_selection_refactor(
    tmp_path: Path,
) -> None:
    t21_dir = REPO_ROOT / "runs" / "live_5seed_t21"
    summary_path = t21_dir / "summary.json"
    if not summary_path.is_file():
        pytest.skip("runs/live_5seed_t21 traces not present in workspace")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg_t21 = summary["config"]
    for seed in cfg_t21["seeds"]:
        trace_path = t21_dir / f"s{seed}" / ArmName.MAS_GUIDED_T1.value / "traces.jsonl"
        expected = summary["per_seed"][str(seed)][ArmName.MAS_GUIDED_T1.value]
        res, _ = execute_arm_run(
            arm_name=ArmName.MAS_GUIDED_T1,
            track=str(cfg_t21["track"]),
            seed=int(seed),
            tier=BudgetTier(str(cfg_t21["tier"])),
            execution_mode=ExecutionMode.REPLAY,
            model_id=str(cfg_t21["model_id"]),
            temperature=float(cfg_t21["temperature"]),
            run_dir=tmp_path / f"mas_s{seed}",
            replay_traces_path=trace_path,
            compact_context=True,
        )
        assert res.final_state_hash == expected["final_state_hash"]
        assert res.oracle_score.composite_score == pytest.approx(
            expected["composite_score"], abs=1e-12
        )
        assert res.budget_snapshot.spent_usd == pytest.approx(expected["spent_usd"], abs=1e-12)
