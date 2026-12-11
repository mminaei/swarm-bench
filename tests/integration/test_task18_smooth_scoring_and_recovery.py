"""Task 18: discrete staging, commit order, Gemini 3 minimal thinking, SAS verify & scoring."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from swarmbench.arms import ArmConfig, MASGuidedArm, SASArm
from swarmbench.arms import mas_guided as mas_guided_mod
from swarmbench.arms.mas_typed_gate import (
    BranchProposalResult,
    commit_branch_proposals_deterministically,
    proposal_commit_priority_bucket,
    run_typed_worker_branch,
)
from swarmbench.arms.tools import branch_qualified_keys, updates_dict_to_patch_ops
from swarmbench.config import (
    DEFAULT_MOCK_MODEL_ID,
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.envs.netflow.topology import NUM_SUBNETS
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError, TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm import LiveLLMClient, MockLLMClient
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest, LLMResponse, ToolCall
from swarmbench.llm.providers import _gemini_zero_thinking_config
from swarmbench.scheduler import SensitivityEngine, SensitivityTier
from swarmbench.state.models import ModelState, PatchOp, PatchOpKind, StatePatch
from swarmbench.state.store import TypedStateStore


def _pricing() -> PricingTable:
    return PricingTable.from_toml(DEFAULT_PRICING_PATH)


def _ledger(cap: BudgetCap, mode: ExecutionMode = ExecutionMode.MOCK_MECHANICS) -> BudgetLedger:
    return BudgetLedger(cap=cap, pricing=_pricing(), execution_mode=mode)


class _ScriptedClient(LLMClient):
    """Stub LLMClient that serves fixed LLMResponses (or raises BudgetExhaustedError)."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        super().__init__()
        self._client_kind = "stub"
        self._responses = list(responses)
        self._idx = 0

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        _ = prompt_tokens
        self._dispatch_count += 1
        item = self._responses[self._idx]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


def test_underscore_prefixed_keys_normalize_in_updates_dict_to_patch_ops() -> None:
    env = NetFlowEnv(seed=103)
    state = env.initial_state()
    b3 = next(b for b in env.branches() if b.branch_id == "subnet-3")
    allowed = branch_qualified_keys(b3)

    ops = updates_dict_to_patch_ops(
        state,
        {
            "discrete_unit_scale_s3": "1.0",
            "controls_pump_3": 0.25,
            "params_g_18": 1.25,
            "params_nonexistent": 9.9,
        },
        allowed_keys=allowed,
    )
    by_qk = {op.qualified_key(): op.value for op in ops}
    assert by_qk == {
        "discrete.unit_scale_s3": "1.0",
        "controls.pump_3": 0.25,
        "params.g_18": 1.25,
    }


def test_mixed_discrete_and_continuous_patch_stages_discrete_first_and_passes_gate() -> None:
    env = NetFlowEnv(seed=103)
    state = env.initial_state()
    b3 = next(b for b in env.branches() if b.branch_id == "subnet-3")
    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    grad = SensitivityEngine(tier=SensitivityTier.TIER_1_ADJOINT, seed=103).compute(
        env, state, _ledger(cap), agent_id="s", branch_id="global"
    ).param_gradients

    # Reproduce Task 17 s103 worker-subnet-3 mixed patch that previously crashed p_18=1.470
    mixed_updates = {
        "discrete.unit_scale_s3": "1.0",
        "discrete.check_valve_s3": 1,
        "discrete.heater_polarity_s3": 1,
        "discrete.legacy_alias_lock_s3": False,
        "controls.pump_3": 0.196849,
        "controls.valve_3": 0.1,
        "params.g_22": 0.05,
    }
    stub = _ScriptedClient(
        [
            LLMResponse(
                call_id="s103-r0-mixed",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="tc-mixed",
                        name="propose_patch",
                        arguments={
                            "updates": mixed_updates,
                            "claim_metrics": {"scalar_objective": 999.0},
                        },
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 80, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
                finish_reason="STOP",
            )
        ]
    )
    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
    )
    branch_ledger = _ledger(cap)
    prop = run_typed_worker_branch(
        env=env,
        llm=stub,
        branch_ledger=branch_ledger,
        branch=b3,
        base_commit="c0",
        base_state=state,
        round_idx=0,
        config=cfg,
        thread_messages=[],
        allow_adjoint_tool=False,
        injected_grad=dict(grad),
    )

    assert prop.patch is not None
    assert all(op.op == PatchOpKind.SET_DISCRETE for op in prop.patch.ops)
    assert prop.patch.claim_metrics == {}

    store = TypedStateStore(state, allow_disjoint_auto_merge=True)
    patch_for_store = StatePatch(
        patch_id=prop.patch.patch_id,
        base_commit=store.head().commit_id,
        branch_id=prop.patch.branch_id,
        agent_id=prop.patch.agent_id,
        ops=prop.patch.ops,
        claim_metrics={},
    )
    prop_store = BranchProposalResult(
        branch_id=prop.branch_id,
        agent_id=prop.agent_id,
        patch=patch_for_store,
        cand_hash=prop.cand_hash,
        usd_spent=prop.usd_spent,
        exploration_su_spent=prop.exploration_su_spent,
        simulated_latency_s=prop.simulated_latency_s,
        exhausted=prop.exhausted,
    )
    outcomes, exhausted = commit_branch_proposals_deterministically(
        env=env,
        store=store,
        audit_path=None,
        proposals=[(prop_store, branch_ledger)],
    )
    assert not exhausted
    assert outcomes["subnet-3"][0] is True
    assert env.score_final_oracle(store.head_state()).invariants_passed is True


def test_unit_scale_commits_ahead_of_other_discrete_repairs_in_same_round() -> None:
    env = NetFlowEnv(seed=104)
    head_state = env.initial_state()
    store = TypedStateStore(head_state, allow_disjoint_auto_merge=True)
    root_id = store.head().commit_id

    # Reproduce Task 17 s104 Round 0: subnet-2 fixes heater_polarity_s2=1 (higher priority)
    # while subnet-3 fixes unit_scale_s3="1.0" (lower priority).
    p_s2 = BranchProposalResult(
        branch_id="subnet-2",
        agent_id="worker-subnet-2",
        patch=StatePatch(
            patch_id="subnet-2-r0-s0",
            base_commit=root_id,
            branch_id="subnet-2",
            agent_id="worker-subnet-2",
            ops=(PatchOp(op=PatchOpKind.SET_DISCRETE, key="heater_polarity_s2", value=1),),
        ),
        cand_hash=None,
        usd_spent=0.0,
        exploration_su_spent=0.0,
        simulated_latency_s=0.0,
        exhausted=False,
    )
    p_s3 = BranchProposalResult(
        branch_id="subnet-3",
        agent_id="worker-subnet-3",
        patch=StatePatch(
            patch_id="subnet-3-r0-s0",
            base_commit=root_id,
            branch_id="subnet-3",
            agent_id="worker-subnet-3",
            ops=(PatchOp(op=PatchOpKind.SET_DISCRETE, key="unit_scale_s3", value="1.0"),),
        ),
        cand_hash=None,
        usd_spent=0.0,
        exploration_su_spent=0.0,
        simulated_latency_s=0.0,
        exhausted=False,
    )

    assert proposal_commit_priority_bucket(p_s3.patch, head_state) == 0
    assert proposal_commit_priority_bucket(p_s2.patch, head_state) == 1

    priority_scores = {"subnet-2": 5.0, "subnet-3": 1.0}
    ordered = sorted(
        [p_s2, p_s3],
        key=lambda p: (
            proposal_commit_priority_bucket(p.patch, head_state),
            -priority_scores[p.branch_id],
            p.branch_id,
        ),
    )
    assert [p.branch_id for p in ordered] == ["subnet-3", "subnet-2"]

    cap = BudgetCap(max_usd=5.0, max_solver_units=50.0)
    outcomes, exhausted = commit_branch_proposals_deterministically(
        env=env,
        store=store,
        audit_path=None,
        proposals=[(p, _ledger(cap)) for p in ordered],
    )
    assert not exhausted
    assert outcomes["subnet-3"][0] is True
    assert outcomes["subnet-2"][0] is True
    assert store.head_state().discrete["unit_scale_s3"] == "1.0"
    assert store.head_state().discrete["heater_polarity_s2"] == 1


def test_mas_guided_grants_retry_turn_after_first_gate_rejection_before_stall_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = BudgetCap(max_usd=1.0, max_solver_units=18.0)
    env = NetFlowEnv(seed=103)
    rounds_seen: list[list[str]] = []

    def _worker(**kw: Any) -> BranchProposalResult:
        branch = kw["branch"]
        patch = StatePatch(
            patch_id=f"{branch.branch_id}-r{kw['round_idx']}",
            base_commit=kw["base_commit"],
            branch_id=branch.branch_id,
            agent_id="fake",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key="g_00", value=1.0),),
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

    def _commit(**kw: Any) -> tuple[dict[str, Any], bool]:
        props = [p for p, _ in kw["proposals"]]
        rounds_seen.append([p.branch_id for p in props])
        fb = {"status": "GATE_REJECTED", "rejections": [{"code": "INVARIANT_PHYSICAL_BOUNDS"}]}
        out = {p.branch_id: (False, fb, 1.0, 0.0) for p in props}
        return out, False

    monkeypatch.setattr(mas_guided_mod, "run_typed_worker_branch", _worker)
    monkeypatch.setattr(mas_guided_mod, "commit_branch_proposals_deterministically", _commit)

    cfg = ArmConfig(
        arm_name=ArmName.MAS_GUIDED_T1,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=10,
    )
    MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT).run(
        env, MockLLMClient(seed=103, pricing=_pricing()), _ledger(cap), cfg
    )
    # Round 0 funds a 2-branch subset -> rejected with real feedback; Rounds 1-2 cover
    # remaining branches; run must continue past initial coverage to grant retry turns,
    # then still terminate via the stall stop before max_steps=10.
    assert 3 < len(rounds_seen) < 10
    for bid in ("subnet-0", "subnet-1", "subnet-2", "subnet-3"):
        assert sum(bid in rnd for rnd in rounds_seen) >= 2


def test_sas_runs_post_loop_forward_verification_after_usd_budget_exhausted() -> None:
    env = NetFlowEnv(seed=102)
    cap = BudgetCap(max_usd=5.0, max_solver_units=30.0)
    ledger = _ledger(cap)
    cfg = ArmConfig(
        arm_name=ArmName.SAS,
        model_id=DEFAULT_MOCK_MODEL_ID,
        temperature=0.0,
        budget_tier=BudgetTier.MEDIUM,
        budget_cap=cap,
        execution_mode=ExecutionMode.MOCK_MECHANICS,
        max_steps=10,
    )
    # Step 0: repair discrete defects; Step 1: verify via run_adjoint (locks score ~30.0);
    # Step 2: improve controls via apply_edit (unverified); Step 3: USD BudgetExhaustedError.
    stub = _ScriptedClient(
        [
            LLMResponse(
                call_id="sas-0",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="c0",
                        name="apply_edit",
                        arguments={
                            "updates": {
                                "discrete.unit_scale_s0": "1.0",
                                "discrete.check_valve_s3": 1,
                                "discrete.legacy_alias_lock_s1": False,
                            }
                        },
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 50, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            LLMResponse(
                call_id="sas-1",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(ToolCall(call_id="c1", name="run_adjoint", arguments={}),),
                thinking_text="",
                usage=TokenUsage(200, 0, 20, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            LLMResponse(
                call_id="sas-2",
                model_id=DEFAULT_MOCK_MODEL_ID,
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="c2",
                        name="apply_edit",
                        arguments={
                            "updates": {
                                "controls.pump_0": 1.2,
                                "controls.pump_1": 1.0,
                                "controls.valve_0": 0.9,
                                "controls.valve_1": 0.9,
                                "controls.valve_2": 0.9,
                                "controls.valve_3": 0.9,
                            }
                        },
                    ),
                ),
                thinking_text="",
                usage=TokenUsage(200, 0, 50, 0),
                usd_cost=0.0,
                latency_s=0.0,
                simulated_latency_s=0.0,
            ),
            BudgetExhaustedError(
                "usd",
                requested=0.06,
                available=0.04,
                cap=0.25,
                agent_id="sas",
                branch_id="main",
                role="sas",
            ),
        ]
    )

    res = SASArm().run(env, stub, ledger, cfg)
    assert res.status == "BUDGET_EXHAUSTED"
    assert res.oracle_score.invariants_passed is True
    # Post-loop run_forward verified step 2's control edit instead of rolling back to 30.0
    assert res.env_call_counts["forward"] == 1
    assert res.oracle_score.composite_score > 35.0
    assert res.final_state.controls["valve_0"] == pytest.approx(0.9)


def test_netflow_oracle_resists_conductance_inflation_saturation() -> None:
    env = NetFlowEnv(seed=101)
    init = env.initial_state()
    repaired_disc = dict(init.discrete)
    for s in range(NUM_SUBNETS):
        repaired_disc[f"unit_scale_s{s}"] = "1.0"
        repaired_disc[f"check_valve_s{s}"] = 1
        repaired_disc[f"legacy_alias_lock_s{s}"] = False
        repaired_disc[f"heater_polarity_s{s}"] = 1

    # Inflate all 32 pipe conductances g toward 5.0 while leaving controls u untouched at u_init.
    inflated_state = ModelState(
        env_name=init.env_name,
        seed=init.seed,
        params={k: 4.5 for k in init.params},
        controls=dict(init.controls),
        discrete=repaired_disc,
        required_keys=init.required_keys,
    )
    sc_inflated = env.score_final_oracle(inflated_state)
    assert sc_inflated.invariants_passed is True
    assert sc_inflated.optimization_score == pytest.approx(0.0, abs=1e-6)
    assert sc_inflated.calibration_score == pytest.approx(0.0, abs=1e-6)
    assert sc_inflated.composite_score == pytest.approx(30.0, abs=1e-6)

    # Repaired ground truth still scores 100.0
    sc_gt = env.score_final_oracle(env.repaired_ground_truth_state())
    assert sc_gt.invariants_passed is True
    assert sc_gt.composite_score == pytest.approx(100.0, abs=1e-6)


def test_gemini_zero_thinking_config_selects_generation_appropriate_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _gemini_zero_thinking_config("gemini-3.8-flash") == {"thinkingLevel": "low"}
    assert _gemini_zero_thinking_config("gemini-3.0-pro") == {"thinkingLevel": "low"}
    assert _gemini_zero_thinking_config("gemini-2.5-pro-preview-05-06") == {"thinkingBudget": 0}

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-dummy")
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "responseId": "gem-gen-check",
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 5},
            },
        )

    client = LiveLLMClient(
        pricing=_pricing(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    for model_id in ("gemini-2.5-pro-preview-05-06", "gemini-3.8-flash"):
        req = LLMRequest(
            model_id=model_id,
            temperature=0.0,
            system_prompt="Sys",
            tool_schemas=(),
            messages=(ChatMessage(role="user", content="Ping"),),
            max_output_tokens=256,
            max_thinking_tokens=0,
        )
        client.complete(req, _ledger(BudgetCap(1.0, 10.0), mode=ExecutionMode.LIVE_LLM_MEASURED))

    assert seen[0]["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert seen[1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert "thinkingBudget" not in seen[1]["generationConfig"]["thinkingConfig"]
