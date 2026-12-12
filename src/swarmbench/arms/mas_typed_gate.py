from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from swarmbench.arms import selection as arm_selection
from swarmbench.arms.base import (
    MERGE_GATE_RESERVE_SU,
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    StopReason,
    persist_arm_artifacts,
    summarize_ledger_shares,
)
from swarmbench.arms.context import maybe_compact_request
from swarmbench.arms.selection import is_verified_feasible
from swarmbench.arms.tools import (
    TOOL_SCHEMAS_TYPED_ALL,
    TOOL_SCHEMAS_TYPED_NO_ADJOINT,
    EnvToolBox,
    adjoint_to_compact_dict,
    branch_qualified_keys,
    forward_to_compact_dict,
    updates_dict_to_patch_ops,
)
from swarmbench.arms.turns import (
    GEMINI3_RECOVERY_THINKING_HEADROOM,
    NO_PROGRESS_PLATEAU_ROUNDS,
    BoundedLLMClient,
    LLMCallBackstopError,
    budget_exhausted_stop_reason,
    is_empty_or_truncated,
    recovery_request,
)
from swarmbench.config import ArmName, BudgetCap
from swarmbench.envs.base import EngineeringEnv, ForwardResult, SubproblemBranchSpec
from swarmbench.gates.merge_gate import MergeGate
from swarmbench.gates.protocols import ReplayEvalOutput, ReplayEvaluator
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest
from swarmbench.llm.tokenizer import tokenize_deterministic
from swarmbench.scheduler.sensitivity import SensitivityReport
from swarmbench.state.models import ModelState, PatchOpKind, StatePatch
from swarmbench.state.store import CommitOutcome, TypedStateStore

_ = GEMINI3_RECOVERY_THINKING_HEADROOM

_TYPED_WORKER_SYS_PROMPT = (
    "You own only your assigned branch keys over an MVCC store. Repair discrete faults "
    "(unit_scale='1.0', check_valve=1, heater_polarity=1, legacy_alias_lock=False), "
    "keep conservation (<1e-4), calibrate params.* via polyak_calibration_step, and "
    "optimize controls.* along +grad_operating_objective. Never invent claim_metrics."
)

_TYPED_GRADIENT_PRESENT_SUFFIX = (
    " You already have injected sensitivity in latest_adjoint (or directional_gradients) for your "
    "branch keys. Do NOT call run_forward, run_coarse, or finish. Emit propose_patch directly: "
    "for params.*, apply polyak_calibration_step (clamped to static_bounds) to minimize "
    "calibration_misfit; for controls.*, take a meaningful ascent step (~20%-25% of static_bounds "
    "span * normalized_control_gradient, clamped to static_bounds, halving step size if feedback "
    "reports INVARIANT_PHYSICAL_BOUNDS) to maximize operating_objective."
)

# Tools that only re-derive sensitivity the worker already holds (or terminate a
# funded branch turn without proposing a patch) when a gradient is in context.
# Conditioned on gradient presence, never on arm name.
_REDUNDANT_SENSITIVITY_TOOLS: frozenset[str] = frozenset({"run_forward", "run_coarse", "finish"})


def _has_gradient_in_context(
    last_adj: dict[str, Any] | None,
    last_coarse_grad: dict[str, float] | None,
) -> bool:
    """True when injected or freshly obtained sensitivity data is already in context."""
    if last_adj is not None:
        grad = last_adj.get("grad_scalar_objective")
        if isinstance(grad, dict) and len(grad) > 0:
            return True
    return last_coarse_grad is not None and len(last_coarse_grad) > 0


def proposal_commit_priority_bucket(patch: StatePatch | None, base_state: ModelState) -> int:
    """Order conservation-restoring discrete repairs (0) ahead of other discrete repairs (1)
    and continuous-only or no-op patches (2)."""
    if patch is None:
        return 2
    has_changed_discrete = False
    for op in patch.ops:
        if op.op == PatchOpKind.SET_DISCRETE and base_state.discrete.get(op.key) != op.value:
            has_changed_discrete = True
            if op.key.startswith("unit_scale") or op.key in {"minpv_enabled", "bhp_unit_mode"}:
                return 0
    return 1 if has_changed_discrete else 2


@dataclass(frozen=True, slots=True)
class BranchProposalResult:
    branch_id: str
    agent_id: str
    patch: StatePatch | None
    cand_hash: str | None
    usd_spent: float
    exploration_su_spent: float
    simulated_latency_s: float
    exhausted: bool
    compactions: int = 0


def _compact_feedback(outcome: CommitOutcome) -> dict[str, Any]:
    if outcome.status == "GATE_REJECTED" and outcome.gate_rejection is not None:
        return {
            "status": "GATE_REJECTED",
            "rejections": outcome.gate_rejection.get("rejections", []),
        }
    if outcome.conflict is not None:
        return {
            "status": outcome.status,
            "code": outcome.conflict.code,
            "conflicting_keys": list(outcome.conflict.conflicting_keys),
            "head_commit": outcome.conflict.head_commit,
        }
    return {"status": outcome.status}


def run_typed_worker_branch(
    *,
    env: EngineeringEnv,
    llm: LLMClient,
    branch_ledger: BudgetLedger,
    branch: SubproblemBranchSpec,
    base_commit: str,
    base_state: ModelState,
    round_idx: int,
    config: ArmConfig,
    thread_messages: list[ChatMessage],
    allow_adjoint_tool: bool,
    injected_grad: dict[str, float] | None = None,
    injected_report: SensitivityReport | None = None,
    feedback: dict[str, Any] | None = None,
) -> BranchProposalResult:
    """Execute one branch worker turn inside its scoped ledger, returning a typed StatePatch."""
    agent_id = f"worker-{branch.branch_id}"
    tool_schemas = TOOL_SCHEMAS_TYPED_ALL if allow_adjoint_tool else TOOL_SCHEMAS_TYPED_NO_ADJOINT
    toolbox = EnvToolBox(
        env,
        branch_ledger,
        agent_id=agent_id,
        branch_id=branch.branch_id,
        role="worker",
    )
    allowed_keys = branch_qualified_keys(branch)
    snap_before = branch_ledger.snapshot()
    sim_latency = 0.0
    exhausted = False

    local_state = base_state
    last_fwd: dict[str, Any] | None = None
    last_adj: dict[str, Any] | None = None
    last_coarse_grad: dict[str, float] | None = None
    last_coarse_guidance: dict[str, Any] | None = None
    last_coarse_hash: str | None = None

    grad_source = (
        injected_report.param_gradients
        if (injected_report is not None and injected_report.param_gradients)
        else injected_grad
    )
    if grad_source:
        branch_grad = {k: round(float(v), 6) for k, v in grad_source.items() if k in allowed_keys}
        if branch_grad:
            last_adj = {
                "state_hash": base_state.state_hash(),
                "grad_scalar_objective": branch_grad,
            }
            if injected_report is not None and (
                injected_report.polyak_calibration_step
                or injected_report.normalized_control_gradient
            ):
                if injected_report.calibration_misfit is not None:
                    last_adj["calibration_misfit"] = round(
                        float(injected_report.calibration_misfit), 6
                    )
                if injected_report.operating_objective is not None:
                    last_adj["operating_objective"] = round(
                        float(injected_report.operating_objective), 6
                    )
                last_adj["grad_calibration_misfit"] = {
                    k: round(float(v), 6)
                    for k, v in sorted(injected_report.grad_calibration_misfit.items())
                    if k in allowed_keys
                }
                last_adj["grad_operating_objective"] = {
                    k: round(float(v), 6)
                    for k, v in sorted(injected_report.grad_operating_objective.items())
                    if k in allowed_keys
                }
                last_adj["polyak_calibration_step"] = {
                    k: round(float(v), 6)
                    for k, v in sorted(injected_report.polyak_calibration_step.items())
                    if k in allowed_keys
                }
                last_adj["normalized_control_gradient"] = {
                    k: round(float(v), 6)
                    for k, v in sorted(injected_report.normalized_control_gradient.items())
                    if k in allowed_keys
                }

    proposed_patch: StatePatch | None = None
    cand_hash: str | None = None
    recovery_substep = False
    last_req: LLMRequest | None = None
    compactions = 0

    try:
        # Up to 2 substeps per round: acquire local sensitivity if missing (or recover
        # once from an empty/truncated substep 0), then propose typed patch.
        for substep in range(2):
            header_dict: dict[str, Any] = {
                "branch_id": branch.branch_id,
                "round": round_idx,
                "base_commit": base_commit,
                "feedback": feedback if substep == 0 else None,
            }
            if recovery_substep and last_req is not None:
                req = recovery_request(last_req, config.model_id)
                thread_messages.append(req.messages[-1])
            else:
                state_view = toolbox.read_state_payload(local_state, allowed_keys=allowed_keys)
                turn_payload: dict[str, Any] = {
                    **header_dict,
                    **state_view,
                }
                if last_fwd is not None:
                    turn_payload["latest_forward"] = last_fwd
                if last_adj is not None:
                    turn_payload["latest_adjoint"] = last_adj
                if last_coarse_grad is not None and last_coarse_hash is not None:
                    turn_payload["directional_gradients"] = last_coarse_grad
                    turn_payload["state_hash"] = last_coarse_hash
                    if last_coarse_guidance is not None:
                        turn_payload.update(last_coarse_guidance)

                user_msg = ChatMessage(
                    role="user",
                    content=json.dumps(turn_payload, sort_keys=True),
                )
                thread_messages.append(user_msg)

                # Gradient-gated tool access (Task 15): when sensitivity is already in
                # context, hide the redundant sensitivity tools for this turn and add a
                # direct propose_patch instruction. Workers without a gradient keep
                # the full unfiltered schema set.
                has_gradient = _has_gradient_in_context(last_adj, last_coarse_grad)
                turn_tool_schemas = (
                    tuple(s for s in tool_schemas if s.name not in _REDUNDANT_SENSITIVITY_TOOLS)
                    if has_gradient
                    else tool_schemas
                )
                turn_system_prompt = f"{_TYPED_WORKER_SYS_PROMPT}\nBranch={branch.branch_id}"
                if has_gradient:
                    turn_system_prompt += _TYPED_GRADIENT_PRESENT_SUFFIX

                req = LLMRequest(
                    model_id=config.model_id,
                    temperature=config.temperature,
                    system_prompt=turn_system_prompt,
                    tool_schemas=turn_tool_schemas,
                    messages=tuple(thread_messages),
                    max_output_tokens=config.max_output_tokens,
                    max_thinking_tokens=config.max_thinking_tokens,
                    agent_id=agent_id,
                    branch_id=branch.branch_id,
                    role="worker",
                    thread_id=f"branch-{branch.branch_id}",
                    is_coordination=False,
                )
            if config.compact_context:
                req, did_compact = maybe_compact_request(req, thread_messages)
                if did_compact:
                    compactions += 1
            last_req = req
            header_json = json.dumps(header_dict, sort_keys=True, separators=(",", ":"))
            header_toks = len(tokenize_deterministic(header_json))
            # Reserve approx upper bound of typed coord tokens; exact clamped post-call isn't needed
            # because worker only exchanges compact JSON headers & patches.
            resp = llm.complete(
                req,
                branch_ledger,
                coordination_subtokens=min(header_toks + 48, req.max_output_tokens + header_toks),
            )
            sim_latency += resp.simulated_latency_s

            if substep == 0 and is_empty_or_truncated(resp):
                recovery_substep = True
                continue

            thread_messages.append(
                ChatMessage(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                )
            )

            if not resp.tool_calls:
                break

            tc = resp.tool_calls[0]
            if tc.name == "propose_patch":
                upd = tc.arguments.get("updates")
                upd_arg = upd if isinstance(upd, (dict, str)) else {}
                ops = updates_dict_to_patch_ops(local_state, upd_arg, allowed_keys=allowed_keys)
                if ops:
                    has_discrete_change = any(
                        op.op == PatchOpKind.SET_DISCRETE
                        and local_state.discrete.get(op.key) != op.value
                        for op in ops
                    )
                    staged_discrete_only = False
                    if has_discrete_change and any(op.op != PatchOpKind.SET_DISCRETE for op in ops):
                        ops = tuple(op for op in ops if op.op == PatchOpKind.SET_DISCRETE)
                        upd_arg = {f"discrete.{op.key}": op.value for op in ops}
                        staged_discrete_only = True
                    raw_claims = tc.arguments.get("claim_metrics")
                    claims: dict[str, float] = {}
                    if not staged_discrete_only and isinstance(raw_claims, dict):
                        for ck, cv in raw_claims.items():
                            if isinstance(cv, (int, float)) and not isinstance(cv, bool):
                                claims[str(ck)] = float(cv)
                    patch = StatePatch(
                        patch_id=f"{branch.branch_id}-r{round_idx}-s{substep}",
                        base_commit=base_commit,
                        branch_id=branch.branch_id,
                        agent_id=agent_id,
                        ops=ops,
                        claim_metrics=claims,
                    )
                    proposed_patch = patch
                    new_state, _ = toolbox.apply_edit(
                        local_state, upd_arg, allowed_keys=allowed_keys
                    )
                    cand_hash = new_state.state_hash()
                    thread_messages.append(
                        ChatMessage(
                            role="tool",
                            name="propose_patch",
                            tool_call_id=tc.call_id,
                            content=json.dumps(
                                {"queued_patch_id": patch.patch_id, "num_ops": len(ops)},
                                sort_keys=True,
                            ),
                        )
                    )
                else:
                    thread_messages.append(
                        ChatMessage(
                            role="tool",
                            name="propose_patch",
                            tool_call_id=tc.call_id,
                            content=json.dumps(
                                {
                                    "queued_patch_id": None,
                                    "num_ops": 0,
                                    "error": (
                                        "No valid ops parsed; pass flat qualified keys in "
                                        f"allowed set {sorted(allowed_keys)}"
                                    ),
                                },
                                sort_keys=True,
                            ),
                        )
                    )
                    continue
                break

            if tc.name == "finish":
                thread_messages.append(
                    ChatMessage(
                        role="tool",
                        name="finish",
                        tool_call_id=tc.call_id,
                        content=json.dumps({"finished": True}),
                    )
                )
                break

            # Keep >= 1.0 SU inside branch_ledger reserved for MergeGate verification
            rem_su = branch_ledger.snapshot().remaining_solver_units
            tool_out: dict[str, Any]
            if tc.name == "read_state":
                tool_out = toolbox.read_state_payload(local_state, allowed_keys=allowed_keys)
            elif tc.name == "run_adjoint":
                if rem_su < 2.5:
                    tool_out = {"skipped": "reserved_for_merge_gate"}
                    thread_messages.append(
                        ChatMessage(
                            role="tool",
                            name="run_adjoint",
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_out, sort_keys=True),
                        )
                    )
                    break
                adj = toolbox.run_adjoint(local_state)
                sim_latency += adj.wall_time_s
                last_fwd = forward_to_compact_dict(adj.forward)
                last_adj = adjoint_to_compact_dict(
                    adj, static_bounds=env.static_bounds(), state=local_state
                )
                tool_out = {"latest_adjoint": last_adj, "latest_forward": last_fwd}
            elif tc.name == "run_coarse":
                if _has_gradient_in_context(last_adj, last_coarse_grad):
                    # Gradient already in context: do not bill a redundant solve.
                    # Fall through to the tool message so the next substep can
                    # emit propose_patch directly from the injected gradient.
                    tool_out = {
                        "skipped": "gradient_already_available",
                        "instruction": (
                            "Sensitivity already in latest_adjoint/directional_gradients; "
                            "emit propose_patch directly, do not call run_forward/run_coarse."
                        ),
                    }
                elif rem_su < MERGE_GATE_RESERVE_SU:
                    tool_out = {"skipped": "reserved_for_merge_gate"}
                    thread_messages.append(
                        ChatMessage(
                            role="tool",
                            name="run_coarse",
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_out, sort_keys=True),
                        )
                    )
                    break
                else:
                    su_cap = max(0, int((rem_su - MERGE_GATE_RESERVE_SU) / 0.25))
                    raw_probes = tc.arguments.get("probe_keys")
                    if isinstance(raw_probes, list):
                        p_keys = [str(k) for k in raw_probes if str(k) in allowed_keys]
                        max_p = su_cap
                    else:
                        default_c = sorted(k for k in allowed_keys if k.startswith("controls."))[:2]
                        default_p = sorted(k for k in allowed_keys if k.startswith("params."))[:2]
                        p_keys = default_c + default_p
                        max_p = min(4, su_cap)
                    coarse, dgrad = toolbox.run_coarse(
                        local_state,
                        probe_keys=p_keys,
                        max_probes=max_p,
                    )
                    sim_latency += coarse.wall_time_s
                    last_coarse_grad = dgrad
                    last_coarse_guidance = toolbox.last_coarse_guidance
                    last_coarse_hash = coarse.state_hash
                    tool_out = {
                        "state_hash": coarse.state_hash,
                        "directional_gradients": dgrad,
                        **last_coarse_guidance,
                    }
            elif tc.name == "run_forward":
                if _has_gradient_in_context(last_adj, last_coarse_grad):
                    tool_out = {
                        "skipped": "gradient_already_available",
                        "instruction": (
                            "Sensitivity already in latest_adjoint/directional_gradients; "
                            "emit propose_patch directly, do not call run_forward/run_coarse."
                        ),
                    }
                elif rem_su < 2.0:
                    tool_out = {"skipped": "reserved_for_merge_gate"}
                    thread_messages.append(
                        ChatMessage(
                            role="tool",
                            name="run_forward",
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_out, sort_keys=True),
                        )
                    )
                    break
                else:
                    fwd = toolbox.run_forward(local_state)
                    sim_latency += fwd.wall_time_s
                    last_fwd = forward_to_compact_dict(fwd)
                    tool_out = {"latest_forward": last_fwd}
            else:
                tool_out = {"ok": True}

            thread_messages.append(
                ChatMessage(
                    role="tool",
                    name=tc.name,
                    tool_call_id=tc.call_id,
                    content=json.dumps(tool_out, sort_keys=True),
                )
            )
    except LLMCallBackstopError:
        pass
    except BudgetExhaustedError:
        exhausted = True

    snap_after = branch_ledger.snapshot()
    return BranchProposalResult(
        branch_id=branch.branch_id,
        agent_id=agent_id,
        patch=proposed_patch,
        cand_hash=cand_hash,
        usd_spent=max(0.0, snap_after.spent_usd - snap_before.spent_usd),
        exploration_su_spent=max(
            0.0, snap_after.spent_solver_units - snap_before.spent_solver_units
        ),
        simulated_latency_s=sim_latency,
        exhausted=exhausted,
        compactions=compactions,
    )


class _ForwardCachingEvaluator:
    """ReplayEvaluator adapter that records billed MergeGate ForwardResults by state_hash."""

    def __init__(self, env: EngineeringEnv, cache: dict[str, ForwardResult]) -> None:
        self._env = env
        self._cache = cache

    def static_bounds(self) -> dict[str, tuple[float, float]]:
        return self._env.static_bounds()

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        fwd = self._env.evaluate_forward(
            state,
            ledger,
            agent_id=agent_id,
            branch_id=branch_id,
            role=role,
        )
        self._cache[fwd.state_hash] = fwd
        return fwd.to_replay_eval()


def commit_branch_proposals_deterministically(
    *,
    env: EngineeringEnv,
    store: TypedStateStore,
    audit_path: Path | None,
    proposals: Sequence[tuple[BranchProposalResult, BudgetLedger]],
    allow_dirty_merge: bool = False,
    known_metrics: dict[str, dict[str, float]] | None = None,
    verified_clean_hashes: set[str] | None = None,
    known_forwards: dict[str, ForwardResult] | None = None,
    on_commit: Callable[[str, str, ModelState, ModelState, bool], float | None] | None = None,
) -> tuple[dict[str, tuple[bool, dict[str, Any] | None, float, float]], bool]:
    """Submit proposed patches deterministically in branch order through scoped MergeGates.
    Returns per-branch (accepted, feedback, gate_su_spent, rel_gain) plus any_exhausted flag.
    """
    _ = allow_dirty_merge
    outcomes: dict[str, tuple[bool, dict[str, Any] | None, float, float]] = {}
    any_exhausted = False
    clean_hashes: set[str] = (
        set(verified_clean_hashes) if verified_clean_hashes is not None else set()
    )
    head_eval_cache: dict[str, Any] = {}
    metrics_by_hash = known_metrics if known_metrics is not None else {}
    evaluator: ReplayEvaluator = (
        _ForwardCachingEvaluator(env, known_forwards) if known_forwards is not None else env
    )

    for prop, b_ledger in proposals:
        if prop.patch is None:
            outcomes[prop.branch_id] = (True, None, 0.0, 0.0)
            continue
        gate = MergeGate(evaluator, b_ledger, audit_path=audit_path)
        gate._clean_state_hashes.update(clean_hashes)
        gate._head_eval_cache.update(head_eval_cache)

        captured_decision: dict[str, float] = {}

        def _gate_wrapper(
            cand: ModelState,
            patch: StatePatch,
            base: ModelState,
            head: ModelState,
            is_auto: bool,
            *,
            _g: MergeGate = gate,
            _cap: dict[str, float] = captured_decision,
        ) -> Any:
            dec = _g.verify(cand, patch, base, head, is_auto)
            _cap.update(dec.verified_metrics)
            return dec

        su_before = b_ledger.snapshot().spent_solver_units
        prev_head_state = store.head_state()
        prev_head_hash = prev_head_state.state_hash()
        is_disc_patch = proposal_commit_priority_bucket(prop.patch, prev_head_state) < 2
        outcome = store.commit(prop.patch, gate_fn=_gate_wrapper)
        gate_su = max(0.0, b_ledger.snapshot().spent_solver_units - su_before)

        clean_hashes.update(gate._clean_state_hashes)
        if verified_clean_hashes is not None:
            verified_clean_hashes.update(clean_hashes)
        head_eval_cache.update(gate._head_eval_cache)

        if outcome.status == "COMMITTED":
            rel_gain = 0.05
            if outcome.commit is not None:
                c_hash = outcome.commit.state_hash
                if captured_decision:
                    metrics_by_hash[c_hash] = dict(captured_decision)
                custom_gain: float | None = None
                if on_commit is not None:
                    custom_gain = on_commit(
                        prop.branch_id,
                        outcome.commit.commit_id,
                        prev_head_state,
                        store.head_state(),
                        is_disc_patch,
                    )
                if custom_gain is not None:
                    rel_gain = custom_gain
                else:
                    prev_m = metrics_by_hash.get(prev_head_hash)
                    curr_m = metrics_by_hash.get(c_hash)
                    if prev_m is not None and curr_m is not None:
                        old_j = float(prev_m.get("scalar_objective", 0.0))
                        new_j = float(curr_m.get("scalar_objective", old_j))
                        rel_j = (new_j - old_j) / max(abs(old_j), 1.0)
                        old_m = float(prev_m.get("calibration_misfit", 0.0))
                        new_m = float(curr_m.get("calibration_misfit", old_m))
                        rel_cal = ((old_m - new_m) / max(old_m, 0.02)) if old_m > 1e-9 else 0.0
                        old_o = float(prev_m.get("operating_objective", 0.0))
                        new_o = float(curr_m.get("operating_objective", old_o))
                        rel_opt = (new_o - old_o) / max(abs(old_o), 1.0)
                        if new_m <= max(old_m * 1.05, old_m + 1e-4):
                            rel_gain = max(rel_j, 0.25 * rel_cal, rel_opt)
                        else:
                            rel_gain = rel_j
            outcomes[prop.branch_id] = (True, None, gate_su, rel_gain)
        else:
            fb = _compact_feedback(outcome)
            if outcome.gate_rejection is not None and any(
                r.get("code") == "BUDGET_EXHAUSTED"
                for r in outcome.gate_rejection.get("rejections", [])
            ):
                any_exhausted = True
            outcomes[prop.branch_id] = (False, fb, gate_su, 0.0)

    return outcomes, any_exhausted


class MASTypedGateArm(ArmRunner):
    """Arm C: 4 parallel typed-diff workers + MVCC TypedStateStore + billed MergeGate."""

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult:
        t0 = time.perf_counter()
        sim_wall_time_s = 0.0
        commits_path = (config.run_dir / "commits.jsonl") if config.run_dir is not None else None
        audit_path = (config.run_dir / "gate_audit.jsonl") if config.run_dir is not None else None

        store = TypedStateStore(
            env.initial_state(),
            commits_path=commits_path,
            allow_disjoint_auto_merge=True,
        )
        branches = env.branches()
        thread_histories: dict[str, list[ChatMessage]] = {b.branch_id: [] for b in branches}
        feedback_by_branch: dict[str, dict[str, Any] | None] = {b.branch_id: None for b in branches}
        known_metrics: dict[str, dict[str, float]] = {}
        known_forwards: dict[str, ForwardResult] = {}
        verified_clean_hashes: set[str] = set()
        tracker = arm_selection.BestVerifiedTracker(env)
        bounded_llm = BoundedLLMClient(llm, max_calls=config.max_llm_calls)
        max_rounds: int | None = (
            max(1, config.max_steps // 4) if config.max_steps is not None else None
        )
        status: Literal["COMPLETED", "BUDGET_EXHAUSTED"] = "COMPLETED"
        stop_reason: StopReason = "backstop"
        compactions = 0
        consecutive_no_accept_rounds = 0
        round_idx = 0

        while True:
            if max_rounds is not None and round_idx >= max_rounds:
                stop_reason = "backstop"
                break
            rem = ledger.snapshot()
            if rem.remaining_usd <= 0.0 or rem.remaining_solver_units <= 0.0:
                status = "BUDGET_EXHAUSTED"
                stop_reason = "budget_spent"
                break
            if consecutive_no_accept_rounds >= NO_PROGRESS_PLATEAU_ROUNDS:
                stop_reason = "no_progress"
                break
            if (
                bounded_llm.backstop_hit
                or bounded_llm.remaining_calls <= 0
                or round_idx >= config.max_llm_calls
            ):
                stop_reason = "backstop"
                break

            n_w = max(1, len(branches))
            su_tranche_frac = 1.0 if rem.remaining_solver_units <= 8.0 else 0.45
            # Grant flat 1/n_w of remaining USD so pre-call worst-case output/thinking
            # reservations on 2-substep worker turns are not artificially refused while
            # root USD remains unused (unused reservation releases back on settle_llm).
            sub_cap = BudgetCap(
                max_usd=max(0.0, rem.remaining_usd / n_w),
                max_solver_units=max(0.0, (rem.remaining_solver_units * su_tranche_frac) / n_w),
            )
            if sub_cap.max_usd < 0.002 or sub_cap.max_solver_units < 1.0:
                if rem.remaining_usd / n_w >= 0.002 and rem.remaining_solver_units / n_w >= 1.0:
                    su_tranche_frac = 1.0
                    sub_cap = BudgetCap(
                        max_usd=rem.remaining_usd / n_w,
                        max_solver_units=rem.remaining_solver_units / n_w,
                    )
                else:
                    status = "BUDGET_EXHAUSTED"
                    stop_reason = budget_exhausted_stop_reason(rem)
                    break

            head_rec = store.head()
            head_state = store.head_state()
            branch_ledgers = {b.branch_id: ledger.scoped(sub_cap) for b in branches}

            with ThreadPoolExecutor(max_workers=n_w) as pool:
                futures = [
                    pool.submit(
                        run_typed_worker_branch,
                        env=env,
                        llm=bounded_llm,
                        branch_ledger=branch_ledgers[b.branch_id],
                        branch=b,
                        base_commit=head_rec.commit_id,
                        base_state=head_state,
                        round_idx=round_idx,
                        config=config,
                        thread_messages=thread_histories[b.branch_id],
                        allow_adjoint_tool=env.exact_adjoint_enabled,
                        injected_grad=None,
                        feedback=feedback_by_branch[b.branch_id],
                    )
                    for b in branches
                ]
                proposals = [fut.result() for fut in futures]

            if proposals:
                sim_wall_time_s += max(p.simulated_latency_s for p in proposals)
                compactions += sum(p.compactions for p in proposals)

            ordered_proposals = sorted(
                proposals,
                key=lambda p: (proposal_commit_priority_bucket(p.patch, head_state), p.branch_id),
            )
            paired = [(p, branch_ledgers[p.branch_id]) for p in ordered_proposals]

            def _on_typed_commit(
                _bid: str,
                commit_id: str,
                _prev_st: ModelState,
                new_st: ModelState,
                _is_disc: bool,
            ) -> float | None:
                fwd_new = known_forwards.get(new_st.state_hash())
                if fwd_new is not None and is_verified_feasible(env, new_st, fwd_new):
                    verified_clean_hashes.add(new_st.state_hash())
                    tracker.observe(new_st, fwd_new, tag=commit_id)
                return None

            commit_outcomes, gate_exhausted = commit_branch_proposals_deterministically(
                env=env,
                store=store,
                audit_path=audit_path,
                proposals=paired,
                known_metrics=known_metrics,
                verified_clean_hashes=verified_clean_hashes,
                known_forwards=known_forwards,
                on_commit=_on_typed_commit,
            )
            for bid, (_acc, fb, _su, _gain) in commit_outcomes.items():
                feedback_by_branch[bid] = fb

            round_had_commit = any(
                p.patch is not None
                and commit_outcomes.get(p.branch_id, (False, None, 0.0, 0.0))[0]
                for p in ordered_proposals
            )
            if round_had_commit:
                consecutive_no_accept_rounds = 0
            else:
                consecutive_no_accept_rounds += 1
                if gate_exhausted or any(p.exhausted for p in proposals):
                    status = "BUDGET_EXHAUSTED"
            round_idx += 1

            if status == "BUDGET_EXHAUSTED":
                stop_reason = budget_exhausted_stop_reason(ledger.snapshot())
                break
            if bounded_llm.backstop_hit:
                stop_reason = "backstop"
                break

        final_snap = ledger.snapshot()
        if (
            final_snap.remaining_usd <= 0.0
            or final_snap.remaining_solver_units < MERGE_GATE_RESERVE_SU
        ):
            status = "BUDGET_EXHAUSTED"
            if stop_reason not in ("budget_spent", "reservation_refused"):
                stop_reason = budget_exhausted_stop_reason(final_snap)

        best_commit_id = tracker.best_tag
        if best_commit_id is not None and best_commit_id != store.head().commit_id:
            store.revert(best_commit_id, agent_id="typed_gate")

        final_state = store.head_state()
        oracle_score = env.score_final_oracle(final_state)
        corrupted_commits = 0
        for rec in store.history("main")[1:]:
            st = store.get_state(rec.commit_id)
            if not env.score_final_oracle(st).invariants_passed:
                corrupted_commits += 1

        ledger.finalize_stop(ended_on_refusal=(stop_reason == "reservation_refused"))
        wall_time_s = time.perf_counter() - t0
        coord_share, cached_share, branch_su = summarize_ledger_shares(ledger)
        prov_path = persist_arm_artifacts(
            env,
            ledger,
            config,
            status=status,
            stop_reason=stop_reason,
            compactions=compactions,
        )
        return ArmRunResult(
            arm_name=ArmName.MAS_TYPED_GATE,
            track=env.name,
            seed=env.seed,
            budget_tier=config.budget_tier,
            execution_mode=config.execution_mode,
            model_id=config.model_id,
            status=status,
            stop_reason=stop_reason,
            final_state=final_state,
            final_state_hash=final_state.state_hash(),
            oracle_score=oracle_score,
            budget_snapshot=ledger.snapshot(),
            wall_time_s=wall_time_s,
            simulated_wall_time_s=sim_wall_time_s,
            coordination_token_share=coord_share,
            cached_input_token_share=cached_share,
            invariant_violations=0 if oracle_score.invariants_passed else 1,
            corrupted_commits=corrupted_commits,
            branch_solver_units=branch_su,
            initial_branch_sensitivities={},
            env_call_counts=env.call_counts,
            llm_dispatch_count=llm.dispatch_count,
            provenance_path=prov_path,
            compactions=compactions,
        )
