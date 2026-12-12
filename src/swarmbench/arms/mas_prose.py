from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from swarmbench.arms.base import (
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    StopReason,
    persist_arm_artifacts,
    summarize_ledger_shares,
)
from swarmbench.arms.tools import (
    EnvToolBox,
    adjoint_to_compact_dict,
    branch_qualified_keys,
    forward_to_compact_dict,
    tool_schemas_for_env,
)
from swarmbench.arms.turns import (
    NO_PROGRESS_PLATEAU_ROUNDS,
    BoundedLLMClient,
    LLMCallBackstopError,
    budget_exhausted_stop_reason,
    is_empty_or_truncated,
    recovery_request,
)
from swarmbench.config import ArmName, BudgetCap
from swarmbench.envs.base import EngineeringEnv, SubproblemBranchSpec
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest
from swarmbench.llm.tokenizer import tokenize_deterministic
from swarmbench.state.models import ModelState, PatchOp
from swarmbench.state.mutable import MutableWorkspace

_ORCH_SYS_PROMPT = (
    "You are the central orchestrator coordinating 4 domain specialists via English prose "
    "briefings over a shared workspace. Synthesize concise directives on suspected faults, "
    "conservation risks, and calibration priorities."
)

_JUDGE_SYS_PROMPT = (
    "You are an engineering peer reviewer judging whether a worker prose proposal and reported "
    "diagnostics should merge into the shared workspace. Return JSON: 'approved' and 'rationale'."
)

_WORKER_SYS_PROMPT = (
    "You are a subsystem specialist responsible for your assigned parameter/control branch. "
    "Inspect your slice, fix discrete anomalies (unit_scale='1.0', check_valve=1, "
    "heater_polarity=1, legacy_alias_lock=False), satisfy conservation (< 1e-4), "
    "calibrate params.* via polyak_calibration_step, and optimize controls.* along "
    "+grad_operating_objective. Summarize findings concisely."
)


@dataclass(frozen=True, slots=True)
class _WorkerProposal:
    branch_id: str
    agent_id: str
    ops: tuple[PatchOp, ...]
    prose_summary: str
    forward_summary: dict[str, Any] | None
    simulated_latency_s: float
    exhausted: bool


def _parse_judge_approval(content: str) -> bool:
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(content):
        brace = content.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(content, brace)
            if isinstance(obj, dict) and "approved" in obj:
                return bool(obj["approved"])
            idx = end
        except ValueError:
            idx = brace + 1
    low = content.lower()
    return '"approved": true' in low or '"approved":true' in low


class MASProseArm(ArmRunner):
    """Arm B: Naive multi-agent swarm baseline with prose handoffs, flat splits,
    shared MutableWorkspace (no MVCC), and billed LLM-as-judge acceptance.
    """

    def _run_worker_round(
        self,
        *,
        env: EngineeringEnv,
        llm: LLMClient,
        worker_ledger: BudgetLedger,
        base_state: ModelState,
        branch: SubproblemBranchSpec,
        round_idx: int,
        prose_brief: str,
        config: ArmConfig,
    ) -> _WorkerProposal:
        agent_id = f"worker-{branch.branch_id}"
        tool_schemas = tool_schemas_for_env(env, typed_patch=False)
        toolbox = EnvToolBox(
            env,
            worker_ledger,
            agent_id=agent_id,
            branch_id=branch.branch_id,
            role="worker",
        )
        allowed_keys = branch_qualified_keys(branch)
        local_state = base_state
        collected_ops: list[PatchOp] = []
        last_fwd: dict[str, Any] | None = None
        last_adj: dict[str, Any] | None = None
        last_coarse_grad: dict[str, float] | None = None
        last_coarse_hash: str | None = None
        worker_sim_latency = 0.0
        exhausted = False
        handoff_parts: list[str] = []
        round_messages: list[ChatMessage] = []

        brief_tokens = len(tokenize_deterministic(prose_brief))
        try:
            for _substep in range(3):
                if _substep == 0:
                    payload = toolbox.read_state_payload(local_state, allowed_keys=allowed_keys)
                    payload["handoff_brief"] = prose_brief
                    if last_fwd is not None:
                        payload["latest_forward"] = last_fwd
                    if last_adj is not None:
                        payload["latest_adjoint"] = last_adj
                    if last_coarse_grad is not None and last_coarse_hash is not None:
                        payload["directional_gradients"] = last_coarse_grad
                        payload["state_hash"] = last_coarse_hash
                    round_messages.append(
                        ChatMessage(role="user", content=json.dumps(payload, sort_keys=True))
                    )

                # Fresh round context (lower cross-round KV-cache reuse than continuous SAS)
                sys_p = f"{_WORKER_SYS_PROMPT}\nRound={round_idx} Branch={branch.branch_id}"
                req = LLMRequest(
                    model_id=config.model_id,
                    temperature=config.temperature,
                    system_prompt=sys_p,
                    tool_schemas=tool_schemas,
                    messages=tuple(round_messages),
                    max_output_tokens=config.max_output_tokens,
                    max_thinking_tokens=config.max_thinking_tokens,
                    agent_id=agent_id,
                    branch_id=branch.branch_id,
                    role="worker",
                    thread_id=f"prose-{branch.branch_id}-r{round_idx}",
                    is_coordination=False,
                )
                # Symmetric handoff coordination token charge on worker turn
                est_handoff = brief_tokens + 64
                resp = llm.complete(
                    req,
                    worker_ledger,
                    coordination_subtokens=min(est_handoff, req.max_output_tokens + brief_tokens),
                )
                worker_sim_latency += resp.simulated_latency_s
                if is_empty_or_truncated(resp):
                    rec_req = recovery_request(req, config.model_id)
                    round_messages.append(rec_req.messages[-1])
                    resp = llm.complete(
                        rec_req,
                        worker_ledger,
                        coordination_subtokens=min(
                            est_handoff, rec_req.max_output_tokens + brief_tokens
                        ),
                    )
                    worker_sim_latency += resp.simulated_latency_s
                    if is_empty_or_truncated(resp):
                        break
                if resp.content:
                    handoff_parts.append(resp.content)
                round_messages.append(
                    ChatMessage(
                        role="assistant",
                        content=resp.content,
                        tool_calls=resp.tool_calls,
                    )
                )

                if not resp.tool_calls:
                    break
                finished = False
                for tc in resp.tool_calls:
                    tool_out: dict[str, Any]
                    if tc.name == "read_state":
                        tool_out = toolbox.read_state_payload(
                            local_state, allowed_keys=allowed_keys
                        )
                    elif tc.name == "run_adjoint":
                        adj = toolbox.run_adjoint(local_state)
                        worker_sim_latency += adj.wall_time_s
                        last_fwd = forward_to_compact_dict(adj.forward)
                        last_adj = adjoint_to_compact_dict(
                            adj,
                            static_bounds=env.static_bounds(),
                            state=local_state,
                        )
                        tool_out = {"latest_adjoint": last_adj, "latest_forward": last_fwd}
                    elif tc.name == "run_coarse":
                        raw_probes = tc.arguments.get("probe_keys")
                        if isinstance(raw_probes, list):
                            p_keys = [str(k) for k in raw_probes if str(k) in allowed_keys]
                            coarse, dgrad = toolbox.run_coarse(local_state, probe_keys=p_keys)
                        else:
                            default_c = sorted(
                                k for k in allowed_keys if k.startswith("controls.")
                            )[:2]
                            default_p = sorted(
                                k for k in allowed_keys if k.startswith("params.")
                            )[:2]
                            p_keys = default_c + default_p
                            coarse, dgrad = toolbox.run_coarse(
                                local_state, probe_keys=p_keys, max_probes=4
                            )
                        worker_sim_latency += coarse.wall_time_s
                        last_coarse_grad = dgrad
                        last_coarse_hash = coarse.state_hash
                        tool_out = {
                            "state_hash": coarse.state_hash,
                            "directional_gradients": dgrad,
                            **toolbox.last_coarse_guidance,
                        }
                    elif tc.name == "run_forward":
                        fwd = toolbox.run_forward(local_state)
                        worker_sim_latency += fwd.wall_time_s
                        last_fwd = forward_to_compact_dict(fwd)
                        tool_out = {"latest_forward": last_fwd}
                    elif tc.name == "apply_edit":
                        upd = tc.arguments.get("updates")
                        upd_arg = upd if isinstance(upd, (dict, str)) else {}
                        local_state, ops = toolbox.apply_edit(
                            local_state, upd_arg, allowed_keys=allowed_keys
                        )
                        collected_ops.extend(ops)
                        tool_out = {
                            "applied_ops": len(ops),
                            **toolbox.read_state_payload(local_state, allowed_keys=allowed_keys),
                        }
                    elif tc.name == "finish":
                        finished = True
                        tool_out = {"finished": True}
                    else:
                        tool_out = {"ok": True}

                    round_messages.append(
                        ChatMessage(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_out, sort_keys=True),
                        )
                    )
                if finished:
                    break
        except LLMCallBackstopError:
            pass
        except BudgetExhaustedError:
            exhausted = True

        summary_text = (
            " ".join(handoff_parts)
            if handoff_parts
            else f"Branch {branch.branch_id} proposed {len(collected_ops)} updates."
        )
        return _WorkerProposal(
            branch_id=branch.branch_id,
            agent_id=agent_id,
            ops=tuple(collected_ops),
            prose_summary=summary_text,
            forward_summary=last_fwd,
            simulated_latency_s=worker_sim_latency,
            exhausted=exhausted,
        )

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult:
        t0 = time.perf_counter()
        sim_wall_time_s = 0.0
        workspace = MutableWorkspace(env.initial_state())
        branches = env.branches()
        bounded_llm = BoundedLLMClient(llm, max_calls=config.max_llm_calls)
        max_rounds: int | None = (
            max(1, config.max_steps // 4) if config.max_steps is not None else None
        )
        status: Literal["COMPLETED", "BUDGET_EXHAUSTED"] = "COMPLETED"
        stop_reason: StopReason = "backstop"
        consecutive_no_write_rounds = 0
        round_idx = 0

        try:
            while True:
                if max_rounds is not None and round_idx >= max_rounds:
                    stop_reason = "backstop"
                    break
                rem_top = ledger.snapshot()
                if rem_top.remaining_usd <= 0.0 or rem_top.remaining_solver_units <= 0.0:
                    status = "BUDGET_EXHAUSTED"
                    stop_reason = "budget_spent"
                    break
                if consecutive_no_write_rounds >= NO_PROGRESS_PLATEAU_ROUNDS:
                    stop_reason = "no_progress"
                    break
                if (
                    bounded_llm.backstop_hit
                    or bounded_llm.remaining_calls <= 0
                    or round_idx >= config.max_llm_calls
                ):
                    stop_reason = "backstop"
                    break

                curr_state = workspace.read()
                orch_req = LLMRequest(
                    model_id=config.model_id,
                    temperature=config.temperature,
                    system_prompt=_ORCH_SYS_PROMPT,
                    tool_schemas=(),
                    messages=(
                        ChatMessage(
                            role="user",
                            content=json.dumps(
                                {
                                    "round": round_idx,
                                    "state_hash": curr_state.state_hash(),
                                    "branches": [b.branch_id for b in branches],
                                },
                                sort_keys=True,
                            ),
                        ),
                    ),
                    max_output_tokens=min(512, config.max_output_tokens),
                    max_thinking_tokens=min(256, config.max_thinking_tokens),
                    agent_id="orchestrator",
                    branch_id="main",
                    role="orchestrator",
                    thread_id=f"orch-r{round_idx}",
                    is_coordination=True,
                )
                orch_resp = bounded_llm.complete(orch_req, ledger)
                sim_wall_time_s += orch_resp.simulated_latency_s
                prose_brief = orch_resp.content

                rem = ledger.snapshot()
                n_w = max(1, len(branches))
                # Hold per-round headroom for billed LLM-as-judge calls so worker pool doesn't
                # starve the judge call before proposals can be reviewed.
                judge_reserve = min(rem.remaining_usd * 0.25, 0.04)
                worker_budget_usd = max(0.0, rem.remaining_usd - judge_reserve)
                sub_cap = BudgetCap(
                    max_usd=worker_budget_usd / n_w,
                    max_solver_units=max(0.0, rem.remaining_solver_units / n_w),
                )
                if sub_cap.max_usd <= 0.002 or sub_cap.max_solver_units < 0.25:
                    status = "BUDGET_EXHAUSTED"
                    stop_reason = budget_exhausted_stop_reason(rem)
                    break

                with ThreadPoolExecutor(max_workers=n_w) as pool:
                    futures = [
                        pool.submit(
                            self._run_worker_round,
                            env=env,
                            llm=bounded_llm,
                            worker_ledger=ledger.scoped(sub_cap),
                            base_state=curr_state,
                            branch=branch,
                            round_idx=round_idx,
                            prose_brief=f"{prose_brief} Focus on {branch.description}.",
                            config=config,
                        )
                        for branch in branches
                    ]
                    proposals = [fut.result() for fut in futures]

                if proposals:
                    sim_wall_time_s += max(p.simulated_latency_s for p in proposals)

                round_approved_writes = 0
                for prop in proposals:
                    if not prop.ops:
                        continue
                    judge_payload = {
                        "branch_id": prop.branch_id,
                        "agent_id": prop.agent_id,
                        "prose_summary": prop.prose_summary,
                        "num_ops": len(prop.ops),
                        "ops": [op.model_dump(mode="json") for op in prop.ops],
                        "reported_forward": prop.forward_summary,
                    }
                    judge_req = LLMRequest(
                        model_id=config.model_id,
                        temperature=config.temperature,
                        system_prompt=_JUDGE_SYS_PROMPT,
                        tool_schemas=(),
                        messages=(
                            ChatMessage(
                                role="user",
                                content=json.dumps(judge_payload, sort_keys=True),
                            ),
                        ),
                        max_output_tokens=min(384, config.max_output_tokens),
                        max_thinking_tokens=min(128, config.max_thinking_tokens),
                        agent_id="judge",
                        branch_id=prop.branch_id,
                        role="judge",
                        thread_id=f"judge-r{round_idx}-{prop.branch_id}",
                        is_coordination=True,
                    )
                    judge_resp = bounded_llm.complete(judge_req, ledger)
                    sim_wall_time_s += judge_resp.simulated_latency_s
                    if _parse_judge_approval(judge_resp.content):
                        workspace.write_ops_unguarded(prop.ops, agent_id=prop.agent_id)
                        round_approved_writes += 1

                if round_approved_writes > 0:
                    consecutive_no_write_rounds = 0
                else:
                    consecutive_no_write_rounds += 1
                    if any(p.exhausted for p in proposals):
                        status = "BUDGET_EXHAUSTED"
                round_idx += 1

                if status == "BUDGET_EXHAUSTED":
                    stop_reason = budget_exhausted_stop_reason(ledger.snapshot())
                    break
                if bounded_llm.backstop_hit:
                    stop_reason = "backstop"
                    break

        except LLMCallBackstopError:
            stop_reason = "backstop"
        except BudgetExhaustedError:
            status = "BUDGET_EXHAUSTED"
            stop_reason = budget_exhausted_stop_reason(ledger.snapshot())

        final_state = workspace.read()
        oracle_score = env.score_final_oracle(final_state)
        # Compute corrupted_commits strictly post-run (zero solver billing)
        corrupted_commits = 0
        for snap in workspace.snapshots()[1:]:
            snap_eval = env.score_final_oracle(snap)
            if not snap_eval.invariants_passed:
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
            compactions=0,
        )
        return ArmRunResult(
            arm_name=ArmName.MAS_PROSE,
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
            compactions=0,
        )
