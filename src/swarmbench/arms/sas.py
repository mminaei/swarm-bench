from __future__ import annotations

import json
import time
from typing import Literal

from swarmbench.arms.base import (
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    StopReason,
    persist_arm_artifacts,
    summarize_ledger_shares,
)
from swarmbench.arms.context import maybe_compact_request
from swarmbench.arms.tools import (
    EnvToolBox,
    adjoint_to_compact_dict,
    forward_to_compact_dict,
    tool_schemas_for_env,
)
from swarmbench.arms.turns import (
    BoundedLLMClient,
    LLMCallBackstopError,
    budget_exhausted_stop_reason,
    is_empty_or_truncated,
    recovery_request,
)
from swarmbench.config import CONSERVATION_RESIDUAL_TOL, ArmName
from swarmbench.envs.base import EngineeringEnv, ForwardResult
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage, LLMRequest
from swarmbench.state.models import ModelState

_SAS_CORE_INSTRUCTIONS = (
    "You are a senior scientific computing and physical systems engineer operating in a continuous "
    "single-agent engineering workspace. Your mission is to diagnose and repair every discrete "
    "modeling defect (units, check-valve orientation, polarity signs, pore-volume cutoffs, legacy "
    "locks, control modes), satisfy all physical conservation laws (mass balance residual < 1e-4, "
    "energy balance residual < 1e-4 when present, all-finite states, positive flow / no unphysical "
    "backflow, static parameter bounds strictly satisfied), minimize historical sensor calibration "
    "misfit, and maximize net operating objective within your fixed USD and solver-unit budget. "
    "Treat params.* and controls.* separately: params.* are physical model parameters that must be "
    "calibrated to minimize calibration_misfit using polyak_calibration_step (new_val = "
    "clamp(cur_val + polyak_calibration_step[k], lo, hi), or descend -grad_calibration_misfit; "
    "never inflate params.* along grad_scalar_objective), while controls.* are operating decision "
    "variables optimized to maximize operating_objective along +grad_operating_objective / "
    "normalized_control_gradient (taking ~20%-25% static_bounds span steps and backing off if "
    "dynamic bounds fail). Follow the disciplined workflow: (1) inspect initial state parameters, "
    "controls, and discrete settings; (2) check SI units and physical control modes against domain "
    "standards and issue apply_edit to repair any corrupted discrete flags immediately; (3) invoke "
    "run_adjoint when available or run_coarse directional finite-difference probes when exact "
    "adjoints are unavailable; (4) take physics-guided calibration (params.*) and operating "
    "(controls.*) steps inside static bounds; (5) verify with run_forward or run_adjoint before "
    "calling finish, and call revert_local whenever an exploratory step degrades feasibility or "
    "conservation."
)

# Structured checklist keeps SAS above min_cacheable_prefix_tokens (1024) for Turn 2+ cache hits
# without inflating Turn 1 cost under tight budgets.
_CHECKLIST_CLAUSES = "\n".join(
    f"Check {idx:02d}: Confirm every physical conductance, pressure, rate, unit scale, valve "
    "direction, heater polarity, minpv cutoff, conservation residual, and static bound stays valid."
    for idx in range(1, 15)
)

SAS_SYSTEM_PROMPT = f"{_SAS_CORE_INSTRUCTIONS}\n\n{_CHECKLIST_CLAUSES}"


def observable_progress_score(
    calibration_misfit: float,
    operating_objective: float,
    scalar_objective: float,
    *,
    ref_misfit: float,
    ref_operating: float,
) -> float:
    """Dimensionless observable calibration + operating progress relative to a reference state."""
    if ref_misfit > 1e-9:
        return ((ref_misfit - calibration_misfit) / ref_misfit) + 4.0 * (
            (operating_objective - ref_operating) / max(abs(ref_operating), 1.0)
        )
    return scalar_objective


def _is_verified_feasible(env: EngineeringEnv, state: ModelState, fwd: ForwardResult) -> bool:
    if not fwd.all_finite or not fwd.dynamic_bounds_ok:
        return False
    if fwd.mass_residual >= CONSERVATION_RESIDUAL_TOL:
        return False
    if fwd.energy_residual is not None and fwd.energy_residual >= CONSERVATION_RESIDUAL_TOL:
        return False
    for qk, (lo, hi) in env.static_bounds().items():
        section, key = qk.split(".", 1)
        val = state.params.get(key) if section == "params" else state.controls.get(key)
        if val is None or val < lo or val > hi:
            return False
    return True


class SASArm(ArmRunner):
    """Arm A: Fair Single-Agent ReAct Baseline with continuous KV-cache & full tool parity."""

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult:
        t0 = time.perf_counter()
        sim_wall_time_s = 0.0
        tool_schemas = tool_schemas_for_env(env, typed_patch=False)
        toolbox = EnvToolBox(
            env,
            ledger,
            agent_id="sas-agent",
            branch_id="main",
            role="sas",
        )

        current_state: ModelState = env.initial_state()
        best_verified_state: ModelState | None = None
        best_verified_progress: float = float("-inf")
        ref_misfit: float | None = None
        ref_operating: float = 0.0
        last_verified_hash: str | None = None
        corrupted_commits = 0

        def _record_verification(state: ModelState, fwd: ForwardResult) -> None:
            nonlocal best_verified_state, best_verified_progress
            nonlocal ref_misfit, ref_operating, last_verified_hash
            last_verified_hash = state.state_hash()
            if not _is_verified_feasible(env, state, fwd):
                return
            if ref_misfit is None:
                ref_misfit = fwd.calibration_misfit
                ref_operating = fwd.operating_objective
            progress = observable_progress_score(
                fwd.calibration_misfit,
                fwd.operating_objective,
                fwd.scalar_objective,
                ref_misfit=ref_misfit,
                ref_operating=ref_operating,
            )
            if best_verified_state is None or progress > best_verified_progress:
                best_verified_state = state
                best_verified_progress = progress

        init_payload = toolbox.read_state_payload(current_state)
        init_payload["objective_note"] = (
            "Repair discrete anomalies, satisfy conservation (< 1e-4), calibrate params.* to "
            "minimize calibration_misfit (polyak_calibration_step / -grad_calibration_misfit), "
            "and optimize controls.* to maximize operating_objective (+grad_operating_objective)."
        )
        messages: list[ChatMessage] = [
            ChatMessage(
                role="user",
                content=json.dumps(init_payload, sort_keys=True),
            )
        ]

        bounded_llm = BoundedLLMClient(llm, max_calls=config.max_llm_calls)
        status: Literal["COMPLETED", "BUDGET_EXHAUSTED"] = "COMPLETED"
        stop_reason: StopReason = "backstop"
        compactions = 0
        step_idx = 0
        try:
            while True:
                if config.max_steps is not None and step_idx >= config.max_steps:
                    stop_reason = "backstop"
                    break
                step_idx += 1
                req = LLMRequest(
                    model_id=config.model_id,
                    temperature=config.temperature,
                    system_prompt=SAS_SYSTEM_PROMPT,
                    tool_schemas=tool_schemas,
                    messages=tuple(messages),
                    max_output_tokens=config.max_output_tokens,
                    max_thinking_tokens=config.max_thinking_tokens,
                    agent_id="sas-agent",
                    branch_id="main",
                    role="sas",
                    thread_id="sas-main",
                    is_coordination=False,
                )
                if config.compact_context:
                    req, did_compact = maybe_compact_request(req, messages)
                    if did_compact:
                        compactions += 1
                resp = bounded_llm.complete(req, ledger)
                sim_wall_time_s += resp.simulated_latency_s

                if is_empty_or_truncated(resp):
                    rec_req = recovery_request(req, config.model_id)
                    messages.append(rec_req.messages[-1])
                    if config.compact_context:
                        rec_req, did_compact = maybe_compact_request(rec_req, messages)
                        if did_compact:
                            compactions += 1
                    resp = bounded_llm.complete(rec_req, ledger)
                    sim_wall_time_s += resp.simulated_latency_s
                    if is_empty_or_truncated(resp):
                        stop_reason = "no_progress"
                        break

                assistant_text = resp.content or (
                    ""
                    if resp.tool_calls
                    else json.dumps([tc.name for tc in resp.tool_calls], sort_keys=True)
                )
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=assistant_text,
                        tool_calls=resp.tool_calls,
                    )
                )

                if not resp.tool_calls:
                    if best_verified_state is not None and (
                        last_verified_hash == current_state.state_hash()
                    ):
                        stop_reason = "finish"
                        break
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=(
                                "Invoke your next tool "
                                "(apply_edit, run_adjoint, run_coarse, run_forward, or finish)."
                            ),
                        )
                    )
                    continue

                finished = False
                for tc in resp.tool_calls:
                    name = tc.name
                    args = tc.arguments
                    tool_out: dict[str, object]

                    if name == "read_state":
                        tool_out = toolbox.read_state_payload(current_state)
                    elif name == "run_forward":
                        fwd = toolbox.run_forward(current_state)
                        sim_wall_time_s += fwd.wall_time_s
                        _record_verification(current_state, fwd)
                        tool_out = {
                            "latest_forward": forward_to_compact_dict(fwd),
                            **toolbox.read_state_payload(current_state),
                        }
                    elif name == "run_adjoint":
                        adj = toolbox.run_adjoint(current_state)
                        sim_wall_time_s += adj.wall_time_s
                        _record_verification(current_state, adj.forward)
                        tool_out = {
                            "latest_adjoint": adjoint_to_compact_dict(
                                adj,
                                static_bounds=env.static_bounds(),
                                state=current_state,
                            ),
                            "latest_forward": forward_to_compact_dict(adj.forward),
                            **toolbox.read_state_payload(current_state),
                        }
                    elif name == "run_coarse":
                        raw_probes = args.get("probe_keys")
                        probe_keys = (
                            [str(k) for k in raw_probes]
                            if isinstance(raw_probes, list)
                            else sorted(
                                [f"params.{k}" for k in current_state.params]
                                + [f"controls.{k}" for k in current_state.controls]
                            )[:4]
                        )
                        coarse, dgrad = toolbox.run_coarse(current_state, probe_keys=probe_keys)
                        sim_wall_time_s += coarse.wall_time_s
                        tool_out = {
                            "state_hash": coarse.state_hash,
                            "coarse": {
                                "scalar_objective": round(coarse.scalar_objective, 6),
                                "calibration_misfit": round(coarse.calibration_misfit, 6),
                                "operating_objective": round(coarse.operating_objective, 6),
                            },
                            "directional_gradients": {
                                k: round(v, 6) for k, v in sorted(dgrad.items())
                            },
                            **toolbox.read_state_payload(current_state),
                        }
                    elif name == "apply_edit":
                        updates = args.get("updates")
                        upd_arg = updates if isinstance(updates, (dict, str)) else {}
                        cand, ops = toolbox.apply_edit(current_state, upd_arg)
                        current_state = cand
                        # If adjoint is disabled, verify continuous edits via run_forward
                        if (
                            not env.exact_adjoint_enabled
                            and ops
                            and any(op.op.value != "set_discrete" for op in ops)
                            and ledger.snapshot().remaining_solver_units >= 1.0
                        ):
                            fwd_check = toolbox.run_forward(current_state)
                            sim_wall_time_s += fwd_check.wall_time_s
                            _record_verification(current_state, fwd_check)
                            if not _is_verified_feasible(env, current_state, fwd_check) and (
                                best_verified_state is not None
                            ):
                                current_state = best_verified_state
                            tool_out = {
                                "applied_ops": len(ops),
                                "latest_forward": forward_to_compact_dict(fwd_check),
                                **toolbox.read_state_payload(current_state),
                            }
                        else:
                            tool_out = {
                                "applied_ops": len(ops),
                                **toolbox.read_state_payload(current_state),
                            }
                    elif name == "revert_local":
                        if best_verified_state is not None:
                            current_state = best_verified_state
                        tool_out = {
                            "reverted": True,
                            **toolbox.read_state_payload(current_state),
                        }
                    elif name == "finish":
                        finished = True
                        tool_out = {"finished": True}
                    else:
                        tool_out = {"error": f"Unknown tool: {name}"}

                    messages.append(
                        ChatMessage(
                            role="tool",
                            name=name,
                            tool_call_id=tc.call_id,
                            content=json.dumps(tool_out, sort_keys=True),
                        )
                    )
                if finished:
                    stop_reason = "finish"
                    break

        except LLMCallBackstopError:
            stop_reason = "backstop"
        except BudgetExhaustedError:
            status = "BUDGET_EXHAUSTED"
            stop_reason = budget_exhausted_stop_reason(ledger.snapshot())

        # Ensure final edited state has a verified fine check if solver budget allows,
        # even when the LLM loop stopped due to USD reservation exhaustion.
        if (
            last_verified_hash != current_state.state_hash()
            and ledger.snapshot().remaining_solver_units >= 1.0
        ):
            try:
                fwd_final = toolbox.run_forward(current_state)
                sim_wall_time_s += fwd_final.wall_time_s
                _record_verification(current_state, fwd_final)
            except BudgetExhaustedError:
                status = "BUDGET_EXHAUSTED"
                if stop_reason not in ("budget_spent", "reservation_refused"):
                    stop_reason = budget_exhausted_stop_reason(ledger.snapshot())

        final_state = best_verified_state if best_verified_state is not None else current_state
        oracle_score = env.score_final_oracle(final_state)
        if not oracle_score.invariants_passed:
            corrupted_commits = 1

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
            arm_name=config.arm_name if config.arm_name == ArmName.SAS else ArmName.SAS,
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
