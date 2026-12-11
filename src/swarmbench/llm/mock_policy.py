from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable
from swarmbench.ledger.provenance import sha256_canonical_json
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse, ToolCall
from swarmbench.llm.tokenizer import (
    longest_common_prefix_len,
    serialize_request_prefix_tokens,
    tokenize_deterministic,
)


@dataclass(frozen=True, slots=True)
class MockAgentCapability:
    """Shared stochastic capability profile applied identically to every caller."""

    defect_detection_prob: float = 0.85
    grad_step_noise_std: float = 0.12
    unguided_step_noise_std: float = 0.45
    context_clutter_penalty_per_10k: float = 0.08
    silent_slip_prob: float = 0.08
    judge_false_accept_prob: float = 0.35
    cache_hit_efficiency: float = 0.95
    tokens_per_second: float = 80.0


def _extract_json_dicts(text: str) -> list[dict[str, Any]]:
    """Extract JSON dict objects from message content (whole string or fenced/inline)."""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return [obj]
        except ValueError:
            pass
    found: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                found.append(obj)
            idx = end
        except ValueError:
            idx = brace + 1
    return found


def _derive_call_rng(seed: int, request: LLMRequest) -> random.Random:
    """Derive deterministic PRNG independent of agent_id, branch_id, or thread_id."""
    payload = {
        "seed": seed,
        "model_id": request.model_id,
        "temperature": request.temperature,
        "system_prompt": request.system_prompt,
        "tool_schemas": [
            {
                "name": t.name,
                "description": t.description,
                "parameters_json_schema": t.parameters_json_schema,
            }
            for t in request.tool_schemas
        ],
        "messages": [
            {
                "role": m.role,
                "name": m.name,
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            }
            for m in request.messages
        ],
        "role": request.role,
    }
    digest = hashlib.sha256(sha256_canonical_json(payload).encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _detect_domain_anomalies(
    discrete: dict[str, Any], allowed_keys: set[str] | None
) -> dict[str, Any]:
    """Identify clear SI schema / control / physical defects purely from discrete values."""
    repairs: dict[str, Any] = {}
    for key, val in sorted(discrete.items()):
        qkey = f"discrete.{key}"
        if allowed_keys is not None and qkey not in allowed_keys:
            continue
        if key.startswith("unit_scale_"):
            try:
                if abs(float(val) - 1.0) > 1e-6:
                    repairs[qkey] = "1.0"
            except (TypeError, ValueError):
                pass
        elif (
            (key.startswith("check_valve_") or key.startswith("heater_polarity_"))
            and isinstance(val, int)
            and val != 1
        ):
            repairs[qkey] = 1
        elif key.startswith("legacy_alias_lock_") and bool(val):
            repairs[qkey] = False
        elif key == "minpv_enabled" and not bool(val):
            repairs[qkey] = True
        elif key == "bhp_unit_mode" and str(val) != "SI_MPA":
            repairs[qkey] = "SI_MPA"
        elif key.startswith("producer_control_mode_") and str(val) != "BHP":
            repairs[qkey] = "BHP"
    return repairs


def _parse_engineering_context(request: LLMRequest) -> dict[str, Any]:
    """Extract state, bounds, allowed keys, and latest solver/gradient observations."""
    ctx: dict[str, Any] = {
        "state": None,
        "state_hash": None,
        "static_bounds": {},
        "allowed_keys": None,
        "latest_forward": None,
        "latest_adjoint": None,
        "adjoint_state_hash": None,
        "coarse_grad": None,
        "coarse_state_hash": None,
        "polyak_step": None,
        "norm_ctrl": None,
        "guidance_hash": None,
    }
    for msg in request.messages:
        for obj in _extract_json_dicts(msg.content):
            if "state" in obj and isinstance(obj["state"], dict):
                ctx["state"] = obj["state"]
                ctx["state_hash"] = obj.get("state_hash") or obj["state"].get("state_hash")
            elif {"params", "controls", "discrete"}.issubset(obj.keys()):
                ctx["state"] = obj
                ctx["state_hash"] = obj.get("state_hash")
            if isinstance(obj.get("static_bounds"), dict):
                ctx["static_bounds"].update(obj["static_bounds"])
            if isinstance(obj.get("allowed_keys"), list):
                ctx["allowed_keys"] = set(str(k) for k in obj["allowed_keys"])
            if isinstance(obj.get("latest_forward"), dict):
                ctx["latest_forward"] = obj["latest_forward"]
            elif (
                "scalar_objective" in obj
                and "calibration_misfit" in obj
                and "grad_scalar_objective" not in obj
            ):
                ctx["latest_forward"] = obj
            if isinstance(obj.get("grad_scalar_objective"), dict):
                ctx["latest_adjoint"] = obj["grad_scalar_objective"]
                ctx["adjoint_state_hash"] = obj.get("state_hash") or (
                    obj.get("forward", {}).get("state_hash")
                    if isinstance(obj.get("forward"), dict)
                    else None
                )
            elif isinstance(obj.get("latest_adjoint"), dict):
                adj = obj["latest_adjoint"]
                if isinstance(adj.get("grad_scalar_objective"), dict):
                    ctx["latest_adjoint"] = adj["grad_scalar_objective"]
                    ctx["adjoint_state_hash"] = adj.get("state_hash")
            if isinstance(obj.get("directional_gradients"), dict):
                ctx["coarse_grad"] = obj["directional_gradients"]
                ctx["coarse_state_hash"] = obj.get("state_hash")
            if isinstance(obj.get("polyak_calibration_step"), dict) and isinstance(
                obj.get("normalized_control_gradient"), dict
            ):
                ctx["polyak_step"] = obj["polyak_calibration_step"]
                ctx["norm_ctrl"] = obj["normalized_control_gradient"]
                ctx["guidance_hash"] = obj.get("state_hash")
            elif isinstance(obj.get("latest_adjoint"), dict):
                adj_rs = obj["latest_adjoint"]
                if isinstance(adj_rs.get("polyak_calibration_step"), dict) and isinstance(
                    adj_rs.get("normalized_control_gradient"), dict
                ):
                    ctx["polyak_step"] = adj_rs["polyak_calibration_step"]
                    ctx["norm_ctrl"] = adj_rs["normalized_control_gradient"]
                    ctx["guidance_hash"] = adj_rs.get("state_hash")
    return ctx


class MockLLMClient(LLMClient):
    """Deterministic, caller-agnostic mock LLM with exact LCP KV-cache prefix tracking."""

    def __init__(
        self,
        *,
        seed: int,
        pricing: PricingTable,
        capability: MockAgentCapability | None = None,
        trace_path: Path | None = None,
    ) -> None:
        super().__init__(trace_path=trace_path)
        self._client_kind = "mock"
        self._seed = seed
        self._pricing = pricing
        self._capability = capability if capability is not None else MockAgentCapability()
        self._cache_lock = threading.Lock()
        self._thread_last_tokens: dict[tuple[str, str], tuple[str, ...]] = {}

    def _compute_cache_split(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...], *, commit: bool
    ) -> tuple[int, int]:
        key = (request.agent_id, request.thread_id)
        min_prefix = self._pricing.get(request.model_id).min_cacheable_prefix_tokens
        with self._cache_lock:
            prev = self._thread_last_tokens.get(key, ())
            matched = longest_common_prefix_len(prev, prefix_tokens)
            if matched >= min_prefix:
                cached = int(matched * self._capability.cache_hit_efficiency)
                uncached = max(0, len(prefix_tokens) - cached)
            else:
                cached = 0
                uncached = len(prefix_tokens)
            if commit:
                self._thread_last_tokens[key] = prefix_tokens
        return (uncached, cached)

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        return self._compute_cache_split(request, prefix_tokens, commit=False)

    def _bounded_text(self, text: str, max_tokens: int) -> str:
        toks = tokenize_deterministic(text)
        if len(toks) <= max_tokens:
            return text
        return "".join(toks[:max_tokens])

    def _decide_orchestrator(
        self, request: LLMRequest, rng: random.Random
    ) -> tuple[str, str]:
        last_msg = request.messages[-1].content if request.messages else ""
        step_hint = hashlib.sha256(last_msg.encode("utf-8")).hexdigest()[:8]
        prose = (
            f"Coordination directive [{step_hint}]: Review current subsystem telemetry, "
            "verify SI units, check-valve orientation, pore-volume thresholds, and control bounds "
            "before adjusting continuous conductances or operating rates. "
            "Keep proposed edits focused on lowering misfit while raising net operating output. "
            + " ".join(
                f"Priority item {idx}: inspect residual sensitivity and verify consistency "
                "across coupled boundary nodes."
                for idx in range(1, 16)
            )
            + f" Confidence={0.60 + 0.35 * rng.random():.2f}."
        )
        think = (
            "Planning branch delegation: examine reported violations, align targets, "
            "and synthesize concise handoff guidance without overflowing budget."
        )
        return prose, think

    def _decide_judge(
        self, request: LLMRequest, rng: random.Random
    ) -> tuple[str, str]:
        text = request.messages[-1].content if request.messages else ""
        lowered = text.lower()
        obvious_fail = (
            '"dynamic_bounds_ok": false' in lowered
            or '"dynamic_bounds_ok":false' in lowered
            or '"all_finite": false' in lowered
            or '"all_finite":false' in lowered
            or '"invariants_passed": false' in lowered
            or '"invariants_passed":false' in lowered
            or "solver_divergence" in lowered
            or "nan" in lowered
        )
        subtle_flag = bool(
            re.search(
                r"0\.1|-\s*1|psi_mismatch|minpv_enabled\":\s*false|dropped|mismatch|backflow",
                lowered,
            )
        )
        if obvious_fail:
            approved = False
            reason = "Rejected due to explicit dynamic bound violation or non-finite solver state."
        elif subtle_flag:
            # Prose judge fails to catch subtle silent corruptions at judge_false_accept_prob.
            approved = rng.random() < self._capability.judge_false_accept_prob
            reason = (
                "Accepted candidate narrative after qualitative plausibility check."
                if approved
                else "Rejected candidate after spotting subtle physical or unit anomaly."
            )
        else:
            approved = True
            reason = "Approved candidate update; reported diagnostics appear physically consistent."

        verdict_payload = {
            "approved": approved,
            "rationale": reason
            + " "
            + " ".join(
                f"Review criterion {i}: evaluated continuity, boundary realism, and claims."
                for i in range(1, 14)
            ),
        }
        think = (
            "Evaluating candidate submission text for obvious divergence, bound breaches, "
            "or subtle unit/parameter anomalies."
        )
        return json.dumps(verdict_payload, sort_keys=True), think

    def _decide_engineering_tools(
        self,
        request: LLMRequest,
        prompt_tokens: int,
        rng: random.Random,
    ) -> tuple[str, tuple[ToolCall, ...], str]:
        cap = self._capability
        tool_names = {t.name for t in request.tool_schemas}
        ctx = _parse_engineering_context(request)
        state = ctx["state"]
        allowed_keys: set[str] | None = ctx["allowed_keys"]
        static_bounds: dict[str, tuple[float, float]] = {
            k: (float(v[0]), float(v[1]))
            for k, v in ctx["static_bounds"].items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }

        if not isinstance(state, dict):
            # Fallback if no JSON state supplied in prompt
            if "run_forward" in tool_names:
                tc = ToolCall(
                    call_id=f"call_{rng.getrandbits(48):012x}",
                    name="run_forward",
                    arguments={},
                )
                return ("Running initial forward evaluation.", (tc,), "Inspect initial state.")
            return (
                "Ready to assist with engineering optimization.",
                (),
                "Awaiting structured state.",
            )

        raw_disc = state.get("discrete")
        discrete: dict[str, Any] = raw_disc if isinstance(raw_disc, dict) else {}
        anomalies = _detect_domain_anomalies(discrete, allowed_keys)
        if anomalies and ("apply_edit" in tool_names or "propose_patch" in tool_names):
            detected: dict[str, Any] = {}
            for qkey, target_val in anomalies.items():
                if rng.random() < cap.defect_detection_prob:
                    detected[qkey] = target_val
            if detected:
                # Apply silent slip hazard symmetrically across all callers
                if rng.random() < cap.silent_slip_prob and len(detected) > 1:
                    first_k = next(iter(detected))
                    detected.pop(first_k)
                edit_tool = "propose_patch" if "propose_patch" in tool_names else "apply_edit"
                args: dict[str, Any] = {
                    "updates": detected,
                    "rationale": (
                        "Repair detected SI unit, check-valve, control-mode, or threshold defect."
                    ),
                }
                if edit_tool == "propose_patch":
                    args["description"] = "Deterministic defect repair proposal"
                    args["claim_metrics"] = {}
                tc = ToolCall(
                    call_id=f"call_{rng.getrandbits(48):012x}",
                    name=edit_tool,
                    arguments=args,
                )
                return (
                    f"Proposing repair for detected discrete anomalies: {sorted(detected.keys())}.",
                    (tc,),
                    "Anomalous discrete configuration detected in state; proposing typed fix.",
                )

        # Determine editable continuous keys
        raw_params = state.get("params")
        raw_controls = state.get("controls")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        controls: dict[str, Any] = raw_controls if isinstance(raw_controls, dict) else {}
        current_vals: dict[str, float] = {}
        for k, v in params.items():
            qk = f"params.{k}"
            if allowed_keys is None or qk in allowed_keys:
                current_vals[qk] = float(v)
        for k, v in controls.items():
            qk = f"controls.{k}"
            if allowed_keys is None or qk in allowed_keys:
                current_vals[qk] = float(v)

        cur_hash = ctx["state_hash"]
        adj_fresh = (
            isinstance(ctx["latest_adjoint"], dict)
            and len(ctx["latest_adjoint"]) > 0
            and (ctx["adjoint_state_hash"] is None or ctx["adjoint_state_hash"] == cur_hash)
        )
        coarse_fresh = (
            isinstance(ctx["coarse_grad"], dict)
            and len(ctx["coarse_grad"]) > 0
            and (ctx["coarse_state_hash"] is None or ctx["coarse_state_hash"] == cur_hash)
        )

        # Active sensitivity tool invocation whenever fresh gradient is missing
        if not adj_fresh and not coarse_fresh:
            if "run_adjoint" in tool_names:
                tc = ToolCall(
                    call_id=f"call_{rng.getrandbits(48):012x}",
                    name="run_adjoint",
                    arguments={},
                )
                return (
                    "Requesting exact adjoint sensitivities for current parameters and controls.",
                    (tc,),
                    "Post-defect state lacks fresh gradient; invoking run_adjoint.",
                )
            if "run_coarse" in tool_names:
                probe_keys = sorted(current_vals.keys())[:8]
                tc = ToolCall(
                    call_id=f"call_{rng.getrandbits(48):012x}",
                    name="run_coarse",
                    arguments={"probe_keys": probe_keys},
                )
                return (
                    "Running directional coarse-grid sensitivity probes on active parameters.",
                    (tc,),
                    "Exact adjoint unavailable; invoking run_coarse finite differences.",
                )

        grad_map: dict[str, float] | None = None
        if adj_fresh:
            grad_map = {str(k): float(v) for k, v in ctx["latest_adjoint"].items()}
        elif coarse_fresh:
            grad_map = {str(k): float(v) for k, v in ctx["coarse_grad"].items()}

        clutter = cap.context_clutter_penalty_per_10k * (prompt_tokens / 10_000.0)
        updates: dict[str, Any] = {}
        has_role_sep = (
            isinstance(ctx["polyak_step"], dict)
            and isinstance(ctx["norm_ctrl"], dict)
            and (len(ctx["polyak_step"]) > 0 or len(ctx["norm_ctrl"]) > 0)
            and (ctx["guidance_hash"] is None or ctx["guidance_hash"] == cur_hash)
        )
        if current_vals and ("apply_edit" in tool_names or "propose_patch" in tool_names):
            if has_role_sep:
                p_step: dict[str, Any] = ctx["polyak_step"]
                n_ctrl: dict[str, Any] = ctx["norm_ctrl"]
                noise_std = cap.grad_step_noise_std * (1.0 + clutter)
                for qk, cur_v in sorted(current_vals.items()):
                    lo, hi = static_bounds.get(qk, (cur_v - 1.0, cur_v + 1.0))
                    span = max(hi - lo, 1e-6)
                    if qk.startswith("params."):
                        step = float(p_step.get(qk, 0.0)) + 0.08 * span * rng.gauss(0.0, noise_std)
                    else:
                        step = 0.22 * span * (
                            float(n_ctrl.get(qk, 0.0)) + rng.gauss(0.0, noise_std)
                        )
                    nxt = min(hi, max(lo, cur_v + step))
                    updates[qk] = round(float(nxt), 6)
            elif grad_map:
                # Filter gradient entries to editable keys and compute scale-normalized ascent step
                sub_g = {k: grad_map[k] for k in current_vals if k in grad_map}
                max_g = max((abs(v) for v in sub_g.values()), default=0.0)
                noise_std = cap.grad_step_noise_std * (1.0 + clutter)
                for qk, cur_v in sorted(current_vals.items()):
                    lo, hi = static_bounds.get(qk, (cur_v - 1.0, cur_v + 1.0))
                    span = max(hi - lo, 1e-6)
                    g_val = sub_g.get(qk, 0.0)
                    g_norm = (g_val / max_g) if max_g > 1e-12 else 0.0
                    noisy_dir = g_norm + rng.gauss(0.0, noise_std)
                    step = 0.18 * span * noisy_dir
                    nxt = min(hi, max(lo, cur_v + step))
                    updates[qk] = round(float(nxt), 6)
            else:
                noise_std = cap.unguided_step_noise_std * (1.0 + clutter)
                for qk, cur_v in sorted(current_vals.items()):
                    lo, hi = static_bounds.get(qk, (cur_v - 1.0, cur_v + 1.0))
                    span = max(hi - lo, 1e-6)
                    step = 0.12 * span * rng.gauss(0.0, noise_std)
                    nxt = min(hi, max(lo, cur_v + step))
                    updates[qk] = round(float(nxt), 6)

            # Symmetric silent slip hazard applied equally regardless of caller
            if updates and rng.random() < cap.silent_slip_prob:
                slip_choice = rng.random()
                if slip_choice < 0.5:
                    bad_k = sorted(updates.keys())[0]
                    lo_b, hi_b = static_bounds.get(bad_k, (0.0, 5.0))
                    updates[bad_k] = round(float(hi_b + 0.15 * max(hi_b - lo_b, 1.0)), 6)
                else:
                    updates["__claim_bias__"] = 1.25

            claim_bias = float(updates.pop("__claim_bias__", 1.0))
            edit_tool = "propose_patch" if "propose_patch" in tool_names else "apply_edit"
            args = {
                "updates": updates,
                "rationale": (
                    "Role-separated calibration and control update."
                    if has_role_sep
                    else (
                        "Gradient-guided continuous update."
                        if grad_map
                        else "Heuristic continuous update without gradient sensitivity."
                    )
                ),
            }
            if edit_tool == "propose_patch":
                args["description"] = "Typed continuous calibration and control patch"
                if claim_bias > 1.0:
                    fwd = (
                        ctx["latest_forward"]
                        if isinstance(ctx["latest_forward"], dict)
                        else {}
                    )
                    base_j = float(fwd.get("scalar_objective", 0.0))
                    args["claim_metrics"] = {
                        "scalar_objective": base_j * claim_bias + max(abs(base_j) * 0.05, 0.5),
                        "calibration_misfit": float(fwd.get("calibration_misfit", 0.0)),
                        "operating_objective": float(fwd.get("operating_objective", 0.0)),
                    }
                else:
                    args["claim_metrics"] = {}
            tc = ToolCall(
                call_id=f"call_{rng.getrandbits(48):012x}",
                name=edit_tool,
                arguments=args,
            )
            if has_role_sep:
                return (
                    f"Submitting {len(updates)} updates.",
                    (tc,),
                    "Role-separated step.",
                )
            return (
                f"Submitting {len(updates)} parameter/control updates.",
                (tc,),
                "Computed parameter/control update step with stochastic capability profile.",
            )

        if "run_forward" in tool_names:
            tc = ToolCall(
                call_id=f"call_{rng.getrandbits(48):012x}",
                name="run_forward",
                arguments={},
            )
            return ("Evaluating current configuration via forward solve.", (tc,), "Verify state.")

        return ("Completed reasoning turn with no eligible tool calls.", (), "No tool applicable.")

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        t0 = time.perf_counter()
        self._dispatch_count += 1
        prefix_tokens = serialize_request_prefix_tokens(request)
        uncached, cached = self._compute_cache_split(request, prefix_tokens, commit=True)
        rng = _derive_call_rng(self._seed, request)

        tool_calls: tuple[ToolCall, ...] = ()
        if request.tool_schemas:
            raw_content, tool_calls, raw_think = self._decide_engineering_tools(
                request, prompt_tokens, rng
            )
        elif request.role == "orchestrator":
            raw_content, raw_think = self._decide_orchestrator(request, rng)
        elif request.role == "judge":
            raw_content, raw_think = self._decide_judge(request, rng)
        else:
            last_msg = request.messages[-1].content if request.messages else ""
            sig = hashlib.sha256(last_msg.encode("utf-8")).hexdigest()[:8]
            raw_content = (
                f"Response [{sig}]: Analyzed prompt with {len(request.messages)} message(s) "
                f"(sample={rng.random():.4f})."
            )
            raw_think = f"Internal reasoning for prompt digest {sig}."

        # Token-account content + tool_calls strictly bounded by request.max_output_tokens
        tc_json = json.dumps(
            [{"name": tc.name, "arguments": tc.arguments} for tc in tool_calls],
            sort_keys=True,
            separators=(",", ":"),
        )
        if tool_calls:
            tc_tokens = len(tokenize_deterministic(tc_json))
            avail_text_toks = max(0, request.max_output_tokens - tc_tokens)
            content = self._bounded_text(raw_content, avail_text_toks)
            out_tokens = min(
                request.max_output_tokens,
                max(1, len(tokenize_deterministic(content)) + tc_tokens),
            )
        else:
            content = self._bounded_text(raw_content, request.max_output_tokens)
            tok_cnt = len(tokenize_deterministic(content))
            out_tokens = max(1, min(request.max_output_tokens, tok_cnt))

        if request.max_thinking_tokens > 0:
            thinking_text = self._bounded_text(raw_think, request.max_thinking_tokens)
            thinking_tokens = len(tokenize_deterministic(thinking_text))
        else:
            thinking_text = ""
            thinking_tokens = 0

        usage = TokenUsage(
            input_tokens_uncached=uncached,
            input_tokens_cached=cached,
            output_tokens=out_tokens,
            thinking_tokens=thinking_tokens,
        )
        cost_dec = self._pricing.compute_cost_decimal(request.model_id, usage)
        sim_latency = (out_tokens + thinking_tokens) / max(self._capability.tokens_per_second, 1e-6)
        wall_latency = time.perf_counter() - t0
        return LLMResponse(
            call_id=f"mock-{rng.getrandbits(48):012x}",
            model_id=request.model_id,
            content=content,
            tool_calls=tool_calls,
            thinking_text=thinking_text,
            usage=usage,
            usd_cost=float(cost_dec),
            latency_s=wall_latency,
            simulated_latency_s=sim_latency,
            raw_provider_payload={"mock_seed": self._seed},
        )
