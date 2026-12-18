from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.gates.runner import (
    build_arm_runner,
    build_environment,
    build_gate_provenance,
    build_llm_client,
    execute_arm_run,
    utc_now_iso,
)
from benchmarks.live.stats import (
    PREREGISTERED_DECISION_RULE,
    RunObservation,
    summarize_tier_observations,
)
from swarmbench.arms import ArmConfig, ArmRunResult
from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    NETFLOW_BENCHMARK_SEEDS,
    RESSIM_BENCHMARK_SEEDS,
    ArmName,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import LLMRequest, LLMResponse
from swarmbench.llm.providers import ProviderCallError


class CostGuardError(ValueError):
    """Raised before dispatch when --max-total-usd is below the worst-case run budget."""


@dataclass(frozen=True, slots=True)
class MaxTokensEvent:
    seq: int
    call_id: str
    agent_id: str
    branch_id: str
    role: str
    thinking_enabled: bool
    raw_max_thinking_tokens: int | None
    effective_max_thinking_tokens: int | None
    effective_max_output_tokens: int | None
    input_tokens_uncached: int
    input_tokens_cached: int
    output_tokens: int
    thinking_tokens: int
    tool_calls_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MaxTokensAudit:
    total_calls: int
    thinking_on_calls: int
    thinking_off_calls: int
    max_tokens_thinking_on: int
    max_tokens_thinking_off: int
    events: tuple[MaxTokensEvent, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "thinking_on_calls": self.thinking_on_calls,
            "thinking_off_calls": self.thinking_off_calls,
            "max_tokens_thinking_on": self.max_tokens_thinking_on,
            "max_tokens_thinking_off": self.max_tokens_thinking_off,
            "events": [e.to_dict() for e in self.events],
        }


@dataclass(frozen=True, slots=True)
class ReplayAuditResult:
    passed: bool
    final_state_hash: str
    composite_score: float
    spent_usd: float
    real_api_spend_usd: float
    status: str
    stop_reason: str
    compactions: int
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "final_state_hash": self.final_state_hash,
            "composite_score": self.composite_score,
            "spent_usd": self.spent_usd,
            "real_api_spend_usd": self.real_api_spend_usd,
            "status": self.status,
            "stop_reason": self.stop_reason,
            "compactions": self.compactions,
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True, slots=True)
class RematchConfig:
    arms: tuple[ArmName, ...]
    tiers: tuple[BudgetTier, ...]
    seeds: tuple[int, ...]
    heldout_seeds: tuple[int, ...]
    replicates: int
    track: str
    execution_mode: ExecutionMode
    model_id: str
    temperature: float
    max_total_usd: float
    out_dir: Path
    exact_adjoint_enabled: bool | None = None
    max_llm_calls: int = 400
    strict_worst_case_guard: bool = True
    max_transient_run_retries: int = 1


@dataclass(frozen=True, slots=True)
class RematchResult:
    summary_json_path: Path
    summary_md_path: Path
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _CallWindowMeta:
    raw_max_thinking_tokens: int
    effective_max_thinking_tokens: int
    effective_max_output_tokens: int


class _WindowRecordingLLMClient(LLMClient):
    """Transparent LLMClient proxy recording raw vs clamped generation windows by call_id."""

    def __init__(self, inner: LLMClient) -> None:
        super().__init__(trace_path=None)
        self._inner = inner
        self.meta_by_call_id: dict[str, _CallWindowMeta] = {}

    @property
    def dispatch_count(self) -> int:
        return self._inner.dispatch_count

    def estimate_guaranteed_cached_tokens(
        self, request: LLMRequest, prefix_tokens: tuple[str, ...]
    ) -> tuple[int, int]:
        return self._inner.estimate_guaranteed_cached_tokens(request, prefix_tokens)

    def complete(
        self,
        request: LLMRequest,
        ledger: BudgetLedger,
        *,
        coordination_subtokens: int | None = None,
    ) -> LLMResponse:
        from swarmbench.llm.tokenizer import serialize_request_prefix_tokens

        prefix_tokens = serialize_request_prefix_tokens(request)
        max_unc, min_cac = self._inner.estimate_guaranteed_cached_tokens(request, prefix_tokens)
        eff_req = self._inner._clamp_generation_window(
            request,
            ledger,
            max_uncached=max_unc,
            min_cached=min_cac,
        )
        resp = self._inner.complete(
            request,
            ledger,
            coordination_subtokens=coordination_subtokens,
        )
        self.meta_by_call_id[resp.call_id] = _CallWindowMeta(
            raw_max_thinking_tokens=request.max_thinking_tokens,
            effective_max_thinking_tokens=eff_req.max_thinking_tokens,
            effective_max_output_tokens=eff_req.max_output_tokens,
        )
        return resp

    def _dispatch(self, request: LLMRequest, prompt_tokens: int) -> LLMResponse:
        raise RuntimeError("_WindowRecordingLLMClient delegates complete() to inner client")


def audit_trace_max_tokens(
    traces_path: Path,
    *,
    window_meta_by_call_id: Mapping[str, _CallWindowMeta] | None = None,
) -> MaxTokensAudit:
    """Audit traces.jsonl for MAX_TOKENS truncations separated by thinking-on vs thinking-off."""
    records = [
        json.loads(ln)
        for ln in traces_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    total_calls = len(records)
    thinking_on_calls = 0
    thinking_off_calls = 0
    max_tok_on = 0
    max_tok_off = 0
    events: list[MaxTokensEvent] = []
    prev_was_empty_or_trunc_by_thread: dict[str, bool] = {}

    for rec in records:
        call_id = str(rec.get("call_id", ""))
        thread_id = str(rec.get("thread_id", rec.get("agent_id", "")))
        finish = rec.get("finish_reason")
        usage = rec.get("usage", {})
        tool_calls = rec.get("tool_calls", [])
        content = str(rec.get("content", ""))

        meta = window_meta_by_call_id.get(call_id) if window_meta_by_call_id else None
        if meta is not None:
            thinking_enabled = meta.raw_max_thinking_tokens > 0
            raw_think: int | None = meta.raw_max_thinking_tokens
            eff_think: int | None = meta.effective_max_thinking_tokens
            eff_out: int | None = meta.effective_max_output_tokens
        else:
            # Fallback heuristic for standalone traces without in-memory window metadata:
            # recovery turns immediately follow an empty/MAX_TOKENS turn on the same thread.
            is_recovery = prev_was_empty_or_trunc_by_thread.get(thread_id, False)
            thinking_enabled = not is_recovery
            raw_think = 0 if is_recovery else None
            eff_think = 0 if is_recovery else None
            eff_out = None

        if thinking_enabled:
            thinking_on_calls += 1
        else:
            thinking_off_calls += 1

        if finish == "MAX_TOKENS":
            if thinking_enabled:
                max_tok_on += 1
            else:
                max_tok_off += 1
            events.append(
                MaxTokensEvent(
                    seq=int(rec.get("seq", 0)),
                    call_id=call_id,
                    agent_id=str(rec.get("agent_id", "")),
                    branch_id=str(rec.get("branch_id", "")),
                    role=str(rec.get("role", "")),
                    thinking_enabled=thinking_enabled,
                    raw_max_thinking_tokens=raw_think,
                    effective_max_thinking_tokens=eff_think,
                    effective_max_output_tokens=eff_out,
                    input_tokens_uncached=int(usage.get("input_tokens_uncached", 0)),
                    input_tokens_cached=int(usage.get("input_tokens_cached", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)),
                    thinking_tokens=int(usage.get("thinking_tokens", 0)),
                    tool_calls_count=len(tool_calls) if isinstance(tool_calls, list) else 0,
                )
            )

        is_empty_or_trunc = (not tool_calls) and (
            finish == "MAX_TOKENS" or not content.strip()
        )
        prev_was_empty_or_trunc_by_thread[thread_id] = is_empty_or_trunc

    return MaxTokensAudit(
        total_calls=total_calls,
        thinking_on_calls=thinking_on_calls,
        thinking_off_calls=thinking_off_calls,
        max_tokens_thinking_on=max_tok_on,
        max_tokens_thinking_off=max_tok_off,
        events=tuple(events),
    )


def _sum_ledger_usd(ledger_path: Path) -> float:
    total = 0.0
    if not ledger_path.is_file():
        return 0.0
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        entry = json.loads(ln)
        if entry.get("kind") == "llm_call":
            total += float(entry.get("usd_cost", 0.0))
    return total


def audit_run_replay(
    run_dir: Path,
    *,
    expected_state_hash: str | None = None,
    expected_composite: float | None = None,
    expected_spent_usd: float | None = None,
    compact_context: bool | None = None,
) -> ReplayAuditResult:
    """Execute a $0 trace replay of `run_dir` and verify exact state/score/spend parity."""
    cfg_path = run_dir / "config.json"
    traces_path = run_dir / "traces.jsonl"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    if not traces_path.is_file():
        raise FileNotFoundError(f"Missing traces.jsonl in {run_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arm_name = ArmName(str(cfg["arm_name"]))
    track = str(cfg["track"])
    seed = int(cfg["seed"])
    tier = BudgetTier(str(cfg["budget_tier"]))
    model_id = str(cfg["model_id"])
    temperature = float(cfg.get("temperature", 0.0))
    exact_adj = bool(cfg.get("exact_adjoint_enabled", arm_name != ArmName.MAS_GUIDED_T2))
    max_steps_raw = cfg.get("max_steps")
    max_steps = int(max_steps_raw) if isinstance(max_steps_raw, int) else None
    max_llm_calls = int(cfg.get("max_llm_calls", 400))
    # Pre-Task-23 configs omit compact_context and ran without context compaction.
    eff_compact = (
        compact_context
        if compact_context is not None
        else bool(cfg.get("compact_context", False))
    )

    with tempfile.TemporaryDirectory() as tmp:
        rpl_res, _ = execute_arm_run(
            arm_name=arm_name,
            track=track,
            seed=seed,
            tier=tier,
            execution_mode=ExecutionMode.REPLAY,
            model_id=model_id,
            temperature=temperature,
            exact_adjoint_enabled=exact_adj,
            run_dir=Path(tmp) / "replay",
            replay_traces_path=traces_path,
            max_steps=max_steps,
            max_llm_calls=max_llm_calls,
            compact_context=eff_compact,
        )

    mismatches: list[str] = []
    if rpl_res.budget_snapshot.real_api_spend_usd != 0.0:
        mismatches.append(f"non_zero_replay_spend:{rpl_res.budget_snapshot.real_api_spend_usd}")
    if expected_state_hash is not None and rpl_res.final_state_hash != expected_state_hash:
        mismatches.append(
            f"state_hash:{rpl_res.final_state_hash}!={expected_state_hash}"
        )
    if (
        expected_composite is not None
        and abs(rpl_res.oracle_score.composite_score - expected_composite) > 1e-9
    ):
        mismatches.append(
            f"composite:{rpl_res.oracle_score.composite_score:.9f}!={expected_composite:.9f}"
        )
    ledger_file = run_dir / "ledger.jsonl"
    ref_usd = (
        expected_spent_usd
        if expected_spent_usd is not None
        else (_sum_ledger_usd(ledger_file) if ledger_file.is_file() else None)
    )
    if ref_usd is not None and abs(rpl_res.budget_snapshot.spent_usd - ref_usd) > 1e-9:
        mismatches.append(
            f"spent_usd:{rpl_res.budget_snapshot.spent_usd:.9f}!={ref_usd:.9f}"
        )

    return ReplayAuditResult(
        passed=len(mismatches) == 0,
        final_state_hash=rpl_res.final_state_hash,
        composite_score=rpl_res.oracle_score.composite_score,
        spent_usd=rpl_res.budget_snapshot.spent_usd,
        real_api_spend_usd=rpl_res.budget_snapshot.real_api_spend_usd,
        status=rpl_res.status,
        stop_reason=rpl_res.stop_reason,
        compactions=rpl_res.compactions,
        mismatches=tuple(mismatches),
    )


def _execute_fresh_observed_run(
    *,
    arm_name: ArmName,
    track: str,
    seed: int,
    replicate: int,
    tier: BudgetTier,
    execution_mode: ExecutionMode,
    model_id: str,
    temperature: float,
    exact_adjoint_enabled: bool | None,
    max_llm_calls: int,
    run_dir: Path,
) -> tuple[ArmRunResult, dict[str, _CallWindowMeta]]:
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    eff_cap = get_budget_cap(track, tier)
    adj_enabled = (
        exact_adjoint_enabled
        if exact_adjoint_enabled is not None
        else (arm_name != ArmName.MAS_GUIDED_T2)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "ledger.jsonl",
        "traces.jsonl",
        "replay_traces.jsonl",
        "commits.jsonl",
        "gate_audit.jsonl",
        "config.json",
        "provenance.json",
    ):
        stale = run_dir / stale_name
        if stale.exists():
            stale.unlink()

    env = build_environment(track, seed, exact_adjoint_enabled=adj_enabled)
    ledger = BudgetLedger(
        cap=eff_cap,
        pricing=pricing,
        execution_mode=execution_mode,
        ledger_path=run_dir / "ledger.jsonl",
    )
    llm_seed = seed if replicate == 1 else (seed * 1000 + replicate)
    raw_llm = build_llm_client(
        execution_mode,
        seed=llm_seed,
        pricing=pricing,
        trace_path=run_dir / "traces.jsonl",
    )
    observed_llm = _WindowRecordingLLMClient(raw_llm)
    cfg = ArmConfig(
        arm_name=arm_name,
        model_id=model_id,
        temperature=temperature,
        budget_tier=tier,
        budget_cap=eff_cap,
        execution_mode=execution_mode,
        max_steps=None,
        max_llm_calls=max_llm_calls,
        compact_context=True,
        run_dir=run_dir,
    )
    runner = build_arm_runner(arm_name)
    res = runner.run(env, observed_llm, ledger, cfg)
    return res, observed_llm.meta_by_call_id


def _render_summary_markdown(payload: dict[str, Any]) -> str:
    mode = str(payload["execution_mode"])
    model_id = str(payload["model_id"])
    prov = payload["provenance"]
    rule = payload["preregistered_decision_rule"]

    lines: list[str] = [
        f"# [{mode}] swarm-bench Matched-Budget Rematch Summary",
        "",
    ]
    if mode == ExecutionMode.MOCK_MECHANICS.value:
        lines.extend(
            [
                (
                    "> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` dry-run "
                    "validating harness mechanics and statistical reporting. Does NOT "
                    "constitute live model proof."
                ),
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"> **EXECUTION MODE: `{mode}`** — Model `{model_id}`.",
                "",
            ]
        )

    # Pre-registered decision rule MUST appear before any results (Task 25 Fix 4).
    lines.extend(
        [
            "## Pre-Registered Decision Rule",
            "",
            f"- **Unit of analysis:** `{rule['unit_of_analysis']}`",
            f"- **Difference definition:** `{rule['difference_definition']}`",
            f"- **Alpha:** `{rule['alpha']}`",
            f"- **Allowed headline verdicts:** `{', '.join(rule['allowed_verdicts'])}`",
            f"- **Rule:** {rule['rule']}",
            "",
            "## Provenance & Cost Guard",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Execution Mode | `{mode}` |",
            f"| Model ID | `{model_id}` |",
            f"| Track | `{payload['config']['track']}` |",
            f"| Replicates (`R`) | `{payload['config']['replicates']}` |",
            f"| Planned Runs | `{payload['cost_guard']['planned_runs']}` |",
            f"| Completed Runs | `{payload['cost_guard']['completed_runs']}` |",
            f"| Worst-Case Cap (USD) | `{payload['cost_guard']['worst_case_usd']:.4f}` |",
            f"| `--max-total-usd` | `{payload['cost_guard']['max_total_usd']:.4f}` |",
            f"| Cumulative Billed (USD) | `{payload['cost_guard']['cumulative_billed_usd']:.6f}` |",
            f"| Real API Spend (USD) | `{prov['real_api_spend_usd']:.6f}` |",
            f"| Stopped Early by Cost Guard | `{payload['cost_guard']['stopped_early']}` |",
            f"| Git Commit | `{prov['git_commit']}` |",
            f"| Git Dirty | `{prov['git_dirty']}` |",
            f"| Pricing SHA-256 | `{prov['pricing_sha256']}` |",
            "",
            "## Results by Budget Tier",
            "",
        ]
    )

    for tier_name, tier_sets in payload["tiers"].items():
        lines.append(f"### Tier `{tier_name}`")
        lines.append("")
        for set_name, set_data in tier_sets.items():
            lines.append(f"#### Seed Set: `{set_name}` (seeds `{set_data['seeds']}`)")
            lines.append("")
            comps = set_data.get("paired_comparisons", {})
            if comps:
                lines.append(
                    "| Comparison | Verdict | Mean Diff | Bootstrap 95% CI "
                    "| t 95% CI | Signs (W/T/L) |"
                )
                lines.append("|---|---|---|---|---|---|")
                for cname, cinfo in comps.items():
                    b_ci = cinfo["bootstrap_ci_95"]
                    t_ci = cinfo["t_ci_95"]
                    t_str = (
                        f"[{t_ci[0]:+.3f}, {t_ci[1]:+.3f}]"
                        if t_ci is not None
                        else "n/a"
                    )
                    sc = cinfo["sign_counts"]
                    lines.append(
                        f"| `{cname}` | **`{cinfo['verdict']}`** | `{cinfo['mean_diff']:+.3f}` | "
                        f"`[{b_ci[0]:+.3f}, {b_ci[1]:+.3f}]` | `{t_str}` | "
                        f"`{sc['candidate_wins']}/{sc['ties']}/{sc['baseline_wins']}` |"
                    )
                lines.append("")

            lines.append(
                "| Arm | Mean of Seed Means | Pooled Within-Seed SD | Mean USD | Stranded USD | "
                "Mean SU | Completion Rate | Compactions | MAX_TOKENS (on/off) | Stop Reasons |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for arm_name, ainfo in set_data["arms"].items():
                eff = ainfo["efficiency"]
                psd = ainfo["pooled_within_seed_sd"]
                psd_str = f"{psd:.3f}" if psd is not None else "n/a"
                lines.append(
                    f"| `{arm_name}` | `{ainfo['mean_of_seed_means']:.3f}` | `{psd_str}` | "
                    f"`${eff['mean_spent_usd']:.4f}` | `${eff['mean_stranded_usd_at_stop']:.4f}` | "
                    f"`{eff['mean_spent_solver_units']:.2f}` | `{eff['completion_rate']:.0%}` | "
                    f"`{eff['total_compactions']}` | "
                    f"`{eff['max_tokens_thinking_on']}/{eff['max_tokens_thinking_off']}` | "
                    f"`{eff['stop_reasons']}` |"
                )
            lines.append("")

            lines.append(
                "| Seed | Arm | Replicate Mean | Range (Min..Max) | SD "
                "| Components (Def / Cal / Opt) |"
            )
            lines.append("|---|---|---|---|---|---|")
            for s in set_data["seeds"]:
                s_key = str(s)
                for arm_name, ainfo in set_data["arms"].items():
                    if s_key not in ainfo["per_seed"]:
                        continue
                    ps = ainfo["per_seed"][s_key]
                    lines.append(
                        f"| `{s}` | `{arm_name}` | `{ps['mean']:.3f}` | "
                        f"`[{ps['min']:.3f}, {ps['max']:.3f}]` | `{ps['sd']:.3f}` | "
                        f"`{ps['defect_score_mean']:.2f} / {ps['calibration_score_mean']:.2f} / "
                        f"{ps['optimization_score_mean']:.2f}` |"
                    )
            lines.append("")

    return "\n".join(lines)


def resolve_default_seeds(track: str) -> tuple[int, ...]:
    if track == "netflow":
        return NETFLOW_BENCHMARK_SEEDS
    if track == "ressim":
        return RESSIM_BENCHMARK_SEEDS
    raise ValueError(f"Unsupported track: {track!r}")


def run_live_rematch(config: RematchConfig) -> RematchResult:
    """Execute a versioned multi-replicate rematch with cost guard and $0 replay auditing."""
    if config.replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {config.replicates}")
    if not config.arms:
        raise ValueError("arms must not be empty")
    if not config.tiers:
        raise ValueError("tiers must not be empty")
    if not config.seeds and not config.heldout_seeds:
        raise ValueError("At least one seed must be configured")
    if config.max_total_usd < 0.0:
        raise ValueError(f"max_total_usd must be >= 0, got {config.max_total_usd}")

    ordered_all_seeds: list[int] = []
    for s in (*config.seeds, *config.heldout_seeds):
        if s not in ordered_all_seeds:
            ordered_all_seeds.append(s)

    runs_per_tier = len(ordered_all_seeds) * config.replicates * len(config.arms)
    planned_runs = len(config.tiers) * runs_per_tier
    worst_case_usd = sum(
        get_budget_cap(config.track, tier).max_usd * runs_per_tier for tier in config.tiers
    )

    if config.strict_worst_case_guard and config.max_total_usd < worst_case_usd - 1e-12:
        raise CostGuardError(
            f"Cost guard refused start: --max-total-usd={config.max_total_usd:.4f} is below "
            f"worst-case spend={worst_case_usd:.4f} across {planned_runs} planned runs."
        )

    config.out_dir.mkdir(parents=True, exist_ok=True)
    observations_by_tier: dict[BudgetTier, list[RunObservation]] = {t: [] for t in config.tiers}
    run_records: list[dict[str, Any]] = []
    max_tokens_events_all: list[dict[str, Any]] = []
    cumulative_billed_usd = 0.0
    orphaned_retry_usd = 0.0
    real_api_spend_usd = 0.0
    stopped_early = False

    for tier in config.tiers:
        tier_cap = get_budget_cap(config.track, tier)
        for seed in ordered_all_seeds:
            for rep in range(1, config.replicates + 1):
                for arm in config.arms:
                    total_committed_usd = cumulative_billed_usd + orphaned_retry_usd
                    if (
                        total_committed_usd >= config.max_total_usd - 1e-12
                        or total_committed_usd + tier_cap.max_usd
                        > config.max_total_usd + 1e-12
                    ):
                        stopped_early = True
                        break

                    run_dir = (
                        config.out_dir
                        / tier.value
                        / f"s{seed}"
                        / f"r{rep}"
                        / arm.value
                    )
                    res: ArmRunResult | None = None
                    window_meta: dict[str, _CallWindowMeta] = {}
                    for attempt in range(config.max_transient_run_retries + 1):
                        try:
                            res, window_meta = _execute_fresh_observed_run(
                                arm_name=arm,
                                track=config.track,
                                seed=seed,
                                replicate=rep,
                                tier=tier,
                                execution_mode=config.execution_mode,
                                model_id=config.model_id,
                                temperature=config.temperature,
                                exact_adjoint_enabled=config.exact_adjoint_enabled,
                                max_llm_calls=config.max_llm_calls,
                                run_dir=run_dir,
                            )
                            break
                        except ProviderCallError as exc:
                            is_transport = "HTTP transport failed" in str(exc)
                            if not is_transport or attempt >= config.max_transient_run_retries:
                                raise
                            partial_usd = _sum_ledger_usd(run_dir / "ledger.jsonl")
                            orphaned_retry_usd += partial_usd
                            if config.execution_mode == ExecutionMode.LIVE_LLM_MEASURED:
                                real_api_spend_usd += partial_usd
                            print(
                                f"[retry {attempt + 1}/{config.max_transient_run_retries}] "
                                f"{tier.value} s{seed} r{rep} {arm.value}: "
                                f"transient transport error (orphaned=${partial_usd:.6f})",
                                flush=True,
                            )
                            if (
                                cumulative_billed_usd + orphaned_retry_usd + tier_cap.max_usd
                                > config.max_total_usd + 1e-12
                            ):
                                stopped_early = True
                                res = None
                                break
                    if stopped_early or res is None:
                        break
                    snap = res.budget_snapshot
                    cumulative_billed_usd += snap.spent_usd
                    real_api_spend_usd += snap.real_api_spend_usd

                    replay_audit = audit_run_replay(
                        run_dir,
                        expected_state_hash=res.final_state_hash,
                        expected_composite=res.oracle_score.composite_score,
                        expected_spent_usd=snap.spent_usd,
                        compact_context=True,
                    )
                    mt_audit = audit_trace_max_tokens(
                        run_dir / "traces.jsonl",
                        window_meta_by_call_id=window_meta,
                    )
                    for ev in mt_audit.events:
                        max_tokens_events_all.append(
                            {
                                "tier": tier.value,
                                "seed": seed,
                                "replicate": rep,
                                "arm": arm.value,
                                **ev.to_dict(),
                            }
                        )

                    obs = RunObservation(
                        tier=tier.value,
                        seed=seed,
                        replicate=rep,
                        arm=arm.value,
                        composite_score=res.oracle_score.composite_score,
                        defect_score=res.oracle_score.defect_score,
                        calibration_score=res.oracle_score.calibration_score,
                        optimization_score=res.oracle_score.optimization_score,
                        invariants_passed=res.oracle_score.invariants_passed,
                        corrupted_commits=res.corrupted_commits,
                        overdraft_detected=snap.overdraft_detected,
                        status=res.status,
                        stop_reason=res.stop_reason,
                        spent_usd=snap.spent_usd,
                        max_usd=snap.max_usd,
                        stranded_usd_at_stop=snap.stranded_usd_at_stop,
                        spent_solver_units=snap.spent_solver_units,
                        max_solver_units=snap.max_solver_units,
                        stranded_su_at_stop=snap.stranded_su_at_stop,
                        llm_calls=res.llm_dispatch_count,
                        compactions=res.compactions,
                        cached_input_token_share=res.cached_input_token_share,
                        coordination_token_share=res.coordination_token_share,
                        wall_time_s=res.wall_time_s,
                        final_state_hash=res.final_state_hash,
                        replay_verified=replay_audit.passed,
                        max_tokens_thinking_on=mt_audit.max_tokens_thinking_on,
                        max_tokens_thinking_off=mt_audit.max_tokens_thinking_off,
                    )
                    observations_by_tier[tier].append(obs)
                    run_records.append(
                        {
                            **obs.to_dict(),
                            "run_dir": str(run_dir),
                            "replay_audit": replay_audit.to_dict(),
                            "max_tokens_audit": mt_audit.to_dict(),
                        }
                    )
                    print(
                        f"[{len(run_records)}/{planned_runs}] {tier.value} s{seed} r{rep} "
                        f"{arm.value}: score={obs.composite_score:.2f} "
                        f"usd=${obs.spent_usd:.4f} su={obs.spent_solver_units:.2f} "
                        f"stop={obs.stop_reason} replay={'OK' if obs.replay_verified else 'FAIL'}",
                        flush=True,
                    )
                if stopped_early:
                    break
            if stopped_early:
                break
        if stopped_early:
            break

    arm_names = [a.value for a in config.arms]
    baseline_arm = ArmName.SAS.value if ArmName.SAS in config.arms else arm_names[0]
    tiers_summary: dict[str, Any] = {}
    for tier in config.tiers:
        if observations_by_tier[tier]:
            tiers_summary[tier.value] = summarize_tier_observations(
                observations_by_tier[tier],
                arms=arm_names,
                spec_seeds=config.seeds,
                heldout_seeds=config.heldout_seeds,
                baseline_arm=baseline_arm,
            )

    all_obs = [o for obs_list in observations_by_tier.values() for o in obs_list]
    integrity = {
        "total_overdrafts": sum(1 for o in all_obs if o.overdraft_detected),
        "total_corrupted_commits": sum(o.corrupted_commits for o in all_obs),
        "total_invariant_violations": sum(0 if o.invariants_passed else 1 for o in all_obs),
        "replay_verified_runs": sum(1 for o in all_obs if o.replay_verified),
        "total_completed_runs": len(all_obs),
        "all_replays_verified": all(o.replay_verified for o in all_obs),
        "total_max_tokens_thinking_on": sum(o.max_tokens_thinking_on for o in all_obs),
        "total_max_tokens_thinking_off": sum(o.max_tokens_thinking_off for o in all_obs),
        "total_backstop_stops": sum(1 for o in all_obs if o.stop_reason == "backstop"),
    }

    payload: dict[str, Any] = {
        "preregistered_decision_rule": dict(PREREGISTERED_DECISION_RULE),
        "execution_mode": config.execution_mode.value,
        "model_id": config.model_id,
        "generated_utc": utc_now_iso(),
        "provenance": build_gate_provenance(
            execution_mode=config.execution_mode,
            model_id=config.model_id,
            temperature=config.temperature,
            real_api_spend_usd=real_api_spend_usd,
        ),
        "config": {
            "arms": arm_names,
            "tiers": [t.value for t in config.tiers],
            "track": config.track,
            "spec_seeds": list(config.seeds),
            "heldout_seeds": list(config.heldout_seeds),
            "replicates": config.replicates,
            "temperature": config.temperature,
            "exact_adjoint_enabled": config.exact_adjoint_enabled,
            "max_llm_calls": config.max_llm_calls,
        },
        "cost_guard": {
            "planned_runs": planned_runs,
            "completed_runs": len(all_obs),
            "worst_case_usd": worst_case_usd,
            "max_total_usd": config.max_total_usd,
            "cumulative_billed_usd": cumulative_billed_usd,
            "orphaned_retry_usd": orphaned_retry_usd,
            "total_api_spend_including_orphaned_usd": cumulative_billed_usd + orphaned_retry_usd,
            "strict_worst_case_guard": config.strict_worst_case_guard,
            "stopped_early": stopped_early,
        },
        "integrity": integrity,
        "tiers": tiers_summary,
        "max_tokens_events": max_tokens_events_all,
        "runs": run_records,
    }

    summary_json_path = config.out_dir / "summary.json"
    summary_md_path = config.out_dir / "summary.md"
    summary_json_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    summary_md_path.write_text(
        _render_summary_markdown(payload) + "\n",
        encoding="utf-8",
    )
    return RematchResult(
        summary_json_path=summary_json_path,
        summary_md_path=summary_md_path,
        payload=payload,
    )


def parse_csv_or_tokens(raw_items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip()
            if tok:
                out.append(tok)
    return out
