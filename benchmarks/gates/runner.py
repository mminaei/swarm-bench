from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.gates.harness.models import GateReport
from swarmbench.arms import (
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    MASGuidedArm,
    MASProseArm,
    MASTypedGateArm,
    SASArm,
)
from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetCap,
    BudgetTier,
    ExecutionMode,
    get_budget_cap,
)
from swarmbench.envs.base import EngineeringEnv
from swarmbench.envs.netflow import NetFlowEnv
from swarmbench.envs.ressim import ResSimEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.pricing import PricingTable
from swarmbench.ledger.provenance import capture_provenance
from swarmbench.llm import LiveLLMClient, LLMClient, MockLLMClient, ReplayLLMClient
from swarmbench.scheduler.sensitivity import SensitivityTier, Tier2Method


def build_arm_runner(arm_name: ArmName) -> ArmRunner:
    if arm_name == ArmName.SAS:
        return SASArm()
    if arm_name == ArmName.MAS_PROSE:
        return MASProseArm()
    if arm_name == ArmName.MAS_TYPED_GATE:
        return MASTypedGateArm()
    if arm_name == ArmName.MAS_GUIDED_T1:
        return MASGuidedArm(sensitivity_tier=SensitivityTier.TIER_1_ADJOINT)
    if arm_name == ArmName.MAS_GUIDED_T2:
        return MASGuidedArm(
            sensitivity_tier=SensitivityTier.TIER_2_BLACKBOX,
            tier2_method=Tier2Method.COARSE_FD,
        )
    raise ValueError(f"Unsupported arm: {arm_name!r}")


def build_environment(
    track: str,
    seed: int,
    *,
    exact_adjoint_enabled: bool = True,
) -> EngineeringEnv:
    if track == "netflow":
        return NetFlowEnv(seed=seed, exact_adjoint_enabled=exact_adjoint_enabled)
    if track == "ressim":
        return ResSimEnv(seed=seed, exact_adjoint_enabled=exact_adjoint_enabled)
    raise ValueError(f"Unsupported track: {track!r}")


def build_llm_client(
    execution_mode: ExecutionMode,
    *,
    seed: int,
    pricing: PricingTable,
    trace_path: Path | None = None,
    replay_traces_path: Path | None = None,
) -> LLMClient:
    if execution_mode == ExecutionMode.MOCK_MECHANICS:
        return MockLLMClient(seed=seed, pricing=pricing, trace_path=trace_path)
    if execution_mode == ExecutionMode.LIVE_LLM_MEASURED:
        return LiveLLMClient(pricing=pricing, trace_path=trace_path)
    if execution_mode == ExecutionMode.REPLAY:
        if replay_traces_path is None:
            raise ValueError("ExecutionMode.REPLAY requires replay_traces_path")
        return ReplayLLMClient(traces_path=replay_traces_path, trace_path=trace_path)
    raise ValueError(f"Unsupported execution_mode: {execution_mode!r}")


def execute_arm_run(
    *,
    arm_name: ArmName,
    track: str,
    seed: int,
    tier: BudgetTier,
    execution_mode: ExecutionMode,
    model_id: str,
    run_dir: Path,
    temperature: float = 0.0,
    exact_adjoint_enabled: bool | None = None,
    budget_cap: BudgetCap | None = None,
    replay_traces_path: Path | None = None,
    max_steps: int | None = None,
    max_llm_calls: int = 400,
    compact_context: bool = True,
    llm_seed: int | None = None,
) -> tuple[ArmRunResult, BudgetLedger]:
    """Run one arm on one (track, seed, tier) cleanly with full ledger and trace artifacts."""
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    eff_cap = budget_cap if budget_cap is not None else get_budget_cap(track, tier)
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
    ):
        stale_file = run_dir / stale_name
        if stale_file.exists():
            stale_file.unlink()
    env = build_environment(track, seed, exact_adjoint_enabled=adj_enabled)
    ledger = BudgetLedger(
        cap=eff_cap,
        pricing=pricing,
        execution_mode=execution_mode,
        ledger_path=run_dir / "ledger.jsonl",
    )
    trace_name = "replay_traces.jsonl" if execution_mode == ExecutionMode.REPLAY else "traces.jsonl"
    trace_out = run_dir / trace_name
    llm = build_llm_client(
        execution_mode,
        seed=llm_seed if llm_seed is not None else seed,
        pricing=pricing,
        trace_path=trace_out,
        replay_traces_path=replay_traces_path,
    )
    cfg = ArmConfig(
        arm_name=arm_name,
        model_id=model_id,
        temperature=temperature,
        budget_tier=tier,
        budget_cap=eff_cap,
        execution_mode=execution_mode,
        max_steps=max_steps,
        max_llm_calls=max_llm_calls,
        compact_context=compact_context,
        run_dir=run_dir,
    )
    runner = build_arm_runner(arm_name)
    result = runner.run(env, llm, ledger, cfg)
    return result, ledger


def build_gate_provenance(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    temperature: float,
    real_api_spend_usd: float,
) -> dict[str, Any]:
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    prov = capture_provenance(
        seed=0,
        problem_spec={"scope": "acceptance_gate"},
        model_id=model_id,
        temperature=temperature,
        pricing_sha256=pricing.sha256,
        execution_mode=execution_mode,
    )
    return {
        "git_commit": prov.git_commit,
        "git_dirty": prov.git_dirty,
        "pricing_sha256": prov.pricing_sha256,
        "python_version": prov.python_version,
        "real_api_spend_usd": float(real_api_spend_usd),
    }


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def run_gates(
    gates: Sequence[str],
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str | None = None,
) -> dict[str, GateReport]:
    """Execute requested acceptance gates ('s1'..'s5' or 'all') and write reports."""
    from benchmarks.gates.gate_s1 import run_gate_s1
    from benchmarks.gates.gate_s2 import run_gate_s2
    from benchmarks.gates.gate_s3 import run_gate_s3
    from benchmarks.gates.gate_s4 import run_gate_s4
    from benchmarks.gates.gate_s5 import run_gate_s5

    normalized = [g.lower() for g in gates]
    selected = ["s1", "s2", "s3", "s4", "s5"] if "all" in normalized else normalized

    results: dict[str, GateReport] = {}
    for g in selected:
        g_track = track if track is not None else ("both" if g in {"s4", "s5"} else "netflow")
        g_work = work_dir / g
        if g == "s1":
            results["gate-s1"] = run_gate_s1(
                execution_mode=execution_mode,
                model_id=model_id,
                reports_dir=reports_dir,
                work_dir=g_work,
                temperature=temperature,
                track=g_track,
            )
        elif g == "s2":
            results["gate-s2"] = run_gate_s2(
                execution_mode=execution_mode,
                model_id=model_id,
                reports_dir=reports_dir,
                work_dir=g_work,
                temperature=temperature,
                track=g_track,
            )
        elif g == "s3":
            results["gate-s3"] = run_gate_s3(
                execution_mode=execution_mode,
                model_id=model_id,
                reports_dir=reports_dir,
                work_dir=g_work,
                temperature=temperature,
                track=g_track,
            )
        elif g == "s4":
            results["gate-s4"] = run_gate_s4(
                execution_mode=execution_mode,
                model_id=model_id,
                reports_dir=reports_dir,
                work_dir=g_work,
                temperature=temperature,
                track=g_track,
            )
        elif g == "s5":
            results["gate-s5"] = run_gate_s5(
                execution_mode=execution_mode,
                model_id=model_id,
                reports_dir=reports_dir,
                work_dir=g_work,
                temperature=temperature,
                track=g_track,
            )
        else:
            raise ValueError(f"Unknown gate: {g!r}")
    return results
