from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from swarmbench.config import ArmName, BudgetCap, BudgetTier, ExecutionMode
from swarmbench.envs.base import EngineeringEnv, EnvScoreBreakdown
from swarmbench.ledger.budget import BudgetLedger, BudgetSnapshot
from swarmbench.ledger.models import EntryKind
from swarmbench.ledger.provenance import capture_provenance, write_run_artifacts
from swarmbench.llm.client import LLMClient
from swarmbench.state.models import ModelState

# Solver units a branch worker leaves untouched for the billed MergeGate replay.
MERGE_GATE_RESERVE_SU = 1.25

StopReason = Literal[
    "budget_spent",
    "reservation_refused",
    "finish",
    "no_progress",
    "all_branches_terminal",
    "no_fundable_grant",
    "backstop",
]


@dataclass(frozen=True, slots=True)
class ArmConfig:
    arm_name: ArmName
    model_id: str
    temperature: float
    budget_tier: BudgetTier
    budget_cap: BudgetCap
    execution_mode: ExecutionMode
    max_steps: int | None = None
    max_llm_calls: int = 400
    max_output_tokens: int = 1024
    max_thinking_tokens: int = 512
    compact_context: bool = True
    run_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be None or >= 1, got {self.max_steps}")
        if self.max_llm_calls < 1:
            raise ValueError(f"max_llm_calls must be >= 1, got {self.max_llm_calls}")


@dataclass(frozen=True, slots=True)
class ArmRunResult:
    arm_name: ArmName
    track: str
    seed: int
    budget_tier: BudgetTier
    execution_mode: ExecutionMode
    model_id: str
    status: Literal["COMPLETED", "BUDGET_EXHAUSTED"]
    stop_reason: StopReason
    final_state: ModelState
    final_state_hash: str
    oracle_score: EnvScoreBreakdown
    budget_snapshot: BudgetSnapshot
    wall_time_s: float
    simulated_wall_time_s: float
    coordination_token_share: float
    cached_input_token_share: float
    invariant_violations: int
    corrupted_commits: int
    branch_solver_units: dict[str, float] = field(default_factory=dict)
    initial_branch_sensitivities: dict[str, float] = field(default_factory=dict)
    env_call_counts: dict[str, int] = field(default_factory=dict)
    llm_dispatch_count: int = 0
    provenance_path: str | None = None
    compactions: int = 0


def summarize_ledger_shares(ledger: BudgetLedger) -> tuple[float, float, dict[str, float]]:
    """Return (coordination_token_share, cached_input_token_share, branch_solver_units)."""
    snap = ledger.snapshot()
    total_toks = (
        snap.total_tokens_uncached
        + snap.total_tokens_cached
        + snap.total_tokens_output
        + snap.total_tokens_thinking
    )
    coord_share = (snap.coordination_tokens / total_toks) if total_toks > 0 else 0.0
    total_in = snap.total_tokens_uncached + snap.total_tokens_cached
    cached_share = (snap.total_tokens_cached / total_in) if total_in > 0 else 0.0

    branch_su: dict[str, float] = {}
    for entry in ledger.entries():
        if entry.kind == EntryKind.SOLVER_CALL and entry.solver_units is not None:
            branch_su[entry.branch_id] = branch_su.get(entry.branch_id, 0.0) + float(
                entry.solver_units
            )
    return coord_share, cached_share, branch_su


def persist_arm_artifacts(
    env: EngineeringEnv,
    ledger: BudgetLedger,
    config: ArmConfig,
    *,
    status: str | None = None,
    stop_reason: StopReason | None = None,
    compactions: int = 0,
) -> str | None:
    """Persist config.json and provenance.json if config.run_dir is configured."""
    if config.run_dir is None:
        return None
    prov = capture_provenance(
        seed=env.seed,
        problem_spec=env.problem_spec_dict(),
        model_id=config.model_id,
        temperature=config.temperature,
        pricing_sha256=ledger.pricing.sha256,
        execution_mode=config.execution_mode,
    )
    config_payload: dict[str, Any] = {
        "arm_name": config.arm_name.value,
        "track": env.name,
        "seed": env.seed,
        "exact_adjoint_enabled": env.exact_adjoint_enabled,
        "model_id": config.model_id,
        "temperature": config.temperature,
        "budget_tier": config.budget_tier.value,
        "budget_cap": {
            "max_usd": config.budget_cap.max_usd,
            "max_solver_units": config.budget_cap.max_solver_units,
        },
        "execution_mode": config.execution_mode.value,
        "max_steps": config.max_steps,
        "max_llm_calls": config.max_llm_calls,
        "max_output_tokens": config.max_output_tokens,
        "max_thinking_tokens": config.max_thinking_tokens,
        "compact_context": config.compact_context,
        "compactions": compactions,
    }
    snap = ledger.snapshot()
    config_payload["stranded_usd_at_stop"] = snap.stranded_usd_at_stop
    config_payload["stranded_su_at_stop"] = snap.stranded_su_at_stop
    if status is not None:
        config_payload["status"] = status
    if stop_reason is not None:
        config_payload["stop_reason"] = stop_reason
    _, prov_path = write_run_artifacts(
        config.run_dir,
        config_payload=config_payload,
        provenance=prov,
    )
    return str(prov_path)


class ArmRunner(ABC):
    """Common runner interface shared identically by all 4 arms across both tracks."""

    @abstractmethod
    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult: ...
