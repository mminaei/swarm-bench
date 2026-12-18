from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

# Solver-unit weights (Spec Section 3, FIXED)
SOLVER_UNIT_FORWARD: Final[float] = 1.0
SOLVER_UNIT_ADJOINT: Final[float] = 1.5
SOLVER_UNIT_COARSE: Final[float] = 0.25

# Physical conservation invariant threshold (Spec Section 4.2, FIXED)
CONSERVATION_RESIDUAL_TOL: Final[float] = 1e-4

# Deterministic benchmark seeds (Spec Section 5, FIXED)
NETFLOW_BENCHMARK_SEEDS: Final[tuple[int, ...]] = (101, 102, 103, 104, 105)
NETFLOW_HELDOUT_SEEDS: Final[tuple[int, ...]] = (301, 302, 303, 304, 305)
RESSIM_BENCHMARK_SEEDS: Final[tuple[int, ...]] = (201, 202, 203, 204, 205)
RESSIM_HELDOUT_SEEDS: Final[tuple[int, ...]] = NETFLOW_HELDOUT_SEEDS

DEFAULT_PRICING_PATH: Final[Path] = Path(__file__).resolve().parents[2] / "pricing.toml"
DEFAULT_MOCK_MODEL_ID: Final[str] = "mock-frontier-v1"


class BudgetTier(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ExecutionMode(StrEnum):
    MOCK_MECHANICS = "MOCK_MECHANICS"
    LIVE_LLM_MEASURED = "LIVE_LLM_MEASURED"
    REPLAY = "REPLAY"


class ArmName(StrEnum):
    SAS = "SAS"
    MAS_PROSE = "MAS-Prose"
    MAS_TYPED_GATE = "MAS-TypedGate"
    MAS_GUIDED_T1 = "MAS-Guided-T1"
    MAS_GUIDED_T2 = "MAS-Guided-T2"


@dataclass(frozen=True, slots=True)
class BudgetCap:
    """Hard matched-budget capsule governing one benchmark run."""

    max_usd: float
    max_solver_units: float

    def __post_init__(self) -> None:
        if self.max_usd <= 0.0 or not (self.max_usd < float("inf")):
            raise ValueError(f"max_usd must be finite and > 0, got {self.max_usd}")
        if self.max_solver_units <= 0.0 or not (self.max_solver_units < float("inf")):
            raise ValueError(
                f"max_solver_units must be finite and > 0, got {self.max_solver_units}"
            )


NETFLOW_BUDGET_CAPS: Final[dict[BudgetTier, BudgetCap]] = {
    BudgetTier.LOW: BudgetCap(max_usd=0.08, max_solver_units=24.0),
    BudgetTier.MEDIUM: BudgetCap(max_usd=0.25, max_solver_units=60.0),
    BudgetTier.HIGH: BudgetCap(max_usd=0.60, max_solver_units=120.0),
}

RESSIM_BUDGET_CAPS: Final[dict[BudgetTier, BudgetCap]] = {
    BudgetTier.LOW: BudgetCap(max_usd=0.08, max_solver_units=16.0),
    BudgetTier.MEDIUM: BudgetCap(max_usd=0.25, max_solver_units=36.0),
    BudgetTier.HIGH: BudgetCap(max_usd=0.60, max_solver_units=72.0),
}


def get_budget_cap(track: str, tier: BudgetTier) -> BudgetCap:
    """Return the matched-budget cap for a given track ('netflow' or 'ressim') and tier."""
    if track == "netflow":
        return NETFLOW_BUDGET_CAPS[tier]
    if track == "ressim":
        return RESSIM_BUDGET_CAPS[tier]
    raise ValueError(f"Unknown benchmark track: {track!r}")
