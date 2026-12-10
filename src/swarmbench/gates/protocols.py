from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState


@dataclass(frozen=True, slots=True)
class ReplayEvalOutput:
    metrics: dict[str, float]
    mass_residual: float
    energy_residual: float | None
    all_finite: bool
    dynamic_bounds_ok: bool
    dynamic_bound_violations: tuple[str, ...]
    active_node_count: int
    expected_node_count: int
    saturation_sum_error: float = 0.0


class ReplayEvaluator(Protocol):
    def static_bounds(self) -> dict[str, tuple[float, float]]:
        """Map qualified key ('params.k', 'controls.k') -> (low, high) inclusive bounds."""
        ...

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        """Reserve 1.0 solver unit from ledger BEFORE solving, run independent forward
        evaluation of state, settle solver reservation, and return ReplayEvalOutput.
        """
        ...
