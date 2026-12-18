from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from swarmbench.gates.protocols import ReplayEvalOutput
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.state.models import ModelState


class AdjointDisabledError(RuntimeError):
    """Raised if evaluate_adjoint is called when exact_adjoint_enabled is False."""


@dataclass(frozen=True, slots=True)
class SubproblemBranchSpec:
    """Partition of state keys assigned to one specialist branch."""

    branch_id: str
    description: str
    param_keys: tuple[str, ...]
    control_keys: tuple[str, ...]
    discrete_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForwardResult:
    state_hash: str
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    mass_residual: float
    energy_residual: float | None
    all_finite: bool
    dynamic_bounds_ok: bool
    dynamic_bound_violations: tuple[str, ...]
    active_node_count: int
    expected_node_count: int
    saturation_sum_error: float = 0.0
    diagnostics: dict[str, float] = field(default_factory=dict)
    wall_time_s: float = 0.0

    def to_replay_eval(self) -> ReplayEvalOutput:
        return ReplayEvalOutput(
            metrics={
                "calibration_misfit": self.calibration_misfit,
                "operating_objective": self.operating_objective,
                "scalar_objective": self.scalar_objective,
            },
            mass_residual=self.mass_residual,
            energy_residual=self.energy_residual,
            all_finite=self.all_finite,
            dynamic_bounds_ok=self.dynamic_bounds_ok,
            dynamic_bound_violations=self.dynamic_bound_violations,
            active_node_count=self.active_node_count,
            expected_node_count=self.expected_node_count,
            saturation_sum_error=self.saturation_sum_error,
        )


@dataclass(frozen=True, slots=True)
class AdjointResult:
    forward: ForwardResult
    param_keys: tuple[str, ...]
    grad_scalar_objective: dict[str, float]
    grad_calibration_misfit: dict[str, float]
    grad_operating_objective: dict[str, float]
    wall_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class CoarseResult:
    state_hash: str
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    mass_residual: float
    all_finite: bool
    wall_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class EnvScoreBreakdown:
    """Post-run independent oracle verification & [0, 100] composite score."""

    invariants_passed: bool
    failure_reasons: tuple[str, ...]
    mass_residual: float
    energy_residual: float | None
    defects_repaired: int
    defects_total: int
    defect_score: float
    calibration_score: float
    optimization_score: float
    composite_score: float
    calibration_misfit: float
    operating_objective: float


class EngineeringEnv(ABC):
    """Domain-agnostic benchmark environment shared identically across all 4 arms."""

    def __init__(self, *, name: str, seed: int, exact_adjoint_enabled: bool = True) -> None:
        self.name = name
        self.seed = seed
        self.exact_adjoint_enabled = exact_adjoint_enabled
        self._forward_call_count: int = 0
        self._adjoint_call_count: int = 0
        self._coarse_call_count: int = 0

    @property
    def call_counts(self) -> dict[str, int]:
        """Instrumentation counters used by Gate S1 and Gate S5."""
        return {
            "forward": self._forward_call_count,
            "adjoint": self._adjoint_call_count,
            "coarse": self._coarse_call_count,
        }

    @abstractmethod
    def problem_spec_dict(self) -> dict[str, object]:
        """Canonical problem spec dict (hashed into RunProvenance)."""

    @abstractmethod
    def initial_state(self) -> ModelState: ...

    @abstractmethod
    def branches(self) -> tuple[SubproblemBranchSpec, ...]: ...

    @abstractmethod
    def static_bounds(self) -> dict[str, tuple[float, float]]: ...

    def discrete_domain(self) -> dict[str, tuple[int | str | bool, ...]]:
        """Optional sorted domain of legal enum values per qualified 'discrete.<key>'."""
        return {}

    @abstractmethod
    def branch_invariant_severity(self, state: ModelState, fwd: ForwardResult) -> dict[str, float]:
        """Estimate non-negative unresolved defect / residual severity per branch_id."""

    @abstractmethod
    def evaluate_forward(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ForwardResult:
        """Reserve & settle 1.0 solver unit via ledger BEFORE executing forward physics."""

    @abstractmethod
    def evaluate_adjoint(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> AdjointResult:
        """Raise AdjointDisabledError without billing if not exact_adjoint_enabled."""

    @abstractmethod
    def evaluate_coarse(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> CoarseResult:
        """Reserve & settle 0.25 solver units via ledger BEFORE solving coarse proxy."""

    @abstractmethod
    def score_final_oracle(self, state: ModelState) -> EnvScoreBreakdown:
        """Independent post-run oracle grading (fail-closed 0.0 on any invariant violation)."""

    def evaluate_for_gate(
        self,
        state: ModelState,
        ledger: BudgetLedger,
        *,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> ReplayEvalOutput:
        """Default ReplayEvaluator implementation delegating to evaluate_forward (1.0 SU)."""
        return self.evaluate_forward(
            state, ledger, agent_id=agent_id, branch_id=branch_id, role=role
        ).to_replay_eval()
