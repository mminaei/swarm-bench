from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from swarmbench.config import CONSERVATION_RESIDUAL_TOL
from swarmbench.envs.base import EngineeringEnv, ForwardResult
from swarmbench.state.models import ModelState

REFERENCE_MISFIT_CAP: Final[float] = 0.030
REFERENCE_MISFIT_FLOOR: Final[float] = 1e-6
SATURATION_SUM_TOL: Final[float] = 1e-6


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


def is_verified_feasible(env: EngineeringEnv, state: ModelState, fwd: ForwardResult) -> bool:
    """Return True iff `state` and `fwd` satisfy all observable static and dynamic invariants."""
    if not fwd.all_finite or not fwd.dynamic_bounds_ok:
        return False
    if not math.isfinite(fwd.mass_residual) or fwd.mass_residual >= CONSERVATION_RESIDUAL_TOL:
        return False
    if fwd.energy_residual is not None and (
        not math.isfinite(fwd.energy_residual) or fwd.energy_residual >= CONSERVATION_RESIDUAL_TOL
    ):
        return False
    if fwd.active_node_count != fwd.expected_node_count:
        return False
    if fwd.saturation_sum_error > SATURATION_SUM_TOL:
        return False
    for qk, (lo, hi) in env.static_bounds().items():
        section, key = qk.split(".", 1)
        val = state.params.get(key) if section == "params" else state.controls.get(key)
        if val is None or val < lo or val > hi:
            return False
    return True


@dataclass(frozen=True, slots=True)
class _VerifiedObservation:
    tag: str
    state: ModelState
    state_hash: str
    calibration_misfit: float
    operating_objective: float
    scalar_objective: float
    zero_severity: bool


class BestVerifiedTracker:
    """Shared observable best-verified-state tracker (zero-severity latch, 0.030 cap, >= rescan).

    Note: This rule originated on the MAS-Guided side (Task 21) to handle partially defective
    initial reference states during multi-fault repair; Task 24 shares one identical
    implementation across SASArm and MASGuidedArm so selection rules cannot diverge.
    """

    def __init__(self, env: EngineeringEnv) -> None:
        self._env = env
        self._ref_misfit: float | None = None
        self._ref_operating: float = 0.0
        self._ref_is_zero_severity: bool = False
        self._best_state: ModelState | None = None
        self._best_tag: str | None = None
        self._best_progress: float = float("-inf")
        self._best_misfit: float | None = None
        self._history: list[_VerifiedObservation] = []
        self._seen_tag_hashes: set[tuple[str, str]] = set()

    @property
    def ref_misfit(self) -> float | None:
        return self._ref_misfit

    @property
    def ref_operating(self) -> float:
        return self._ref_operating

    @property
    def ref_is_zero_severity(self) -> bool:
        return self._ref_is_zero_severity

    @property
    def best_state(self) -> ModelState | None:
        return self._best_state

    @property
    def best_tag(self) -> str | None:
        return self._best_tag

    @property
    def best_progress(self) -> float:
        return self._best_progress

    @property
    def best_misfit(self) -> float | None:
        return self._best_misfit

    def progress_for(
        self,
        calibration_misfit: float,
        operating_objective: float,
        scalar_objective: float,
    ) -> float:
        eff_ref_m = min(
            max(
                self._ref_misfit if self._ref_misfit is not None else calibration_misfit,
                REFERENCE_MISFIT_FLOOR,
            ),
            REFERENCE_MISFIT_CAP,
        )
        return observable_progress_score(
            calibration_misfit,
            operating_objective,
            scalar_objective,
            ref_misfit=eff_ref_m,
            ref_operating=self._ref_operating,
        )

    def observe(
        self,
        state: ModelState,
        fwd: ForwardResult,
        *,
        tag: str | None = None,
    ) -> bool:
        """Record a billed verification result; return True iff state is verified-feasible."""
        if not is_verified_feasible(self._env, state, fwd):
            return False

        sh = state.state_hash()
        eff_tag = tag if tag is not None else sh
        mv = float(fwd.calibration_misfit)
        ov = float(fwd.operating_objective)
        jv = float(fwd.scalar_objective)
        zero_sev = sum(self._env.branch_invariant_severity(state, fwd).values()) == 0.0

        obs_key = (eff_tag, sh)
        if obs_key not in self._seen_tag_hashes:
            self._seen_tag_hashes.add(obs_key)
            self._history.append(
                _VerifiedObservation(
                    tag=eff_tag,
                    state=state,
                    state_hash=sh,
                    calibration_misfit=mv,
                    operating_objective=ov,
                    scalar_objective=jv,
                    zero_severity=zero_sev,
                )
            )

        if self._ref_misfit is None or (zero_sev and not self._ref_is_zero_severity):
            self._ref_misfit = mv
            self._ref_operating = ov
            self._ref_is_zero_severity = zero_sev
            self._best_state = None
            self._best_tag = None
            self._best_progress = float("-inf")
            self._best_misfit = None
            for item in self._history:
                if zero_sev and not item.zero_severity:
                    continue
                p_r = self.progress_for(
                    item.calibration_misfit,
                    item.operating_objective,
                    item.scalar_objective,
                )
                if self._best_state is None or p_r >= self._best_progress:
                    self._best_state = item.state
                    self._best_tag = item.tag
                    self._best_progress = p_r
                    self._best_misfit = item.calibration_misfit
            return True

        if self._ref_is_zero_severity and not zero_sev:
            return True

        p_val = self.progress_for(mv, ov, jv)
        if self._best_state is None or p_val >= self._best_progress:
            self._best_state = state
            self._best_tag = eff_tag
            self._best_progress = p_val
            self._best_misfit = mv
        return True
