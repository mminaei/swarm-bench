from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from swarmbench.config import CONSERVATION_RESIDUAL_TOL
from swarmbench.gates.models import GateDecision, GateRejection, RejectionCode
from swarmbench.gates.protocols import ReplayEvalOutput, ReplayEvaluator
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.state.diff import apply_patch_pure, get_qualified_value
from swarmbench.state.models import ModelState, StatePatch

DEFAULT_CLAIM_REL_TOL: float = 1e-4
DEFAULT_CLAIM_ABS_TOL: float = 1e-6
SATURATION_SUM_TOL: float = 1e-6


class MergeGate:
    """Deterministic physical & anti-self-deception verification gate."""

    def __init__(
        self,
        evaluator: ReplayEvaluator,
        ledger: BudgetLedger,
        *,
        audit_path: Path | None = None,
        conservation_tol: float = CONSERVATION_RESIDUAL_TOL,
        claim_rel_tol: float = DEFAULT_CLAIM_REL_TOL,
        claim_abs_tol: float = DEFAULT_CLAIM_ABS_TOL,
        require_claim_metrics: bool = False,
    ) -> None:
        self._evaluator = evaluator
        self._ledger = ledger
        self._audit_path = audit_path
        if self._audit_path is not None:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._conservation_tol = conservation_tol
        self._claim_rel_tol = claim_rel_tol
        self._claim_abs_tol = claim_abs_tol
        self._require_claim_metrics = require_claim_metrics
        self._clean_state_hashes: set[str] = set()
        self._head_eval_cache: dict[str, ReplayEvalOutput] = {}

    def _audit(self, decision: GateDecision) -> GateDecision:
        if self._audit_path is not None:
            with self._audit_path.open("a", encoding="utf-8") as f:
                f.write(decision.to_audit_json_line() + "\n")
                f.flush()
        return decision

    def check_static(
        self,
        candidate_state: ModelState,
        base_state: ModelState,
    ) -> tuple[GateRejection, ...]:
        """Zero-cost deterministic static invariant checks."""
        rejections: list[GateRejection] = []

        required = tuple(dict.fromkeys((*base_state.required_keys, *candidate_state.required_keys)))
        for qk in required:
            val = get_qualified_value(candidate_state, qk)
            if val is None or val == "":
                rejections.append(
                    GateRejection(
                        code=RejectionCode.SILENT_PARAM_DROP,
                        field=qk,
                        expected="present",
                        actual="missing",
                        magnitude=1.0,
                    )
                )

        for section_name, mapping in (
            ("params", candidate_state.params),
            ("controls", candidate_state.controls),
        ):
            for key, val in mapping.items():
                if not math.isfinite(val):
                    rejections.append(
                        GateRejection(
                            code=RejectionCode.INVARIANT_NON_FINITE,
                            field=f"{section_name}.{key}",
                            expected="finite",
                            actual="non_finite",
                            magnitude=1.0,
                        )
                    )

        for qk, (low, high) in self._evaluator.static_bounds().items():
            val = get_qualified_value(candidate_state, qk)
            if val is None or isinstance(val, bool) or not isinstance(val, int | float):
                continue
            fval = float(val)
            if fval < low:
                rejections.append(
                    GateRejection(
                        code=RejectionCode.INVARIANT_PHYSICAL_BOUNDS,
                        field=qk,
                        expected=f">={low}",
                        actual=fval,
                        magnitude=low - fval,
                    )
                )
            elif fval > high:
                rejections.append(
                    GateRejection(
                        code=RejectionCode.INVARIANT_PHYSICAL_BOUNDS,
                        field=qk,
                        expected=f"<={high}",
                        actual=fval,
                        magnitude=fval - high,
                    )
                )

        return tuple(rejections)

    def _reject_decision(
        self,
        patch: StatePatch,
        candidate_hash: str,
        rejections: tuple[GateRejection, ...],
        billed: float,
    ) -> GateDecision:
        return self._audit(
            GateDecision(
                accepted=False,
                patch_id=patch.patch_id,
                branch_id=patch.branch_id,
                agent_id=patch.agent_id,
                candidate_state_hash=candidate_hash,
                rejections=rejections,
                solver_units_billed=billed,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )
        )

    def _check_claims(
        self,
        claim_metrics: dict[str, float],
        actual_metrics: dict[str, float],
    ) -> list[GateRejection]:
        rejections: list[GateRejection] = []
        for key, claimed in sorted(claim_metrics.items()):
            if key not in actual_metrics:
                rejections.append(
                    GateRejection(
                        code=RejectionCode.CLAIM_MISMATCH,
                        field=key,
                        expected="present",
                        actual="missing",
                        magnitude=1.0,
                    )
                )
                continue
            actual = actual_metrics[key]
            diff = abs(claimed - actual)
            tol = max(self._claim_rel_tol * abs(actual), self._claim_abs_tol)
            if diff > tol:
                rejections.append(
                    GateRejection(
                        code=RejectionCode.CLAIM_MISMATCH,
                        field=key,
                        expected=actual,
                        actual=claimed,
                        magnitude=diff,
                    )
                )
        return rejections

    def _dynamic_rejections(
        self,
        out: ReplayEvalOutput,
    ) -> list[GateRejection]:
        rejections: list[GateRejection] = []
        if not out.all_finite:
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_NON_FINITE,
                    field="replay.finite",
                    expected="true",
                    actual="false",
                    magnitude=1.0,
                )
            )
        if out.active_node_count != out.expected_node_count:
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_PHYSICAL_BOUNDS,
                    field="active_node_count",
                    expected=float(out.expected_node_count),
                    actual=float(out.active_node_count),
                    magnitude=float(abs(out.expected_node_count - out.active_node_count)),
                )
            )
        if out.saturation_sum_error > SATURATION_SUM_TOL:
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_PHYSICAL_BOUNDS,
                    field="saturation_sum_error",
                    expected=f"<={SATURATION_SUM_TOL}",
                    actual=out.saturation_sum_error,
                    magnitude=out.saturation_sum_error,
                )
            )
        if not math.isfinite(out.mass_residual) or out.mass_residual >= self._conservation_tol:
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_MASS_BALANCE,
                    field="mass_residual",
                    expected=f"<{self._conservation_tol}",
                    actual=out.mass_residual if math.isfinite(out.mass_residual) else "non_finite",
                    magnitude=out.mass_residual if math.isfinite(out.mass_residual) else 1.0,
                )
            )
        if out.energy_residual is not None and (
            not math.isfinite(out.energy_residual)
            or out.energy_residual >= self._conservation_tol
        ):
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_ENERGY_BALANCE,
                    field="energy_residual",
                    expected=f"<{self._conservation_tol}",
                    actual=(
                        out.energy_residual
                        if math.isfinite(out.energy_residual)
                        else "non_finite"
                    ),
                    magnitude=(
                        out.energy_residual if math.isfinite(out.energy_residual) else 1.0
                    ),
                )
            )
        if not out.dynamic_bounds_ok:
            field_name = (
                out.dynamic_bound_violations[0]
                if out.dynamic_bound_violations
                else "dynamic_bounds"
            )
            rejections.append(
                GateRejection(
                    code=RejectionCode.INVARIANT_PHYSICAL_BOUNDS,
                    field=field_name,
                    expected="within_bounds",
                    actual="violated",
                    magnitude=float(max(1, len(out.dynamic_bound_violations))),
                )
            )
        return rejections

    def _allows_initial_fault_recovery(
        self,
        cand: ReplayEvalOutput,
        head: ReplayEvalOutput,
    ) -> bool:
        if (
            not cand.all_finite
            or cand.active_node_count != cand.expected_node_count
            or cand.saturation_sum_error > SATURATION_SUM_TOL
        ):
            return False
        head_clean = (
            head.mass_residual < self._conservation_tol
            and (head.energy_residual is None or head.energy_residual < self._conservation_tol)
            and head.dynamic_bounds_ok
        )
        if head_clean:
            return False

        if not set(cand.dynamic_bound_violations).issubset(set(head.dynamic_bound_violations)):
            return False
        if (
            head.mass_residual >= self._conservation_tol
            and cand.mass_residual > head.mass_residual + 1e-12
        ):
            return False
        if head.mass_residual < self._conservation_tol <= cand.mass_residual:
            return False
        if cand.energy_residual is not None:
            if head.energy_residual is None:
                if cand.energy_residual >= self._conservation_tol:
                    return False
            else:
                if (
                    head.energy_residual >= self._conservation_tol
                    and cand.energy_residual > head.energy_residual + 1e-12
                ):
                    return False
                if head.energy_residual < self._conservation_tol <= cand.energy_residual:
                    return False

        cleared_bound = len(cand.dynamic_bound_violations) < len(head.dynamic_bound_violations)
        improved_mass = (
            head.mass_residual >= self._conservation_tol
            and (
                cand.mass_residual < self._conservation_tol
                or cand.mass_residual <= 0.5 * head.mass_residual
            )
        )
        improved_energy = (
            cand.energy_residual is not None
            and head.energy_residual is not None
            and head.energy_residual >= self._conservation_tol
            and (
                cand.energy_residual < self._conservation_tol
                or cand.energy_residual <= 0.5 * head.energy_residual
            )
        )
        return cleared_bound or improved_mass or improved_energy

    def verify(
        self,
        candidate_state: ModelState,
        patch: StatePatch,
        base_state: ModelState,
        head_state: ModelState,
        is_auto_merge: bool,
    ) -> GateDecision:
        """Full deterministic verification pipeline matching TypedStateStore.GateFn."""
        cand_hash = candidate_state.state_hash()

        # Step 1 — Static invariants (0.0 SU)
        static_rej = self.check_static(candidate_state, base_state)
        if static_rej:
            return self._reject_decision(patch, cand_hash, static_rej, 0.0)

        # Step 2 — Stale claimed_state_hash guard (0.0 SU)
        pure_patched = apply_patch_pure(base_state, patch)
        if (
            patch.claimed_state_hash is not None
            and patch.claimed_state_hash != pure_patched.state_hash()
        ):
            rej = GateRejection(
                code=RejectionCode.CLAIM_MISMATCH,
                field="claimed_state_hash",
                expected=pure_patched.state_hash()[:16],
                actual=patch.claimed_state_hash[:16],
                magnitude=1.0,
            )
            return self._reject_decision(patch, cand_hash, (rej,), 0.0)

        if self._require_claim_metrics and not patch.claim_metrics:
            rej = GateRejection(
                code=RejectionCode.CLAIM_MISMATCH,
                field="claim_metrics",
                expected="non_empty",
                actual="empty",
                magnitude=1.0,
            )
            return self._reject_decision(patch, cand_hash, (rej,), 0.0)

        # Step 3 — Independent dynamic replay (1.0 SU)
        su_before = self._ledger.snapshot().spent_solver_units
        try:
            replay_out = self._evaluator.evaluate_for_gate(
                candidate_state,
                self._ledger,
                agent_id="merge_gate",
                branch_id=patch.branch_id,
                role="merge_gate",
            )
        except BudgetExhaustedError as exc:
            billed = self._ledger.snapshot().spent_solver_units - su_before
            rej = GateRejection(
                code=RejectionCode.BUDGET_EXHAUSTED,
                field=exc.resource,
                expected=f"<={exc.cap}",
                actual=exc.requested,
                magnitude=exc.requested,
            )
            return self._reject_decision(patch, cand_hash, (rej,), billed)

        dyn_rej = self._dynamic_rejections(replay_out)
        if dyn_rej:
            head_hash = head_state.state_hash()
            recovered = False
            if head_hash not in self._clean_state_hashes:
                head_out = self._head_eval_cache.get(head_hash)
                if head_out is None:
                    try:
                        head_out = self._evaluator.evaluate_for_gate(
                            head_state,
                            self._ledger,
                            agent_id="merge_gate",
                            branch_id=patch.branch_id,
                            role="merge_gate",
                        )
                        self._head_eval_cache[head_hash] = head_out
                    except BudgetExhaustedError as exc:
                        billed = self._ledger.snapshot().spent_solver_units - su_before
                        rej = GateRejection(
                            code=RejectionCode.BUDGET_EXHAUSTED,
                            field=exc.resource,
                            expected=f"<={exc.cap}",
                            actual=exc.requested,
                            magnitude=exc.requested,
                        )
                        return self._reject_decision(patch, cand_hash, (rej,), billed)
                recovered = self._allows_initial_fault_recovery(replay_out, head_out)
            if not recovered:
                billed = self._ledger.snapshot().spent_solver_units - su_before
                return self._reject_decision(patch, cand_hash, tuple(dyn_rej), billed)
        else:
            self._clean_state_hashes.add(cand_hash)

        # Step 4 — Anti-self-deception check (CLAIM_MISMATCH)
        if patch.claim_metrics:
            if not is_auto_merge:
                claim_rej = self._check_claims(patch.claim_metrics, replay_out.metrics)
            else:
                try:
                    pure_out = self._evaluator.evaluate_for_gate(
                        pure_patched,
                        self._ledger,
                        agent_id="merge_gate",
                        branch_id=patch.branch_id,
                        role="merge_gate",
                    )
                except BudgetExhaustedError as exc:
                    billed = self._ledger.snapshot().spent_solver_units - su_before
                    rej = GateRejection(
                        code=RejectionCode.BUDGET_EXHAUSTED,
                        field=exc.resource,
                        expected=f"<={exc.cap}",
                        actual=exc.requested,
                        magnitude=exc.requested,
                    )
                    return self._reject_decision(patch, cand_hash, (rej,), billed)
                claim_rej = self._check_claims(patch.claim_metrics, pure_out.metrics)

            if claim_rej:
                billed = self._ledger.snapshot().spent_solver_units - su_before
                return self._reject_decision(patch, cand_hash, tuple(claim_rej), billed)

        # Step 5 — Compute replay_hash and audit
        billed = self._ledger.snapshot().spent_solver_units - su_before
        metrics_json = json.dumps(
            replay_out.metrics,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        replay_hash = hashlib.sha256((cand_hash + metrics_json).encode("utf-8")).hexdigest()
        decision = GateDecision(
            accepted=True,
            patch_id=patch.patch_id,
            branch_id=patch.branch_id,
            agent_id=patch.agent_id,
            candidate_state_hash=cand_hash,
            replay_hash=replay_hash,
            verified_metrics=dict(replay_out.metrics),
            rejections=(),
            solver_units_billed=billed,
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        return self._audit(decision)
