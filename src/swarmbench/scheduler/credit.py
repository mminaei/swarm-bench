from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from swarmbench.ledger.budget import BudgetSnapshot

if TYPE_CHECKING:
    from swarmbench.scheduler.sensitivity import SensitivityReport


class BranchStatus(StrEnum):
    ACTIVE = "ACTIVE"
    CONVERGED = "CONVERGED"
    PLATEAUED = "PLATEAUED"
    TERMINATED_VIOLATIONS = "TERMINATED_VIOLATIONS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    sensitivity_weight: float = 0.70
    invariant_weight: float = 0.30
    diminishing_decay: float = 0.85
    sharpening_beta: float = 1.75
    min_cost_floor: float = 0.25
    convergence_norm_tol: float = 1e-3
    plateau_rel_gain_tol: float = 0.01
    plateau_patience: int = 2
    max_consecutive_rejections: int = 3
    round_budget_fraction: float = 0.35
    min_branch_solver_grant: float = 2.0
    min_branch_usd_grant: float = 0.005


@dataclass(slots=True)
class BranchLedgerState:
    branch_id: str
    status: BranchStatus = BranchStatus.ACTIVE
    sensitivity_norm: float = 0.0
    normalized_sensitivity: float = 0.0
    invariant_severity: float = 0.0
    rounds_allocated: int = 0
    cost_rounds: int = 0
    recent_rel_gains: list[float] = field(default_factory=list)
    consecutive_gate_rejections: int = 0
    total_usd_spent: float = 0.0
    total_solver_units_spent: float = 0.0
    last_avg_cost: float = 0.25
    last_priority_score: float = 0.0


@dataclass(frozen=True, slots=True)
class BranchGrant:
    branch_id: str
    max_usd: float
    max_solver_units: float
    priority_score: float
    share: float


@dataclass(frozen=True, slots=True)
class RoundAllocation:
    round_index: int
    grants: tuple[BranchGrant, ...]
    terminated_branches: dict[str, BranchStatus]
    total_usd_granted: float
    total_solver_units_granted: float


@dataclass(frozen=True, slots=True)
class BranchRoundOutcome:
    branch_id: str
    rel_objective_gain: float
    gate_accepted: bool
    usd_spent: float
    solver_units_spent: float


def _floor_quarter(val: float) -> float:
    return math.floor((val + 1e-12) / 0.25) * 0.25


class CreditScheduler:
    """Deterministic marginal-gain-per-credit branch scheduler."""

    def __init__(
        self,
        branch_ids: tuple[str, ...],
        config: SchedulerConfig | None = None,
    ) -> None:
        if not branch_ids:
            raise ValueError("branch_ids must not be empty")
        self._branch_ids = branch_ids
        self._config = config if config is not None else SchedulerConfig()
        self._states: dict[str, BranchLedgerState] = {
            bid: BranchLedgerState(
                branch_id=bid,
                last_avg_cost=self._config.min_cost_floor,
            )
            for bid in branch_ids
        }

    def update_signals(
        self,
        sensitivity: SensitivityReport,
        invariant_severity: dict[str, float],
    ) -> None:
        cfg = self._config
        for bid in self._branch_ids:
            st = self._states[bid]
            st.sensitivity_norm = max(0.0, float(sensitivity.branch_norms.get(bid, 0.0)))
            st.normalized_sensitivity = max(
                0.0, float(sensitivity.branch_normalized_weights.get(bid, 0.0))
            )
            st.invariant_severity = max(0.0, float(invariant_severity.get(bid, 0.0)))
            if (
                st.status == BranchStatus.ACTIVE
                and st.normalized_sensitivity < cfg.convergence_norm_tol
                and st.invariant_severity == 0.0
            ):
                st.status = BranchStatus.CONVERGED

    def record_round_outcomes(self, outcomes: tuple[BranchRoundOutcome, ...]) -> None:
        cfg = self._config
        for out in outcomes:
            st = self._states[out.branch_id]
            su = max(0.0, float(out.solver_units_spent))
            st.total_usd_spent += max(0.0, float(out.usd_spent))
            st.total_solver_units_spent += su
            st.rounds_allocated += 1
            if su > 0.0:
                st.cost_rounds += 1
            if out.gate_accepted:
                st.consecutive_gate_rejections = 0
                st.recent_rel_gains.append(float(out.rel_objective_gain))
            else:
                st.consecutive_gate_rejections += 1

            if st.consecutive_gate_rejections >= cfg.max_consecutive_rejections:
                st.status = BranchStatus.TERMINATED_VIOLATIONS
            elif (
                st.status == BranchStatus.ACTIVE
                and len(st.recent_rel_gains) >= cfg.plateau_patience
                and all(
                    g < cfg.plateau_rel_gain_tol
                    for g in st.recent_rel_gains[-cfg.plateau_patience :]
                )
                and st.invariant_severity == 0.0
            ):
                st.status = BranchStatus.PLATEAUED

    def branch_avg_cost(self, branch_id: str) -> float:
        """Return effective solver-unit cost average for a branch.

        Computed strictly from turns that actually spent solver units (at the merge
        gate). A funded branch whose turns all produced no patch (0.0 SU) cannot
        undercut patch-producing peers at min_cost_floor or lower its cost average.
        """
        cfg = self._config
        st = self._states[branch_id]
        if st.cost_rounds > 0:
            return max(st.total_solver_units_spent / st.cost_rounds, cfg.min_cost_floor)
        if st.rounds_allocated == 0:
            return cfg.min_cost_floor
        billed_peer_avgs = [
            max(s.total_solver_units_spent / s.cost_rounds, cfg.min_cost_floor)
            for s in self._states.values()
            if s.status == BranchStatus.ACTIVE and s.cost_rounds > 0
        ]
        peer_floor = max(billed_peer_avgs) if billed_peer_avgs else max(1.0, cfg.min_cost_floor)
        return max(st.last_avg_cost, peer_floor)

    def allocate_round(
        self,
        round_index: int,
        snapshot: BudgetSnapshot,
        *,
        reserve_usd_for_overhead: float = 0.0,
        reserve_solver_for_sensitivity: float = 0.0,
    ) -> RoundAllocation:
        cfg = self._config
        avail_usd = max(0.0, snapshot.remaining_usd - reserve_usd_for_overhead)
        avail_su = max(0.0, snapshot.remaining_solver_units - reserve_solver_for_sensitivity)

        terminated = {
            bid: self._states[bid].status
            for bid in self._branch_ids
            if self._states[bid].status != BranchStatus.ACTIVE
        }
        active = [
            self._states[bid]
            for bid in self._branch_ids
            if self._states[bid].status == BranchStatus.ACTIVE
        ]

        total_cap_su = snapshot.spent_solver_units + snapshot.remaining_solver_units
        scaled_min_su = min(
            cfg.min_branch_solver_grant,
            max(1.25, _floor_quarter(0.10 * total_cap_su)),
        )
        effective_min_su = (
            scaled_min_su
            if avail_su >= 2.0 * scaled_min_su
            else (1.25 if avail_su >= 1.25 else 1.0)
        )
        if not active or avail_su < effective_min_su or avail_usd < cfg.min_branch_usd_grant:
            return RoundAllocation(
                round_index=round_index,
                grants=(),
                terminated_branches=terminated,
                total_usd_granted=0.0,
                total_solver_units_granted=0.0,
            )

        tight = (avail_su <= 2.0 * effective_min_su) or (
            avail_usd <= 2.0 * cfg.min_branch_usd_grant
        )
        tranche_frac = 1.0 if tight else cfg.round_budget_fraction
        tranche_usd = min(avail_usd, max(avail_usd * tranche_frac, cfg.min_branch_usd_grant))
        tranche_su = _floor_quarter(
            min(avail_su, max(avail_su * tranche_frac, effective_min_su))
        )

        inv_sum = sum(st.invariant_severity for st in active)
        priorities: dict[str, float] = {}
        for st in active:
            norm_inv = (st.invariant_severity / inv_sum) if inv_sum > 0.0 else 0.0
            avg_cost = self.branch_avg_cost(st.branch_id)
            st.last_avg_cost = avg_cost
            numerator = (
                cfg.sensitivity_weight * st.normalized_sensitivity
                + cfg.invariant_weight * norm_inv
            ) * (cfg.diminishing_decay**st.rounds_allocated)
            prio = numerator / avg_cost
            st.last_priority_score = prio
            priorities[st.branch_id] = prio

        # Rank active branches descending by priority, deterministic tie-break on branch_id
        kept = sorted(active, key=lambda s: (-priorities[s.branch_id], s.branch_id))

        while kept:
            powered = [max(priorities[s.branch_id], 1e-12) ** cfg.sharpening_beta for s in kept]
            pw_sum = sum(powered)
            shares = [pw / pw_sum for pw in powered]
            su_vals = [_floor_quarter(tranche_su * sh) for sh in shares]
            usd_vals = [tranche_usd * sh for sh in shares]

            # Drop lowest-priority branch if below viable grant threshold
            if su_vals[-1] < effective_min_su or usd_vals[-1] < cfg.min_branch_usd_grant:
                kept.pop()
                continue
            break

        if not kept:
            return RoundAllocation(
                round_index=round_index,
                grants=(),
                terminated_branches=terminated,
                total_usd_granted=0.0,
                total_solver_units_granted=0.0,
            )

        powered = [max(priorities[s.branch_id], 1e-12) ** cfg.sharpening_beta for s in kept]
        pw_sum = sum(powered)
        shares = [pw / pw_sum for pw in powered]
        su_vals = [_floor_quarter(tranche_su * sh) for sh in shares]
        rem_su = _floor_quarter(max(0.0, tranche_su - sum(su_vals)))
        if rem_su > 0.0:
            su_vals[0] += rem_su

        usd_vals = [math.floor((tranche_usd * sh) * 1e9) / 1e9 for sh in shares]
        rem_usd = max(0.0, math.floor((tranche_usd - sum(usd_vals)) * 1e9) / 1e9)
        if rem_usd > 0.0 and sum(usd_vals) + rem_usd <= avail_usd:
            usd_vals[0] += rem_usd

        grants = tuple(
            BranchGrant(
                branch_id=st.branch_id,
                max_usd=usd_vals[i],
                max_solver_units=su_vals[i],
                priority_score=priorities[st.branch_id],
                share=shares[i],
            )
            for i, st in enumerate(kept)
        )
        return RoundAllocation(
            round_index=round_index,
            grants=grants,
            terminated_branches=terminated,
            total_usd_granted=sum(g.max_usd for g in grants),
            total_solver_units_granted=sum(g.max_solver_units for g in grants),
        )

    def active_branches(self) -> tuple[str, ...]:
        return tuple(
            bid for bid in self._branch_ids if self._states[bid].status == BranchStatus.ACTIVE
        )

    def states(self) -> dict[str, BranchLedgerState]:
        return dict(self._states)

    def top_half_solver_share(self, initial_sensitivity: SensitivityReport) -> float:
        ranked = sorted(
            self._branch_ids,
            key=lambda bid: (-initial_sensitivity.branch_norms.get(bid, 0.0), bid),
        )
        top_k = math.ceil(len(ranked) / 2)
        top_ids = set(ranked[:top_k])
        total = sum(self._states[bid].total_solver_units_spent for bid in self._branch_ids)
        if total <= 0.0:
            return 0.0
        top_spent = sum(self._states[bid].total_solver_units_spent for bid in top_ids)
        return top_spent / total
