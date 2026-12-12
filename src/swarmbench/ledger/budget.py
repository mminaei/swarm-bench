from __future__ import annotations

import math
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from swarmbench.config import (
    SOLVER_UNIT_ADJOINT,
    SOLVER_UNIT_COARSE,
    SOLVER_UNIT_FORWARD,
    BudgetCap,
    ExecutionMode,
)
from swarmbench.ledger.models import (
    BudgetExhaustedError,
    EntryKind,
    LedgerAccountingError,
    LedgerEntry,
    LLMRefusalRecord,
    LLMReservation,
    SolverOpKind,
    SolverReservation,
    TokenUsage,
)
from swarmbench.ledger.pricing import PricingTable

_SOLVER_OP_WEIGHTS: dict[SolverOpKind, Decimal] = {
    SolverOpKind.FORWARD: Decimal(str(SOLVER_UNIT_FORWARD)),
    SolverOpKind.ADJOINT: Decimal(str(SOLVER_UNIT_ADJOINT)),
    SolverOpKind.COARSE: Decimal(str(SOLVER_UNIT_COARSE)),
}


def _validate_non_negative_float(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise LedgerAccountingError(f"{field_name} must be finite and >= 0, got {value!r}")


@dataclass(frozen=True, slots=True)
class BudgetSnapshot:
    max_usd: float
    spent_usd: float
    reserved_usd: float
    remaining_usd: float
    max_solver_units: float
    spent_solver_units: float
    reserved_solver_units: float
    remaining_solver_units: float
    total_llm_calls: int
    total_solver_calls: int
    total_tokens_uncached: int
    total_tokens_cached: int
    total_tokens_output: int
    total_tokens_thinking: int
    coordination_tokens: int
    overdraft_detected: bool
    real_api_spend_usd: float
    last_refusal: LLMRefusalRecord | None = None
    stranded_usd_at_stop: float = 0.0
    stranded_su_at_stop: float = 0.0


class BudgetLedger:
    """Thread-safe, fail-closed central budget controller for one run."""

    def __init__(
        self,
        cap: BudgetCap,
        pricing: PricingTable,
        execution_mode: ExecutionMode,
        ledger_path: Path | None = None,
    ) -> None:
        self._cap = cap
        self._pricing = pricing
        self._execution_mode = execution_mode
        self._ledger_path = ledger_path
        if self._ledger_path is not None:
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._max_usd_dec = Decimal(str(cap.max_usd))
        self._max_su_dec = Decimal(str(cap.max_solver_units))
        self._spent_usd = Decimal("0")
        self._reserved_usd = Decimal("0")
        self._spent_su = Decimal("0")
        self._reserved_su = Decimal("0")

        self._active_llm: dict[str, tuple[LLMReservation, Decimal]] = {}
        self._active_solver: dict[str, tuple[SolverReservation, Decimal]] = {}

        self._entries: list[LedgerEntry] = []
        self._seq = 0
        self._total_llm_calls = 0
        self._total_solver_calls = 0
        self._total_tokens_uncached = 0
        self._total_tokens_cached = 0
        self._total_tokens_output = 0
        self._total_tokens_thinking = 0
        self._coordination_tokens = 0
        self._overdraft_detected = False
        self._branch_solver_units: dict[str, Decimal] = {}
        self._last_refusal: LLMRefusalRecord | None = None
        self._ended_on_refusal = False

    @property
    def pricing(self) -> PricingTable:
        return self._pricing

    @property
    def cap(self) -> BudgetCap:
        return self._cap

    @property
    def execution_mode(self) -> ExecutionMode:
        return self._execution_mode

    def reserve_llm(
        self,
        *,
        model_id: str,
        max_input_tokens_uncached: int,
        min_input_tokens_cached: int = 0,
        max_output_tokens: int,
        max_thinking_tokens: int = 0,
        agent_id: str,
        branch_id: str,
        role: str,
        is_coordination: bool = False,
    ) -> LLMReservation:
        """Atomically reserve worst-case USD cost before dispatching an LLM call."""
        worst_case_usage = TokenUsage(
            input_tokens_uncached=max_input_tokens_uncached,
            input_tokens_cached=min_input_tokens_cached,
            output_tokens=max_output_tokens,
            thinking_tokens=max_thinking_tokens,
        )
        cost_dec = self._pricing.compute_cost_decimal(model_id, worst_case_usage)

        with self._lock:
            if self._overdraft_detected:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(cost_dec),
                    available=0.0,
                    cap=float(self._max_usd_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
            available_dec = self._max_usd_dec - self._spent_usd - self._reserved_usd
            if cost_dec > available_dec:
                avail_float = float(max(Decimal("0"), available_dec))
                self._record_refusal(
                    LLMRefusalRecord(
                        requested_usd=float(cost_dec),
                        available_usd=avail_float,
                        cap_usd=float(self._max_usd_dec),
                        agent_id=agent_id,
                        branch_id=branch_id,
                        role=role,
                    )
                )
                raise BudgetExhaustedError(
                    resource="usd",
                    requested=float(cost_dec),
                    available=avail_float,
                    cap=float(self._max_usd_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )

            reservation_id = uuid.uuid4().hex
            reservation = LLMReservation(
                reservation_id=reservation_id,
                model_id=model_id,
                reserved_usd=float(cost_dec),
                agent_id=agent_id,
                branch_id=branch_id,
                role=role,
                is_coordination=is_coordination,
            )
            self._reserved_usd += cost_dec
            self._active_llm[reservation_id] = (reservation, cost_dec)
            return reservation

    def settle_llm(
        self,
        reservation: LLMReservation,
        usage: TokenUsage,
        *,
        latency_s: float,
        call_id: str | None = None,
        coordination_subtokens: int | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        """Settle an active LLM reservation to actual usage, releasing unused reserve."""
        _validate_non_negative_float(latency_s, "latency_s")
        if coordination_subtokens is None:
            coord_tokens = usage.total_tokens if reservation.is_coordination else 0
        else:
            if (
                isinstance(coordination_subtokens, bool)
                or not isinstance(coordination_subtokens, int)
                or coordination_subtokens < 0
                or coordination_subtokens > usage.total_tokens
            ):
                raise LedgerAccountingError(
                    f"coordination_subtokens must be in [0, {usage.total_tokens}], "
                    f"got {coordination_subtokens!r}"
                )
            coord_tokens = coordination_subtokens

        actual_dec = self._pricing.compute_cost_decimal(reservation.model_id, usage)

        with self._lock:
            active = self._active_llm.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    f"Unknown or already settled LLM reservation: {reservation.reservation_id!r}"
                )
            _, reserved_dec = active
            self._reserved_usd -= reserved_dec
            self._spent_usd += actual_dec

            overdraft = self._spent_usd > self._max_usd_dec
            if overdraft:
                self._overdraft_detected = True

            self._seq += 1
            self._total_llm_calls += 1
            self._total_tokens_uncached += usage.input_tokens_uncached
            self._total_tokens_cached += usage.input_tokens_cached
            self._total_tokens_output += usage.output_tokens
            self._total_tokens_thinking += usage.thinking_tokens
            self._coordination_tokens += coord_tokens
            if (
                self._last_refusal is not None
                and reservation.agent_id == self._last_refusal.agent_id
            ):
                self._ended_on_refusal = False

            entry = LedgerEntry(
                seq=self._seq,
                entry_id=uuid.uuid4().hex,
                timestamp_utc=datetime.now(UTC).isoformat(),
                kind=EntryKind.LLM_CALL,
                agent_id=reservation.agent_id,
                branch_id=reservation.branch_id,
                role=reservation.role,
                model_id=reservation.model_id,
                input_tokens_uncached=usage.input_tokens_uncached,
                input_tokens_cached=usage.input_tokens_cached,
                output_tokens=usage.output_tokens,
                thinking_tokens=usage.thinking_tokens,
                usd_cost=float(actual_dec),
                is_coordination=reservation.is_coordination,
                coordination_tokens=coord_tokens,
                latency_s=latency_s,
                call_id=call_id,
                overdraft_detected=overdraft,
                metadata=dict(metadata) if metadata else {},
            )
            self._record_entry(entry)

            if overdraft:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(actual_dec),
                    available=0.0,
                    cap=float(self._max_usd_dec),
                    agent_id=reservation.agent_id,
                    branch_id=reservation.branch_id,
                    role=reservation.role,
                )
            return entry

    def cancel_llm_reservation(self, reservation: LLMReservation) -> None:
        """Release a reservation ONLY if the call was never sent."""
        with self._lock:
            active = self._active_llm.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    f"Unknown or already settled LLM reservation: {reservation.reservation_id!r}"
                )
            _, reserved_dec = active
            self._reserved_usd -= reserved_dec

    def reserve_solver(
        self,
        *,
        op_kind: SolverOpKind,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> SolverReservation:
        """Atomically reserve exact solver units (1.0 / 1.5 / 0.25) before a solve."""
        units_dec = _SOLVER_OP_WEIGHTS[op_kind]
        with self._lock:
            if self._overdraft_detected:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(units_dec),
                    available=0.0,
                    cap=float(self._max_su_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
            available_dec = self._max_su_dec - self._spent_su - self._reserved_su
            if units_dec > available_dec:
                raise BudgetExhaustedError(
                    resource="solver_units",
                    requested=float(units_dec),
                    available=float(max(Decimal("0"), available_dec)),
                    cap=float(self._max_su_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )

            reservation_id = uuid.uuid4().hex
            reservation = SolverReservation(
                reservation_id=reservation_id,
                op_kind=op_kind,
                reserved_solver_units=float(units_dec),
                agent_id=agent_id,
                branch_id=branch_id,
                role=role,
            )
            self._reserved_su += units_dec
            self._active_solver[reservation_id] = (reservation, units_dec)
            return reservation

    def settle_solver(
        self,
        reservation: SolverReservation,
        *,
        wall_time_s: float,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        """Finalize a solver reservation and append a canonical record to ledger.jsonl."""
        _validate_non_negative_float(wall_time_s, "wall_time_s")
        with self._lock:
            active = self._active_solver.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    "Unknown or already settled solver reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, units_dec = active
            self._reserved_su -= units_dec
            self._spent_su += units_dec

            self._seq += 1
            self._total_solver_calls += 1
            prev_branch = self._branch_solver_units.get(reservation.branch_id, Decimal("0"))
            self._branch_solver_units[reservation.branch_id] = prev_branch + units_dec

            entry = LedgerEntry(
                seq=self._seq,
                entry_id=uuid.uuid4().hex,
                timestamp_utc=datetime.now(UTC).isoformat(),
                kind=EntryKind.SOLVER_CALL,
                agent_id=reservation.agent_id,
                branch_id=reservation.branch_id,
                role=reservation.role,
                solver_op=reservation.op_kind,
                solver_units=float(units_dec),
                wall_time_s=wall_time_s,
                overdraft_detected=self._overdraft_detected,
                metadata=dict(metadata) if metadata else {},
            )
            self._record_entry(entry)
            return entry

    def cancel_solver_reservation(self, reservation: SolverReservation) -> None:
        """Release a solver reservation ONLY if the call was never executed."""
        with self._lock:
            active = self._active_solver.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    "Unknown or already settled solver reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, units_dec = active
            self._reserved_su -= units_dec

    def _record_refusal(self, refusal: LLMRefusalRecord) -> None:
        self._last_refusal = refusal
        self._ended_on_refusal = True

    def finalize_stop(self, *, ended_on_refusal: bool) -> None:
        """Align terminal refusal state with the run's final stop classification."""
        with self._lock:
            self._ended_on_refusal = ended_on_refusal and (self._last_refusal is not None)

    def _record_entry(self, entry: LedgerEntry) -> None:
        self._entries.append(entry)
        if self._ledger_path is not None:
            with self._ledger_path.open("a", encoding="utf-8") as f:
                f.write(entry.to_json_line() + "\n")
                f.flush()

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            rem_usd = max(Decimal("0"), self._max_usd_dec - self._spent_usd - self._reserved_usd)
            rem_su = max(Decimal("0"), self._max_su_dec - self._spent_su - self._reserved_su)
            real_spend = (
                float(self._spent_usd)
                if self._execution_mode == ExecutionMode.LIVE_LLM_MEASURED
                else 0.0
            )
            stranded_usd = float(rem_usd) if self._ended_on_refusal else 0.0
            stranded_su = float(rem_su) if self._ended_on_refusal else 0.0
            return BudgetSnapshot(
                max_usd=float(self._max_usd_dec),
                spent_usd=float(self._spent_usd),
                reserved_usd=float(self._reserved_usd),
                remaining_usd=float(rem_usd),
                max_solver_units=float(self._max_su_dec),
                spent_solver_units=float(self._spent_su),
                reserved_solver_units=float(self._reserved_su),
                remaining_solver_units=float(rem_su),
                total_llm_calls=self._total_llm_calls,
                total_solver_calls=self._total_solver_calls,
                total_tokens_uncached=self._total_tokens_uncached,
                total_tokens_cached=self._total_tokens_cached,
                total_tokens_output=self._total_tokens_output,
                total_tokens_thinking=self._total_tokens_thinking,
                coordination_tokens=self._coordination_tokens,
                overdraft_detected=self._overdraft_detected,
                real_api_spend_usd=real_spend,
                last_refusal=self._last_refusal,
                stranded_usd_at_stop=stranded_usd,
                stranded_su_at_stop=stranded_su,
            )

    def entries(self) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def solver_units_by_branch(self) -> dict[str, float]:
        with self._lock:
            return {k: float(v) for k, v in self._branch_solver_units.items()}

    def coordination_token_share(self) -> float:
        """Return coordination_tokens / total_tokens (0.0 if total_tokens == 0)."""
        with self._lock:
            total = (
                self._total_tokens_uncached
                + self._total_tokens_cached
                + self._total_tokens_output
                + self._total_tokens_thinking
            )
            if total == 0:
                return 0.0
            return self._coordination_tokens / total

    def scoped(self, sub_cap: BudgetCap) -> ScopedBudgetLedger:
        """Return a thread-safe ScopedBudgetLedger view enforcing local sub_cap
        before atomically delegating to this root BudgetLedger.
        """
        return ScopedBudgetLedger(root=self, sub_cap=sub_cap)


class ScopedBudgetLedger(BudgetLedger):
    """Thread-safe local budget view enforcing a branch/worker sub-cap on top of root."""

    def __init__(self, root: BudgetLedger, sub_cap: BudgetCap) -> None:
        # Bypass parent file creation; delegate lock and ledger writes to root.
        self._root = root
        self._cap = sub_cap
        self._pricing = root._pricing
        self._execution_mode = root._execution_mode
        self._ledger_path = None
        self._lock = root._lock
        self._max_usd_dec = Decimal(str(sub_cap.max_usd))
        self._max_su_dec = Decimal(str(sub_cap.max_solver_units))
        self._spent_usd = Decimal("0")
        self._reserved_usd = Decimal("0")
        self._spent_su = Decimal("0")
        self._reserved_su = Decimal("0")
        self._active_llm = {}
        self._active_solver = {}
        self._entries = []
        self._seq = 0
        self._total_llm_calls = 0
        self._total_solver_calls = 0
        self._total_tokens_uncached = 0
        self._total_tokens_cached = 0
        self._total_tokens_output = 0
        self._total_tokens_thinking = 0
        self._coordination_tokens = 0
        self._overdraft_detected = False
        self._branch_solver_units = {}
        self._last_refusal = None
        self._ended_on_refusal = False

    def reserve_llm(
        self,
        *,
        model_id: str,
        max_input_tokens_uncached: int,
        min_input_tokens_cached: int = 0,
        max_output_tokens: int,
        max_thinking_tokens: int = 0,
        agent_id: str,
        branch_id: str,
        role: str,
        is_coordination: bool = False,
    ) -> LLMReservation:
        worst_case_usage = TokenUsage(
            input_tokens_uncached=max_input_tokens_uncached,
            input_tokens_cached=min_input_tokens_cached,
            output_tokens=max_output_tokens,
            thinking_tokens=max_thinking_tokens,
        )
        cost_dec = self._pricing.compute_cost_decimal(model_id, worst_case_usage)

        with self._lock:
            if self._overdraft_detected or self._root._overdraft_detected:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(cost_dec),
                    available=0.0,
                    cap=float(self._max_usd_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
            local_avail = self._max_usd_dec - self._spent_usd - self._reserved_usd
            if cost_dec > local_avail:
                avail_float = float(max(Decimal("0"), local_avail))
                refusal = LLMRefusalRecord(
                    requested_usd=float(cost_dec),
                    available_usd=avail_float,
                    cap_usd=float(self._max_usd_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
                self._record_refusal(refusal)
                raise BudgetExhaustedError(
                    resource="usd",
                    requested=float(cost_dec),
                    available=avail_float,
                    cap=float(self._max_usd_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )

            try:
                reservation = self._root.reserve_llm(
                    model_id=model_id,
                    max_input_tokens_uncached=max_input_tokens_uncached,
                    min_input_tokens_cached=min_input_tokens_cached,
                    max_output_tokens=max_output_tokens,
                    max_thinking_tokens=max_thinking_tokens,
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                    is_coordination=is_coordination,
                )
            except BudgetExhaustedError:
                if self._root._last_refusal is not None:
                    self._record_refusal(self._root._last_refusal)
                raise
            self._reserved_usd += cost_dec
            self._active_llm[reservation.reservation_id] = (reservation, cost_dec)
            return reservation

    def settle_llm(
        self,
        reservation: LLMReservation,
        usage: TokenUsage,
        *,
        latency_s: float,
        call_id: str | None = None,
        coordination_subtokens: int | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        actual_dec = self._pricing.compute_cost_decimal(reservation.model_id, usage)
        with self._lock:
            active = self._active_llm.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    f"Unknown or already settled scoped LLM reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, reserved_dec = active
            self._reserved_usd -= reserved_dec
            self._spent_usd += actual_dec
            local_overdraft = self._spent_usd > self._max_usd_dec
            if local_overdraft:
                self._overdraft_detected = True

            entry = self._root.settle_llm(
                reservation,
                usage,
                latency_s=latency_s,
                call_id=call_id,
                coordination_subtokens=coordination_subtokens,
                metadata=metadata,
            )
            self._total_llm_calls += 1
            self._total_tokens_uncached += usage.input_tokens_uncached
            self._total_tokens_cached += usage.input_tokens_cached
            self._total_tokens_output += usage.output_tokens
            self._total_tokens_thinking += usage.thinking_tokens
            self._coordination_tokens += entry.coordination_tokens
            if (
                self._last_refusal is not None
                and reservation.agent_id == self._last_refusal.agent_id
            ):
                self._ended_on_refusal = False
            self._entries.append(entry)

            if local_overdraft:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(actual_dec),
                    available=0.0,
                    cap=float(self._max_usd_dec),
                    agent_id=reservation.agent_id,
                    branch_id=reservation.branch_id,
                    role=reservation.role,
                )
            return entry

    def cancel_llm_reservation(self, reservation: LLMReservation) -> None:
        with self._lock:
            active = self._active_llm.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    f"Unknown or already settled scoped LLM reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, reserved_dec = active
            self._reserved_usd -= reserved_dec
            self._root.cancel_llm_reservation(reservation)

    def reserve_solver(
        self,
        *,
        op_kind: SolverOpKind,
        agent_id: str,
        branch_id: str,
        role: str,
    ) -> SolverReservation:
        units_dec = _SOLVER_OP_WEIGHTS[op_kind]
        with self._lock:
            if self._overdraft_detected or self._root._overdraft_detected:
                raise BudgetExhaustedError(
                    resource="overdraft_post_settle",
                    requested=float(units_dec),
                    available=0.0,
                    cap=float(self._max_su_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
            local_avail = self._max_su_dec - self._spent_su - self._reserved_su
            if units_dec > local_avail:
                raise BudgetExhaustedError(
                    resource="solver_units",
                    requested=float(units_dec),
                    available=float(max(Decimal("0"), local_avail)),
                    cap=float(self._max_su_dec),
                    agent_id=agent_id,
                    branch_id=branch_id,
                    role=role,
                )
            reservation = self._root.reserve_solver(
                op_kind=op_kind,
                agent_id=agent_id,
                branch_id=branch_id,
                role=role,
            )
            self._reserved_su += units_dec
            self._active_solver[reservation.reservation_id] = (reservation, units_dec)
            return reservation

    def settle_solver(
        self,
        reservation: SolverReservation,
        *,
        wall_time_s: float,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> LedgerEntry:
        with self._lock:
            active = self._active_solver.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    "Unknown or already settled scoped solver reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, units_dec = active
            self._reserved_su -= units_dec
            self._spent_su += units_dec
            entry = self._root.settle_solver(
                reservation,
                wall_time_s=wall_time_s,
                metadata=metadata,
            )
            self._total_solver_calls += 1
            prev = self._branch_solver_units.get(reservation.branch_id, Decimal("0"))
            self._branch_solver_units[reservation.branch_id] = prev + units_dec
            self._entries.append(entry)
            return entry

    def cancel_solver_reservation(self, reservation: SolverReservation) -> None:
        with self._lock:
            active = self._active_solver.pop(reservation.reservation_id, None)
            if active is None:
                raise LedgerAccountingError(
                    "Unknown or already settled scoped solver reservation: "
                    f"{reservation.reservation_id!r}"
                )
            _, units_dec = active
            self._reserved_su -= units_dec
            self._root.cancel_solver_reservation(reservation)

    def _record_refusal(self, refusal: LLMRefusalRecord) -> None:
        self._last_refusal = refusal
        self._ended_on_refusal = True
        self._root._record_refusal(refusal)

    def entries(self) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def scoped(self, sub_cap: BudgetCap) -> ScopedBudgetLedger:
        """Delegate nested scoping via root capped at the tighter sub_cap."""
        return ScopedBudgetLedger(root=self, sub_cap=sub_cap)
