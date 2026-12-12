from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Literal

from swarmbench.arms.base import (
    MERGE_GATE_RESERVE_SU,
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    StopReason,
    persist_arm_artifacts,
    summarize_ledger_shares,
)
from swarmbench.arms.mas_typed_gate import (
    commit_branch_proposals_deterministically,
    proposal_commit_priority_bucket,
    run_typed_worker_branch,
)
from swarmbench.arms.sas import observable_progress_score
from swarmbench.arms.turns import (
    NO_PROGRESS_PLATEAU_ROUNDS,
    BoundedLLMClient,
    LLMCallBackstopError,
    budget_exhausted_stop_reason,
)
from swarmbench.config import CONSERVATION_RESIDUAL_TOL, ArmName, BudgetCap
from swarmbench.envs.base import AdjointDisabledError, EngineeringEnv, ForwardResult
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage
from swarmbench.scheduler.credit import (
    BranchRoundOutcome,
    BranchStatus,
    CreditScheduler,
    RoundAllocation,
    SchedulerConfig,
)
from swarmbench.scheduler.sensitivity import (
    SensitivityEngine,
    SensitivityReport,
    SensitivityTier,
    Tier2Method,
    reproject_sensitivity_report,
)
from swarmbench.state.models import ModelState, PatchOpKind
from swarmbench.state.store import TypedStateStore

_ = NO_PROGRESS_PLATEAU_ROUNDS


def _all_branches_covered(
    branch_ids: tuple[str, ...],
    funded_branches: set[str],
    active_branch_ids: tuple[str, ...],
) -> bool:
    """Return True when every branch has been funded at least once or is terminal."""
    active_set = set(active_branch_ids)
    return all(bid in funded_branches or bid not in active_set for bid in branch_ids)


class MASGuidedArm(ArmRunner):
    """Arm D: TypedStateStore + billed MergeGate + SensitivityEngine (T1/T2) + CreditScheduler."""

    def __init__(
        self,
        *,
        sensitivity_tier: SensitivityTier = SensitivityTier.TIER_1_ADJOINT,
        tier2_method: Tier2Method = Tier2Method.COARSE_FD,
        scheduler_config: SchedulerConfig | None = None,
        recompute_interval: int = 3,
    ) -> None:
        self._sensitivity_tier = sensitivity_tier
        self._tier2_method = tier2_method
        self._has_custom_scheduler_config = scheduler_config is not None
        self._scheduler_config = (
            scheduler_config
            if scheduler_config is not None
            else SchedulerConfig(
                sharpening_beta=2.75,
                min_branch_solver_grant=5.0,
                min_branch_usd_grant=0.015,
                plateau_rel_gain_tol=0.002,
            )
        )
        self._recompute_interval = max(1, recompute_interval)

    def run(
        self,
        env: EngineeringEnv,
        llm: LLMClient,
        ledger: BudgetLedger,
        config: ArmConfig,
    ) -> ArmRunResult:
        if (
            self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT
            and not env.exact_adjoint_enabled
        ):
            raise AdjointDisabledError(
                "MASGuidedArm(TIER_1_ADJOINT) requires env.exact_adjoint_enabled=True"
            )

        t0 = time.perf_counter()
        sim_wall_time_s = 0.0
        commits_path = (config.run_dir / "commits.jsonl") if config.run_dir is not None else None
        audit_path = (config.run_dir / "gate_audit.jsonl") if config.run_dir is not None else None

        store = TypedStateStore(
            env.initial_state(),
            commits_path=commits_path,
            allow_disjoint_auto_merge=True,
        )
        branches = env.branches()
        branch_ids = tuple(b.branch_id for b in branches)
        branch_by_id = {b.branch_id: b for b in branches}

        sens_engine = SensitivityEngine(
            tier=self._sensitivity_tier,
            tier2_method=self._tier2_method,
            seed=env.seed,
        )
        scheduler = CreditScheduler(branch_ids=branch_ids, config=self._scheduler_config)

        thread_histories: dict[str, list[ChatMessage]] = {bid: [] for bid in branch_ids}
        feedback_by_branch: dict[str, dict[str, Any] | None] = {bid: None for bid in branch_ids}
        known_metrics: dict[str, dict[str, float]] = {}
        known_forwards: dict[str, ForwardResult] = {}
        verified_clean_hashes: set[str] = set()
        base_sens_report: SensitivityReport | None = None
        base_sens_state: ModelState | None = None
        current_sens_report: SensitivityReport | None = None
        last_sens_head_hash: str | None = None
        last_sens_round = -10
        init_sched_sens: dict[str, float] = {}
        clean_baseline_latched = False
        init_clean_weights: dict[str, float] = {}

        # Budget-driven rounds (Task 15 / Task 22): continue while budget remains and at
        # least one branch is active, stopping early for no progress only when
        # every branch has been funded at least once (or reached a terminal
        # state unfunded) AND NO_PROGRESS_PLATEAU_ROUNDS consecutive rounds have
        # produced no accepted patch. Backstop: explicit config.max_steps (when set)
        # or the uniform config.max_llm_calls safety backstop.
        bounded_llm = BoundedLLMClient(llm, max_calls=config.max_llm_calls)
        max_rounds_backstop: int | None = (
            max(1, config.max_steps) if config.max_steps is not None else None
        )
        status: Literal["COMPLETED", "BUDGET_EXHAUSTED"] = "COMPLETED"
        stop_reason: StopReason = "backstop"
        compactions = 0
        allow_worker_adjoint = False
        round_idx = 0
        clean_plant_rounds = 0
        clean_rounds_by_branch: dict[str, int] = {bid: 0 for bid in branch_ids}
        funded_branches: set[str] = set()
        consecutive_no_accept_rounds = 0
        last_round_had_discrete_commit = False
        pending_first_rejection_retry: set[str] = set()

        # Zero-severity-latched clean frontier tracking (0.0 SU MVCC best-commit selection).
        ref_m: float | None = None
        ref_o: float = 0.0
        ref_is_zero_sev = False
        best_commit_id: str | None = None
        best_progress: float = float("-inf")
        best_m: float | None = None

        def _prog(mv: float, ov: float, jv: float) -> float:
            return observable_progress_score(
                mv,
                ov,
                jv,
                ref_misfit=min(max(ref_m or mv, 1e-6), 0.030),
                ref_operating=ref_o,
            )

        def _is_fwd_clean(fwd: ForwardResult) -> bool:
            return (
                fwd.all_finite
                and fwd.dynamic_bounds_ok
                and fwd.mass_residual < CONSERVATION_RESIDUAL_TOL
                and (fwd.energy_residual is None or fwd.energy_residual < CONSERVATION_RESIDUAL_TOL)
            )

        def _record_fwd(st: ModelState, fwd: ForwardResult) -> dict[str, float]:
            sh = fwd.state_hash
            known_forwards[sh] = fwd
            known_metrics[sh] = {
                "scalar_objective": fwd.scalar_objective,
                "calibration_misfit": fwd.calibration_misfit,
                "operating_objective": fwd.operating_objective,
            }
            if _is_fwd_clean(fwd):
                verified_clean_hashes.add(sh)
            return env.branch_invariant_severity(st, fwd)

        def _update_best_from_commit(cid: str, st: ModelState) -> None:
            nonlocal ref_m, ref_o, ref_is_zero_sev, best_commit_id, best_progress, best_m
            sh = st.state_hash()
            if sh not in verified_clean_hashes or sh not in known_metrics:
                return
            mm = known_metrics[sh]
            mv = float(mm["calibration_misfit"])
            ov = float(mm["operating_objective"])
            jv = float(mm["scalar_objective"])
            fwd_obj = known_forwards.get(sh)
            zero_sev = (
                sum(env.branch_invariant_severity(st, fwd_obj).values()) == 0.0
                if fwd_obj is not None
                else False
            )
            if ref_m is None or (zero_sev and not ref_is_zero_sev):
                ref_m = mv
                ref_o = ov
                ref_is_zero_sev = zero_sev
                best_commit_id = None
                best_progress = float("-inf")
                for rec in store.history("main"):
                    if (
                        rec.state_hash not in verified_clean_hashes
                        or rec.state_hash not in known_metrics
                    ):
                        continue
                    rm = known_metrics[rec.state_hash]
                    r_fwd = known_forwards.get(rec.state_hash)
                    if (
                        zero_sev
                        and r_fwd is not None
                        and sum(
                            env.branch_invariant_severity(
                                store.get_state(rec.commit_id), r_fwd
                            ).values()
                        )
                        > 0.0
                    ):
                        continue
                    p_r = _prog(
                        float(rm["calibration_misfit"]),
                        float(rm["operating_objective"]),
                        float(rm["scalar_objective"]),
                    )
                    if best_commit_id is None or p_r >= best_progress:
                        best_commit_id = rec.commit_id
                        best_progress = p_r
                        best_m = float(rm["calibration_misfit"])
                return
            if ref_is_zero_sev and not zero_sev:
                return
            p_val = _prog(mv, ov, jv)
            if best_commit_id is None or p_val >= best_progress:
                best_commit_id = cid
                best_progress = p_val
                best_m = mv

        try:
            while True:
                if max_rounds_backstop is not None and round_idx >= max_rounds_backstop:
                    stop_reason = "backstop"
                    break
                snap_loop = ledger.snapshot()
                if snap_loop.remaining_usd <= 0.0 or snap_loop.remaining_solver_units <= 0.0:
                    status = "BUDGET_EXHAUSTED"
                    stop_reason = "budget_spent"
                    break
                active_branch_ids = scheduler.active_branches()
                if not active_branch_ids:
                    stop_reason = "all_branches_terminal"
                    break
                if (
                    consecutive_no_accept_rounds >= NO_PROGRESS_PLATEAU_ROUNDS
                    and _all_branches_covered(branch_ids, funded_branches, active_branch_ids)
                    and not (pending_first_rejection_retry & set(active_branch_ids))
                ):
                    stop_reason = "no_progress"
                    break
                if (
                    bounded_llm.backstop_hit
                    or bounded_llm.remaining_calls <= 0
                    or round_idx >= config.max_llm_calls
                ):
                    stop_reason = "backstop"
                    break
                head_rec = store.head()
                head_state = store.head_state()
                head_hash = head_state.state_hash()

                fwd_known = known_forwards.get(head_hash)
                if (
                    fwd_known is None
                    and round_idx == 0
                    and self._sensitivity_tier == SensitivityTier.TIER_2_BLACKBOX
                    and snap_loop.remaining_solver_units >= 2.25
                ):
                    fwd_known = env.evaluate_forward(
                        head_state,
                        ledger,
                        agent_id="scheduler",
                        branch_id="global",
                        role="scheduler",
                    )
                    sim_wall_time_s += fwd_known.wall_time_s
                    _record_fwd(head_state, fwd_known)

                cur_inv_sev: dict[str, float] = (
                    env.branch_invariant_severity(head_state, fwd_known)
                    if fwd_known is not None
                    else {bid: 0.0 for bid in branch_ids}
                )
                cur_zero_sev = (
                    fwd_known is not None and max(cur_inv_sev.values(), default=0.0) == 0.0
                )

                # Refresh sensitivity on cadence, clean-plant transition, or discrete repair;
                # otherwise apply 0.0 SU algebraic reprojection onto head_state.
                eff_interval = (
                    (
                        1
                        if (clean_plant_rounds < 5 or snap_loop.remaining_solver_units > 60.0)
                        else max(2, self._recompute_interval - 1)
                    )
                    if self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT
                    else max(2, self._recompute_interval - 1)
                )
                is_tight_t2 = (
                    self._sensitivity_tier == SensitivityTier.TIER_2_BLACKBOX
                    and snap_loop.remaining_solver_units < 20.0
                )
                disc_trigger = (
                    last_round_had_discrete_commit
                    and head_hash != last_sens_head_hash
                    and (cur_zero_sev or not is_tight_t2)
                )
                need_sens = (
                    base_sens_report is None
                    or disc_trigger
                    or (
                        cur_zero_sev
                        and not clean_baseline_latched
                        and head_hash != last_sens_head_hash
                    )
                    or (
                        (round_idx - last_sens_round) >= eff_interval
                        and head_hash != last_sens_head_hash
                    )
                )
                fresh_sens_this_round = False
                if need_sens:
                    rem_su = ledger.snapshot().remaining_solver_units
                    sens_cost = (
                        1.5 if self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT else 0.5
                    )
                    if rem_su >= sens_cost or base_sens_report is None:
                        fine_m = fwd_known.calibration_misfit if fwd_known is not None else None
                        base_sens_report = sens_engine.compute(
                            env,
                            head_state,
                            ledger,
                            agent_id="sensitivity_engine",
                            branch_id="global",
                            known_fine_misfit=fine_m,
                            ref_misfit=ref_m,
                        )
                        base_sens_state = head_state
                        current_sens_report = base_sens_report
                        last_sens_head_hash = head_hash
                        last_sens_round = round_idx
                        fresh_sens_this_round = True
                        if (
                            base_sens_report.forward is not None
                            and base_sens_report.forward.state_hash == head_hash
                        ):
                            fwd_known = base_sens_report.forward
                            cur_inv_sev = _record_fwd(head_state, fwd_known)
                            cur_zero_sev = max(cur_inv_sev.values(), default=0.0) == 0.0
                        if (
                            fwd_known is None
                            and round_idx == 0
                            and ledger.snapshot().remaining_solver_units >= 2.25
                        ):
                            fwd_known = env.evaluate_forward(
                                head_state,
                                ledger,
                                agent_id="scheduler",
                                branch_id="global",
                                role="scheduler",
                            )
                            sim_wall_time_s += fwd_known.wall_time_s
                            cur_inv_sev = _record_fwd(head_state, fwd_known)
                            cur_zero_sev = max(cur_inv_sev.values(), default=0.0) == 0.0
                elif base_sens_report is not None and base_sens_state is not None:
                    hm = known_metrics.get(head_hash, {})
                    current_sens_report = reproject_sensitivity_report(
                        base_sens_report,
                        branches,
                        base_sens_state,
                        head_state,
                        env.static_bounds(),
                        current_misfit=hm.get("calibration_misfit"),
                        current_operating=hm.get("operating_objective"),
                        ref_misfit=ref_m,
                    )

                if fwd_known is not None:
                    cur_inv_sev = _record_fwd(head_state, fwd_known)
                    if head_hash in verified_clean_hashes:
                        _update_best_from_commit(head_rec.commit_id, head_state)

                inv_sev = cur_inv_sev
                is_clean_plant = sum(inv_sev.values()) == 0.0
                if current_sens_report is not None:
                    sched_rep = (
                        replace(
                            current_sens_report,
                            branch_norms=current_sens_report.task_branch_norms,
                            branch_normalized_weights=current_sens_report.task_branch_weights,
                        )
                        if (round_idx >= 1 and current_sens_report.task_branch_norms)
                        else current_sens_report
                    )
                    if not init_sched_sens:
                        init_sched_sens = dict(sched_rep.branch_norms)
                        if is_clean_plant:
                            clean_baseline_latched = True
                            init_clean_weights = dict(sched_rep.branch_normalized_weights)
                    elif is_clean_plant and not clean_baseline_latched and fresh_sens_this_round:
                        clean_baseline_latched = True
                        init_sched_sens = dict(sched_rep.branch_norms)
                        init_clean_weights = dict(sched_rep.branch_normalized_weights)
                    scheduler.update_signals(sched_rep, inv_sev)

                    if is_clean_plant:
                        conv_tol = 0.005
                        tight_tail = ledger.snapshot().remaining_solver_units <= 50.0
                        for bid, st_b in scheduler.states().items():
                            if (
                                st_b.status == BranchStatus.ACTIVE
                                and inv_sev.get(bid, 0.0) == 0.0
                                and clean_rounds_by_branch.get(bid, 0) >= 1
                            ):
                                bn = sched_rep.branch_norms.get(bid, 0.0)
                                w0 = init_clean_weights.get(bid, 0.25)
                                if (fresh_sens_this_round and bn < conv_tol) or (
                                    tight_tail and w0 < 0.22 and bn < 2.5 * conv_tol
                                ):
                                    st_b.status = BranchStatus.CONVERGED

                if not scheduler.active_branches():
                    stop_reason = "all_branches_terminal"
                    break

                if not is_clean_plant and not self._has_custom_scheduler_config:
                    rem_su_now = ledger.snapshot().remaining_solver_units
                    if (
                        round_idx == 0 or consecutive_no_accept_rounds == 0
                    ) and rem_su_now <= 120.0:
                        orig_min_su = scheduler._config.min_branch_solver_grant
                        scheduler._config = replace(scheduler._config, min_branch_solver_grant=2.0)
                        alloc = scheduler.allocate_round(round_idx, ledger.snapshot())
                        scheduler._config = replace(
                            scheduler._config, min_branch_solver_grant=orig_min_su
                        )
                        dirty_grants = tuple(
                            g for g in alloc.grants if inv_sev.get(g.branch_id, 0.0) > 0.0
                        )
                        if dirty_grants:
                            alloc = RoundAllocation(
                                round_index=alloc.round_index,
                                grants=dirty_grants,
                                terminated_branches=alloc.terminated_branches,
                                total_usd_granted=sum(g.max_usd for g in dirty_grants),
                                total_solver_units_granted=sum(
                                    g.max_solver_units for g in dirty_grants
                                ),
                            )
                    elif rem_su_now > 120.0:
                        orig_min_su = scheduler._config.min_branch_solver_grant
                        scheduler._config = replace(scheduler._config, min_branch_solver_grant=1.25)
                        alloc = scheduler.allocate_round(round_idx, ledger.snapshot())
                        scheduler._config = replace(
                            scheduler._config, min_branch_solver_grant=orig_min_su
                        )
                    else:
                        alloc = scheduler.allocate_round(round_idx, ledger.snapshot())
                else:
                    alloc = scheduler.allocate_round(round_idx, ledger.snapshot())
                if not alloc.grants:
                    # Only mark BUDGET_EXHAUSTED if branches are still active yet un-fundable
                    if scheduler.active_branches():
                        status = "BUDGET_EXHAUSTED"
                        snap_grant = ledger.snapshot()
                        stop_reason = (
                            "budget_spent"
                            if (
                                snap_grant.remaining_usd <= 1e-9
                                or snap_grant.remaining_solver_units <= 1e-9
                            )
                            else "no_fundable_grant"
                        )
                    else:
                        stop_reason = "all_branches_terminal"
                    break
                funded_branches.update(g.branch_id for g in alloc.grants)
                for g in alloc.grants:
                    pending_first_rejection_retry.discard(g.branch_id)

                grant_by_bid = {g.branch_id: g for g in alloc.grants}
                branch_ledgers = {
                    g.branch_id: ledger.scoped(
                        BudgetCap(max_usd=g.max_usd, max_solver_units=g.max_solver_units)
                    )
                    for g in alloc.grants
                }
                grad_slice = current_sens_report.param_gradients if current_sens_report else None

                with ThreadPoolExecutor(max_workers=len(alloc.grants)) as pool:
                    futures = [
                        pool.submit(
                            run_typed_worker_branch,
                            env=env,
                            llm=bounded_llm,
                            branch_ledger=branch_ledgers[g.branch_id],
                            branch=branch_by_id[g.branch_id],
                            base_commit=head_rec.commit_id,
                            base_state=head_state,
                            round_idx=round_idx,
                            config=config,
                            thread_messages=thread_histories[g.branch_id],
                            allow_adjoint_tool=allow_worker_adjoint,
                            injected_grad=grad_slice,
                            injected_report=current_sens_report,
                            feedback=feedback_by_branch[g.branch_id],
                        )
                        for g in alloc.grants
                    ]
                    proposals = [fut.result() for fut in futures]

                if proposals:
                    sim_wall_time_s += max(p.simulated_latency_s for p in proposals)
                    compactions += sum(p.compactions for p in proposals)
                if any(p.exhausted for p in proposals):
                    status = "BUDGET_EXHAUSTED"

                ordered_proposals = sorted(
                    proposals,
                    key=lambda p: (
                        proposal_commit_priority_bucket(p.patch, head_state),
                        -grant_by_bid[p.branch_id].priority_score,
                        p.branch_id,
                    ),
                )
                paired = [(p, branch_ledgers[p.branch_id]) for p in ordered_proposals]

                def _on_commit(
                    bid: str,
                    commit_id: str,
                    prev_st: ModelState,
                    new_st: ModelState,
                    is_disc: bool,
                    *,
                    _clean_plant: bool = is_clean_plant,
                ) -> float | None:
                    if _clean_plant and not is_disc:
                        clean_rounds_by_branch[bid] = clean_rounds_by_branch.get(bid, 0) + 1
                    prev_best_prog = best_progress
                    prev_bm = best_m
                    prev_ref_zero = ref_is_zero_sev
                    _update_best_from_commit(commit_id, new_st)
                    pm = known_metrics.get(prev_st.state_hash())
                    cm = known_metrics.get(new_st.state_hash())
                    if pm is None or cm is None:
                        return None
                    if is_disc or prev_bm is None or (ref_is_zero_sev and not prev_ref_zero):
                        return 0.05
                    old_j = float(pm.get("scalar_objective", 0.0))
                    new_j = float(cm.get("scalar_objective", old_j))
                    rj = (new_j - old_j) / max(abs(old_j), 1.0)
                    old_m = float(pm.get("calibration_misfit", 0.0))
                    new_m = float(cm.get("calibration_misfit", old_m))
                    rcal = ((old_m - new_m) / max(ref_m or old_m, 0.02)) if old_m > 1e-9 else 0.0
                    old_o = float(pm.get("operating_objective", 0.0))
                    new_o = float(cm.get("operating_objective", old_o))
                    ropt = (new_o - old_o) / max(abs(old_o), 1.0)
                    if _prog(new_m, new_o, new_j) > prev_best_prog + 1e-9:
                        return max(rj, 0.25 * rcal, ropt, 0.01)
                    if (
                        ledger.snapshot().remaining_solver_units > 60.0
                        and new_m <= max(old_m * 1.05, old_m + 5e-4)
                    ):
                        return max(rj, 0.25 * rcal, ropt)
                    return min(0.0, rj)

                commit_outcomes, gate_exhausted = commit_branch_proposals_deterministically(
                    env=env,
                    store=store,
                    audit_path=audit_path,
                    proposals=paired,
                    known_metrics=known_metrics,
                    verified_clean_hashes=verified_clean_hashes,
                    known_forwards=known_forwards,
                    on_commit=_on_commit,
                )

                round_outcomes: list[BranchRoundOutcome] = []
                for p in proposals:
                    bid = p.branch_id
                    acc, fb, gate_su, rel_gain = commit_outcomes.get(bid, (False, None, 0.0, 0.0))
                    feedback_by_branch[bid] = fb
                    snap_b = branch_ledgers[bid].snapshot()
                    round_outcomes.append(
                        BranchRoundOutcome(
                            branch_id=bid,
                            rel_objective_gain=rel_gain,
                            gate_accepted=acc if p.patch is not None else True,
                            usd_spent=snap_b.spent_usd,
                            solver_units_spent=p.exploration_su_spent + gate_su,
                        )
                    )
                    _ = grant_by_bid[bid]

                scheduler.record_round_outcomes(tuple(round_outcomes))
                last_round_had_discrete_commit = any(
                    p.patch is not None
                    and commit_outcomes.get(p.branch_id, (False, None, 0.0, 0.0))[0]
                    and any(
                        op.op == PatchOpKind.SET_DISCRETE
                        and head_state.discrete.get(op.key) != op.value
                        for op in p.patch.ops
                    )
                    for p in proposals
                )
                sched_states = scheduler.states()
                for p in proposals:
                    acc, fb, _, _ = commit_outcomes.get(p.branch_id, (False, None, 0.0, 0.0))
                    if (
                        p.patch is not None
                        and not acc
                        and fb is not None
                        and sched_states[p.branch_id].rounds_allocated == 1
                    ):
                        pending_first_rejection_retry.add(p.branch_id)
                round_had_accepted_patch = any(
                    p.patch is not None
                    and commit_outcomes.get(p.branch_id, (False, None, 0.0, 0.0))[0]
                    for p in proposals
                )
                if round_had_accepted_patch:
                    consecutive_no_accept_rounds = 0
                    if is_clean_plant and not last_round_had_discrete_commit:
                        clean_plant_rounds += 1
                else:
                    consecutive_no_accept_rounds += 1
                round_idx += 1
                if gate_exhausted or status == "BUDGET_EXHAUSTED":
                    status = "BUDGET_EXHAUSTED"
                    stop_reason = budget_exhausted_stop_reason(ledger.snapshot())
                    break
                if bounded_llm.backstop_hit:
                    stop_reason = "backstop"
                    break

        except LLMCallBackstopError:
            stop_reason = "backstop"
        except BudgetExhaustedError:
            status = "BUDGET_EXHAUSTED"
            stop_reason = budget_exhausted_stop_reason(ledger.snapshot())

        # Reconcile: a run that ends unable to fund the minimum continuation (a merge-gate
        # reserve of solver units, or any USD) is BUDGET_EXHAUSTED, whichever loop exit fired.
        final_snap = ledger.snapshot()
        if (
            final_snap.remaining_usd <= 0.0
            or final_snap.remaining_solver_units < MERGE_GATE_RESERVE_SU
        ):
            status = "BUDGET_EXHAUSTED"
            if stop_reason not in ("budget_spent", "reservation_refused", "no_fundable_grant"):
                stop_reason = budget_exhausted_stop_reason(final_snap)

        # Zero-SU MVCC revert to the best clean zero-severity frontier commit if a late
        # exploratory commit degraded observable calibration + operating progress.
        if best_commit_id is not None and best_commit_id != store.head().commit_id:
            store.revert(best_commit_id, agent_id="scheduler")

        final_state = store.head_state()
        oracle_score = env.score_final_oracle(final_state)
        corrupted_commits = 0
        for rec in store.history("main")[1:]:
            st = store.get_state(rec.commit_id)
            if not env.score_final_oracle(st).invariants_passed:
                corrupted_commits += 1

        ledger.finalize_stop(ended_on_refusal=(stop_reason == "reservation_refused"))
        wall_time_s = time.perf_counter() - t0
        coord_share, cached_share, branch_su = summarize_ledger_shares(ledger)
        prov_path = persist_arm_artifacts(
            env,
            ledger,
            config,
            status=status,
            stop_reason=stop_reason,
            compactions=compactions,
        )
        init_sens = dict(init_sched_sens)
        expected_arm = (
            ArmName.MAS_GUIDED_T1
            if self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT
            else ArmName.MAS_GUIDED_T2
        )
        return ArmRunResult(
            arm_name=expected_arm,
            track=env.name,
            seed=env.seed,
            budget_tier=config.budget_tier,
            execution_mode=config.execution_mode,
            model_id=config.model_id,
            status=status,
            stop_reason=stop_reason,
            final_state=final_state,
            final_state_hash=final_state.state_hash(),
            oracle_score=oracle_score,
            budget_snapshot=ledger.snapshot(),
            wall_time_s=wall_time_s,
            simulated_wall_time_s=sim_wall_time_s,
            coordination_token_share=coord_share,
            cached_input_token_share=cached_share,
            invariant_violations=0 if oracle_score.invariants_passed else 1,
            corrupted_commits=corrupted_commits,
            branch_solver_units=branch_su,
            initial_branch_sensitivities=init_sens,
            env_call_counts=env.call_counts,
            llm_dispatch_count=llm.dispatch_count,
            provenance_path=prov_path,
            compactions=compactions,
        )
