from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from swarmbench.arms.base import (
    MERGE_GATE_RESERVE_SU,
    ArmConfig,
    ArmRunner,
    ArmRunResult,
    persist_arm_artifacts,
    summarize_ledger_shares,
)
from swarmbench.arms.mas_typed_gate import (
    commit_branch_proposals_deterministically,
    proposal_commit_priority_bucket,
    run_typed_worker_branch,
)
from swarmbench.arms.sas import observable_progress_score
from swarmbench.config import CONSERVATION_RESIDUAL_TOL, ArmName, BudgetCap
from swarmbench.envs.base import AdjointDisabledError, EngineeringEnv
from swarmbench.ledger.budget import BudgetLedger
from swarmbench.ledger.models import BudgetExhaustedError
from swarmbench.llm.client import LLMClient
from swarmbench.llm.models import ChatMessage
from swarmbench.scheduler.credit import (
    BranchRoundOutcome,
    CreditScheduler,
    SchedulerConfig,
)
from swarmbench.scheduler.sensitivity import (
    SensitivityEngine,
    SensitivityReport,
    SensitivityTier,
    Tier2Method,
)
from swarmbench.state.models import PatchOpKind
from swarmbench.state.store import TypedStateStore

# Spec §4.3 plateau window: consecutive rounds with zero accepted patches
# required (once all branches are covered) to stop a run for no progress.
NO_PROGRESS_PLATEAU_ROUNDS = 2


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
        self._scheduler_config = (
            scheduler_config
            if scheduler_config is not None
            else SchedulerConfig(
                sharpening_beta=2.5,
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
        verified_clean_hashes: set[str] = set()
        initial_sens_report: SensitivityReport | None = None
        current_sens_report: SensitivityReport | None = None
        last_sens_head_hash: str | None = None

        # Budget-driven rounds (Task 15): continue while budget remains and at
        # least one branch is active, stopping early for no progress only when
        # every branch has been funded at least once (or reached a terminal
        # state unfunded) AND NO_PROGRESS_PLATEAU_ROUNDS consecutive rounds have
        # produced no accepted patch. Backstop: never exceed config.max_steps.
        max_rounds_backstop = max(1, config.max_steps)
        status = "COMPLETED"
        allow_worker_adjoint = False
        round_idx = 0
        funded_branches: set[str] = set()
        consecutive_no_accept_rounds = 0
        last_round_had_discrete_commit = False
        pending_first_rejection_retry: set[str] = set()

        try:
            while round_idx < max_rounds_backstop:
                snap_loop = ledger.snapshot()
                if snap_loop.remaining_usd <= 0.0 or snap_loop.remaining_solver_units <= 0.0:
                    status = "BUDGET_EXHAUSTED"
                    break
                active_branch_ids = scheduler.active_branches()
                if not active_branch_ids:
                    break
                if (
                    consecutive_no_accept_rounds >= NO_PROGRESS_PLATEAU_ROUNDS
                    and _all_branches_covered(branch_ids, funded_branches, active_branch_ids)
                    and not (pending_first_rejection_retry & set(active_branch_ids))
                ):
                    break
                head_rec = store.head()
                head_state = store.head_state()
                head_hash = head_state.state_hash()

                # Compute or refresh sensitivity & observable branch severity
                need_sens = (
                    current_sens_report is None
                    or (last_round_had_discrete_commit and head_hash != last_sens_head_hash)
                    or (
                        self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT
                        and head_hash != last_sens_head_hash
                        and snap_loop.remaining_solver_units >= 15.0
                    )
                    or (
                        round_idx % self._recompute_interval == 0
                        and head_hash != last_sens_head_hash
                    )
                )
                if need_sens:
                    rem_su = ledger.snapshot().remaining_solver_units
                    sens_cost = (
                        1.5 if self._sensitivity_tier == SensitivityTier.TIER_1_ADJOINT else 0.5
                    )
                    if rem_su >= sens_cost or current_sens_report is None:
                        current_sens_report = sens_engine.compute(
                            env,
                            head_state,
                            ledger,
                            agent_id="sensitivity_engine",
                            branch_id="global",
                        )
                        last_sens_head_hash = head_hash
                        if initial_sens_report is None:
                            initial_sens_report = current_sens_report

                        inv_sev: dict[str, float] = {bid: 0.0 for bid in branch_ids}
                        fwd0 = (
                            current_sens_report.forward
                            if (
                                current_sens_report.forward is not None
                                and current_sens_report.forward.state_hash == head_hash
                            )
                            else None
                        )
                        if fwd0 is None and ledger.snapshot().remaining_solver_units >= 2.25:
                            fwd0 = env.evaluate_forward(
                                head_state,
                                ledger,
                                agent_id="scheduler",
                                branch_id="global",
                                role="scheduler",
                            )
                            sim_wall_time_s += fwd0.wall_time_s
                        if fwd0 is not None:
                            known_metrics[head_hash] = {
                                "scalar_objective": fwd0.scalar_objective,
                                "calibration_misfit": fwd0.calibration_misfit,
                                "operating_objective": fwd0.operating_objective,
                            }
                            if (
                                fwd0.all_finite
                                and fwd0.dynamic_bounds_ok
                                and fwd0.mass_residual < CONSERVATION_RESIDUAL_TOL
                                and (
                                    fwd0.energy_residual is None
                                    or fwd0.energy_residual < CONSERVATION_RESIDUAL_TOL
                                )
                            ):
                                verified_clean_hashes.add(head_hash)
                            inv_sev = env.branch_invariant_severity(head_state, fwd0)
                        sched_report = (
                            replace(
                                current_sens_report,
                                branch_norms=current_sens_report.task_branch_norms,
                                branch_normalized_weights=current_sens_report.task_branch_weights,
                            )
                            if (round_idx >= 1 and current_sens_report.task_branch_norms)
                            else current_sens_report
                        )
                        scheduler.update_signals(sched_report, inv_sev)

                alloc = scheduler.allocate_round(round_idx, ledger.snapshot())
                if not alloc.grants:
                    # Only mark BUDGET_EXHAUSTED if branches are still active yet un-fundable
                    if scheduler.active_branches():
                        status = "BUDGET_EXHAUSTED"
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
                            llm=llm,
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
                commit_outcomes, gate_exhausted = commit_branch_proposals_deterministically(
                    env=env,
                    store=store,
                    audit_path=audit_path,
                    proposals=paired,
                    known_metrics=known_metrics,
                    verified_clean_hashes=verified_clean_hashes,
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
                else:
                    consecutive_no_accept_rounds += 1
                round_idx += 1
                if gate_exhausted or status == "BUDGET_EXHAUSTED":
                    status = "BUDGET_EXHAUSTED"
                    break

        except BudgetExhaustedError:
            status = "BUDGET_EXHAUSTED"

        # Reconcile: a run that ends unable to fund the minimum continuation (a merge-gate
        # reserve of solver units, or any USD) is BUDGET_EXHAUSTED, whichever loop exit fired.
        final_snap = ledger.snapshot()
        if (
            final_snap.remaining_usd <= 0.0
            or final_snap.remaining_solver_units < MERGE_GATE_RESERVE_SU
        ):
            status = "BUDGET_EXHAUSTED"

        # Symmetric best-verified clean commit selection (0.0 SU MVCC revert if a late
        # exploratory commit degraded observable calibration + operating progress).
        ref_m: float | None = None
        ref_o: float = 0.0
        best_commit_id: str | None = None
        best_progress: float = float("-inf")
        for rec in store.history("main"):
            if rec.state_hash not in verified_clean_hashes:
                continue
            metrics = known_metrics.get(rec.state_hash)
            if metrics is None:
                continue
            m_val = float(metrics.get("calibration_misfit", 0.0))
            o_val = float(metrics.get("operating_objective", 0.0))
            j_val = float(metrics.get("scalar_objective", 0.0))
            if ref_m is None:
                ref_m = m_val
                ref_o = o_val
            prog = observable_progress_score(
                m_val,
                o_val,
                j_val,
                ref_misfit=ref_m,
                ref_operating=ref_o,
            )
            if best_commit_id is None or prog >= best_progress:
                best_commit_id = rec.commit_id
                best_progress = prog
        if best_commit_id is not None and best_commit_id != store.head().commit_id:
            store.revert(best_commit_id, agent_id="scheduler")

        final_state = store.head_state()
        oracle_score = env.score_final_oracle(final_state)
        corrupted_commits = 0
        for rec in store.history("main")[1:]:
            st = store.get_state(rec.commit_id)
            if not env.score_final_oracle(st).invariants_passed:
                corrupted_commits += 1

        wall_time_s = time.perf_counter() - t0
        coord_share, cached_share, branch_su = summarize_ledger_shares(ledger)
        prov_path = persist_arm_artifacts(env, ledger, config)
        init_sens = (
            dict(initial_sens_report.branch_norms) if initial_sens_report is not None else {}
        )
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
            status="BUDGET_EXHAUSTED" if status == "BUDGET_EXHAUSTED" else "COMPLETED",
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
        )
