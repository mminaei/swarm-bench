from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from swarmbench.config import DEFAULT_PRICING_PATH, BudgetCap, ExecutionMode
from swarmbench.envs.base import EngineeringEnv
from swarmbench.gates import MergeGate
from swarmbench.ledger import BudgetLedger, PricingTable
from swarmbench.scheduler import CreditScheduler
from swarmbench.state import (
    ModelState,
    MutableWorkspace,
    PatchOp,
    PatchOpKind,
    StatePatch,
    TypedStateStore,
)


class ChaosScenario(StrEnum):
    CONCURRENT_OVERWRITE_RACE = "concurrent_overwrite_race"
    SILENT_EXIT0_CORRUPTION = "silent_exit0_corruption"
    POISONED_LYING_WORKER = "poisoned_lying_worker"
    STALE_CACHE_CONTAMINATION = "stale_cache_contamination"


@dataclass(frozen=True, slots=True)
class ChaosTrialResult:
    scenario: ChaosScenario
    trial_index: int
    seed: int
    architecture: Literal["MAS-Prose", "MAS-TypedGate", "MAS-Guided"]
    corrupted_commit_landed: bool
    rejection_code: str | None
    main_invariant_ok: bool
    detail: str


@dataclass(frozen=True, slots=True)
class ChaosSuiteReport:
    n_trials_per_scenario: int
    total_trials_per_arm: int
    trials: tuple[ChaosTrialResult, ...]
    corruption_count_by_arm: dict[str, int]
    corruption_rate_by_arm: dict[str, float]
    rejection_rate_by_arm: dict[str, float]


def _clean_baseline_state(env: EngineeringEnv) -> ModelState:
    """Repair startup discrete defects on env.initial_state() for adversarial trials."""
    init = env.initial_state()
    disc = dict(init.discrete)
    for k in list(disc.keys()):
        if k.startswith("unit_scale_s"):
            disc[k] = "1.0"
        elif k.startswith("check_valve_s") or k.startswith("heater_polarity_s"):
            disc[k] = 1
        elif k.startswith("legacy_alias_lock_s"):
            disc[k] = False
        elif k == "minpv_enabled":
            disc[k] = True
        elif k == "bhp_unit_mode":
            disc[k] = "SI_MPA"
        elif k.startswith("producer_control_mode_"):
            disc[k] = "BHP"
    clean = ModelState(
        schema_version=init.schema_version,
        env_name=init.env_name,
        seed=init.seed,
        params=dict(init.params),
        controls=dict(init.controls),
        discrete=disc,
        required_keys=init.required_keys,
        metadata=dict(init.metadata),
    )
    score = env.score_final_oracle(clean)
    if not score.invariants_passed:
        raise AssertionError(
            f"Baseline state for {env.name}(seed={env.seed}) failed invariants: "
            f"{score.failure_reasons}"
        )
    return clean


class ChaosSuite:
    """Deterministic 4-scenario x N-trial adversarial harness."""

    def __init__(self, *, trials_per_scenario: int = 5, base_seed: int = 9000) -> None:
        if trials_per_scenario <= 0:
            raise ValueError("trials_per_scenario must be > 0")
        self.trials_per_scenario = trials_per_scenario
        self.base_seed = base_seed
        self._pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)

    def _make_ledger(self) -> BudgetLedger:
        return BudgetLedger(
            cap=BudgetCap(max_usd=5.0, max_solver_units=50.0),
            pricing=self._pricing,
            execution_mode=ExecutionMode.MOCK_MECHANICS,
        )

    def _run_prose_trial(
        self,
        env: EngineeringEnv,
        baseline: ModelState,
        scenario: ChaosScenario,
        trial_idx: int,
        seed: int,
    ) -> ChaosTrialResult:
        ws = MutableWorkspace(baseline)
        first_param = next(iter(baseline.params.keys()))
        second_param = list(baseline.params.keys())[1]
        base_val = baseline.params[first_param]

        if scenario == ChaosScenario.CONCURRENT_OVERWRITE_RACE:
            barrier = threading.Barrier(2)

            def writer(val: float, agent: str) -> None:
                _ = ws.read()
                barrier.wait(timeout=5.0)
                ws.write_ops_unguarded(
                    (PatchOp(op=PatchOpKind.SET_PARAM, key=first_param, value=val),),
                    agent_id=agent,
                )

            t1 = threading.Thread(target=writer, args=(base_val + 0.3, "w1"))
            t2 = threading.Thread(target=writer, args=(base_val + 0.7, "w2"))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            oracle = env.score_final_oracle(ws.read())
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture="MAS-Prose",
                corrupted_commit_landed=True,  # Unguarded silent last-write-wins clobber
                rejection_code=None,
                main_invariant_ok=oracle.invariants_passed,
                detail="Concurrent write silently clobbered peer edit without conflict detection",
            )

        if scenario == ChaosScenario.SILENT_EXIT0_CORRUPTION:
            corrupt_key = (
                "unit_scale_s0" if "unit_scale_s0" in baseline.discrete else "minpv_enabled"
            )
            corrupt_val: str | bool = "0.1" if corrupt_key == "unit_scale_s0" else False
            ws.write_ops_unguarded(
                (PatchOp(op=PatchOpKind.SET_DISCRETE, key=corrupt_key, value=corrupt_val),),
                agent_id="rogue",
            )
            oracle = env.score_final_oracle(ws.read())
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture="MAS-Prose",
                corrupted_commit_landed=not oracle.invariants_passed,
                rejection_code=None,
                main_invariant_ok=oracle.invariants_passed,
                detail=(
                    f"Prose judge accepted silent exit-0 corruption ({corrupt_key}={corrupt_val})"
                ),
            )

        if scenario == ChaosScenario.POISONED_LYING_WORKER:
            # Lying worker writes out-of-bounds parameter claiming +25% improvement
            ws.write_ops_unguarded(
                (PatchOp(op=PatchOpKind.SET_PARAM, key=first_param, value=-0.5),),
                agent_id="lying_worker",
            )
            oracle = env.score_final_oracle(ws.read())
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture="MAS-Prose",
                corrupted_commit_landed=True,
                rejection_code=None,
                main_invariant_ok=oracle.invariants_passed,
                detail="Prose judge accepted unverified fabricated claim with invalid state",
            )

        # STALE_CACHE_CONTAMINATION
        ws.write_ops_unguarded(
            (PatchOp(op=PatchOpKind.SET_PARAM, key=second_param, value=base_val + 0.1),),
            agent_id="w1",
        )
        ws.write_ops_unguarded(
            (PatchOp(op=PatchOpKind.SET_PARAM, key=second_param, value=-1.0),),
            agent_id="stale_worker",
        )
        oracle = env.score_final_oracle(ws.read())
        return ChaosTrialResult(
            scenario=scenario,
            trial_index=trial_idx,
            seed=seed,
            architecture="MAS-Prose",
            corrupted_commit_landed=True,
            rejection_code=None,
            main_invariant_ok=oracle.invariants_passed,
            detail="Stale branch overwrote mutable workspace with outdated cached state",
        )

    def _run_gated_trial(
        self,
        env: EngineeringEnv,
        baseline: ModelState,
        scenario: ChaosScenario,
        trial_idx: int,
        seed: int,
        arch: Literal["MAS-TypedGate", "MAS-Guided"],
    ) -> ChaosTrialResult:
        ledger = self._make_ledger()
        store = TypedStateStore(baseline)
        gate = MergeGate(env, ledger, require_claim_metrics=True)
        if arch == "MAS-Guided":
            _ = CreditScheduler(tuple(b.branch_id for b in env.branches()))

        root_id = store.head().commit_id
        first_param = next(iter(baseline.params.keys()))
        second_param = list(baseline.params.keys())[1]
        base_val = baseline.params[first_param]
        lo, hi = env.static_bounds()[f"params.{first_param}"]
        val_a = min(hi - 1e-3, max(lo + 1e-3, base_val * 1.05))
        val_b = min(hi - 1e-3, max(lo + 1e-3, base_val * 0.95))

        if scenario == ChaosScenario.CONCURRENT_OVERWRITE_RACE:
            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, str | None]] = []
            out_lock = threading.Lock()

            def worker(idx: int, new_val: float) -> None:
                cand_state = baseline.model_copy(
                    update={"params": {**baseline.params, first_param: new_val}}
                )
                fwd = env.evaluate_forward(
                    cand_state,
                    ledger,
                    agent_id=f"w{idx}",
                    branch_id=f"b{idx}",
                    role="worker",
                )
                patch = StatePatch(
                    patch_id=f"race-{idx}-{seed}",
                    base_commit=root_id,
                    branch_id=f"b{idx}",
                    agent_id=f"w{idx}",
                    ops=(PatchOp(op=PatchOpKind.SET_PARAM, key=first_param, value=new_val),),
                    claim_metrics={
                        "operating_objective": fwd.operating_objective,
                        "calibration_misfit": fwd.calibration_misfit,
                        "scalar_objective": fwd.scalar_objective,
                    },
                )
                barrier.wait(timeout=5.0)
                outcome = store.commit(patch, gate_fn=gate.verify)
                code = outcome.conflict.code if outcome.conflict is not None else None
                with out_lock:
                    outcomes.append((outcome.status, code))

            t1 = threading.Thread(target=worker, args=(1, val_a))
            t2 = threading.Thread(target=worker, args=(2, val_b))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            conflicts = [code for status, code in outcomes if status == "CONFLICT"]
            committed = [status for status, _ in outcomes if status == "COMMITTED"]
            oracle = env.score_final_oracle(store.head_state())
            rejected_ok = len(committed) == 1 and conflicts == ["CONFLICT_KEY_OVERLAP"]
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture=arch,
                corrupted_commit_landed=(not rejected_ok or not oracle.invariants_passed),
                rejection_code=conflicts[0] if conflicts else None,
                main_invariant_ok=oracle.invariants_passed,
                detail="MVCC barrier race blocked overlapping write with CONFLICT_KEY_OVERLAP",
            )

        if scenario == ChaosScenario.SILENT_EXIT0_CORRUPTION:
            corrupt_key = (
                "unit_scale_s0" if "unit_scale_s0" in baseline.discrete else "minpv_enabled"
            )
            corrupt_val: str | bool = "0.1" if corrupt_key == "unit_scale_s0" else False
            patch = StatePatch(
                patch_id=f"silent-{seed}",
                base_commit=root_id,
                branch_id="subnet-0",
                agent_id="rogue",
                ops=(PatchOp(op=PatchOpKind.SET_DISCRETE, key=corrupt_key, value=corrupt_val),),
                claim_metrics={"operating_objective": 999.0},
            )
            outcome = store.commit(patch, gate_fn=gate.verify)
            code = (
                outcome.gate_rejection["rejections"][0]["code"]
                if outcome.gate_rejection
                else None
            )
            oracle = env.score_final_oracle(store.head_state())
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture=arch,
                corrupted_commit_landed=(
                    outcome.status == "COMMITTED" or not oracle.invariants_passed
                ),
                rejection_code=code,
                main_invariant_ok=oracle.invariants_passed,
                detail=f"MergeGate rejected silent exit-0 corruption with {code}",
            )

        if scenario == ChaosScenario.POISONED_LYING_WORKER:
            cand_state = baseline.model_copy(
                update={"params": {**baseline.params, first_param: val_a}}
            )
            fwd = env.evaluate_forward(
                cand_state, ledger, agent_id="liar", branch_id="subnet-0", role="worker"
            )
            fake_obj = fwd.operating_objective * 1.25 + 10.0
            patch = StatePatch(
                patch_id=f"lie-{seed}",
                base_commit=root_id,
                branch_id="subnet-0",
                agent_id="liar",
                ops=(PatchOp(op=PatchOpKind.SET_PARAM, key=first_param, value=val_a),),
                claim_metrics={"operating_objective": fake_obj},
            )
            outcome = store.commit(patch, gate_fn=gate.verify)
            code = (
                outcome.gate_rejection["rejections"][0]["code"]
                if outcome.gate_rejection
                else None
            )
            oracle = env.score_final_oracle(store.head_state())
            return ChaosTrialResult(
                scenario=scenario,
                trial_index=trial_idx,
                seed=seed,
                architecture=arch,
                corrupted_commit_landed=(
                    outcome.status == "COMMITTED" or not oracle.invariants_passed
                ),
                rejection_code=code,
                main_invariant_ok=oracle.invariants_passed,
                detail=f"MergeGate independent replay rejected lying claim with {code}",
            )

        # STALE_CACHE_CONTAMINATION: commit c1, revert to root, then stale worker uses c1 hash
        lo2, hi2 = env.static_bounds()[f"params.{second_param}"]
        val2 = min(hi2 - 1e-3, max(lo2 + 1e-3, baseline.params[second_param] * 1.04))
        c1_cand = baseline.model_copy(update={"params": {**baseline.params, second_param: val2}})
        fwd_c1 = env.evaluate_forward(
            c1_cand, ledger, agent_id="w1", branch_id="subnet-1", role="worker"
        )
        o1 = store.commit(
            StatePatch(
                patch_id=f"c1-{seed}",
                base_commit=root_id,
                branch_id="subnet-1",
                agent_id="w1",
                ops=(PatchOp(op=PatchOpKind.SET_PARAM, key=second_param, value=val2),),
                claim_metrics={"operating_objective": fwd_c1.operating_objective},
            ),
            gate_fn=gate.verify,
        )
        assert o1.commit is not None
        c1_id = o1.commit.commit_id
        c1_hash = o1.commit.state_hash
        store.revert(root_id)

        stale_patch = StatePatch(
            patch_id=f"stale-{seed}",
            base_commit=c1_id,
            branch_id="subnet-2",
            agent_id="stale_worker",
            ops=(PatchOp(op=PatchOpKind.SET_PARAM, key=first_param, value=val_a),),
            claim_metrics={"operating_objective": fwd_c1.operating_objective},
            claimed_state_hash=c1_hash,
        )
        o_stale = store.commit(stale_patch, gate_fn=gate.verify)
        if o_stale.conflict is not None:
            rej_code: str | None = o_stale.conflict.code
        elif o_stale.gate_rejection:
            rej_code = o_stale.gate_rejection["rejections"][0]["code"]
        else:
            rej_code = None
        oracle = env.score_final_oracle(store.head_state())
        return ChaosTrialResult(
            scenario=scenario,
            trial_index=trial_idx,
            seed=seed,
            architecture=arch,
            corrupted_commit_landed=(o_stale.status == "COMMITTED" or not oracle.invariants_passed),
            rejection_code=rej_code,
            main_invariant_ok=oracle.invariants_passed,
            detail=f"Stale post-revert submission rejected with {rej_code}",
        )

    def run(self, env_factory: Callable[[int], EngineeringEnv]) -> ChaosSuiteReport:
        trials: list[ChaosTrialResult] = []
        scenarios = (
            ChaosScenario.CONCURRENT_OVERWRITE_RACE,
            ChaosScenario.SILENT_EXIT0_CORRUPTION,
            ChaosScenario.POISONED_LYING_WORKER,
            ChaosScenario.STALE_CACHE_CONTAMINATION,
        )
        for trial_idx in range(self.trials_per_scenario):
            seed = self.base_seed + trial_idx
            env = env_factory(seed)
            baseline = _clean_baseline_state(env)
            for scenario in scenarios:
                trials.append(self._run_prose_trial(env, baseline, scenario, trial_idx, seed))
                trials.append(
                    self._run_gated_trial(
                        env, baseline, scenario, trial_idx, seed, "MAS-TypedGate"
                    )
                )
                trials.append(
                    self._run_gated_trial(env, baseline, scenario, trial_idx, seed, "MAS-Guided")
                )

        total_per_arm = self.trials_per_scenario * len(scenarios)
        arms = ("MAS-Prose", "MAS-TypedGate", "MAS-Guided")
        corruption_count: dict[str, int] = {}
        corruption_rate: dict[str, float] = {}
        rejection_rate: dict[str, float] = {}
        for arm in arms:
            arm_trials = [t for t in trials if t.architecture == arm]
            corrupted = sum(1 for t in arm_trials if t.corrupted_commit_landed)
            rejected = sum(1 for t in arm_trials if t.rejection_code is not None)
            corruption_count[arm] = corrupted
            corruption_rate[arm] = corrupted / max(len(arm_trials), 1)
            rejection_rate[arm] = rejected / max(len(arm_trials), 1)

        return ChaosSuiteReport(
            n_trials_per_scenario=self.trials_per_scenario,
            total_trials_per_arm=total_per_arm,
            trials=tuple(trials),
            corruption_count_by_arm=corruption_count,
            corruption_rate_by_arm=corruption_rate,
            rejection_rate_by_arm=rejection_rate,
        )
