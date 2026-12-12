from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.gates.harness.models import (
    CheckClass,
    CheckStatus,
    GateCheck,
    GateReport,
    aggregate_verdict,
)
from benchmarks.gates.harness.reporter import write_gate_report
from benchmarks.gates.runner import build_gate_provenance, execute_arm_run, utc_now_iso
from swarmbench.arms import ArmRunResult
from swarmbench.arms.turns import count_stop_reasons
from swarmbench.config import (
    DEFAULT_PRICING_PATH,
    ArmName,
    BudgetTier,
    ExecutionMode,
)
from swarmbench.ledger.models import TokenUsage
from swarmbench.ledger.pricing import PricingTable

_GATE_ARMS: tuple[ArmName, ...] = (
    ArmName.SAS,
    ArmName.MAS_PROSE,
    ArmName.MAS_TYPED_GATE,
    ArmName.MAS_GUIDED_T1,
)


def run_gate_s1(
    *,
    execution_mode: ExecutionMode,
    model_id: str,
    reports_dir: Path,
    work_dir: Path,
    temperature: float = 0.0,
    track: str = "netflow",
) -> GateReport:
    """Gate S1 — Budget & Replay Integrity."""
    _ = track
    pricing = PricingTable.from_toml(DEFAULT_PRICING_PATH)
    primary_runs: dict[tuple[ArmName, BudgetTier], ArmRunResult] = {}
    run_dirs: dict[tuple[ArmName, BudgetTier], Path] = {}
    all_runs: list[ArmRunResult] = []
    real_spend = 0.0

    for tier in (BudgetTier.LOW, BudgetTier.MEDIUM):
        for arm in _GATE_ARMS:
            r_dir = work_dir / f"primary_{tier.value}_{arm.value}"
            res, _ = execute_arm_run(
                arm_name=arm,
                track="netflow",
                seed=101,
                tier=tier,
                execution_mode=execution_mode,
                model_id=model_id,
                run_dir=r_dir,
                temperature=temperature,
            )
            primary_runs[(arm, tier)] = res
            run_dirs[(arm, tier)] = r_dir
            all_runs.append(res)
            real_spend += res.budget_snapshot.real_api_spend_usd

    # Repeat determinism pass on MEDIUM + Replay pass over captured traces
    repeat_diffs: list[str] = []
    for arm in _GATE_ARMS:
        rep_dir = work_dir / f"repeat_MEDIUM_{arm.value}"
        rep_res, _ = execute_arm_run(
            arm_name=arm,
            track="netflow",
            seed=101,
            tier=BudgetTier.MEDIUM,
            execution_mode=execution_mode,
            model_id=model_id,
            run_dir=rep_dir,
            temperature=temperature,
        )
        all_runs.append(rep_res)
        real_spend += rep_res.budget_snapshot.real_api_spend_usd
        if execution_mode == ExecutionMode.MOCK_MECHANICS:
            orig = primary_runs[(arm, BudgetTier.MEDIUM)]
            if (
                rep_res.final_state_hash != orig.final_state_hash
                or rep_res.oracle_score.composite_score != orig.oracle_score.composite_score
                or abs(rep_res.budget_snapshot.spent_usd - orig.budget_snapshot.spent_usd) > 0.0
            ):
                repeat_diffs.append(f"repeat_mismatch:{arm.value}")

    replay_diffs: list[str] = []
    replay_real_spend = 0.0
    for arm in (ArmName.SAS, ArmName.MAS_GUIDED_T1):
        src_trace = run_dirs[(arm, BudgetTier.MEDIUM)] / "traces.jsonl"
        rpl_dir = work_dir / f"replay_MEDIUM_{arm.value}"
        rpl_res, _ = execute_arm_run(
            arm_name=arm,
            track="netflow",
            seed=101,
            tier=BudgetTier.MEDIUM,
            execution_mode=ExecutionMode.REPLAY,
            model_id=model_id,
            run_dir=rpl_dir,
            temperature=temperature,
            replay_traces_path=src_trace,
        )
        all_runs.append(rpl_res)
        replay_real_spend += rpl_res.budget_snapshot.real_api_spend_usd
        orig = primary_runs[(arm, BudgetTier.MEDIUM)]
        if (
            rpl_res.final_state_hash != orig.final_state_hash
            or rpl_res.oracle_score.composite_score != orig.oracle_score.composite_score
            or abs(rpl_res.budget_snapshot.spent_usd - orig.budget_snapshot.spent_usd) > 0.0
        ):
            replay_diffs.append(f"replay_mismatch:{arm.value}")

    # 1 & 2. Overdraft checks
    max_usd_ratio = max(
        (r.budget_snapshot.spent_usd / max(r.budget_snapshot.max_usd, 1e-12) for r in all_runs),
        default=0.0,
    )
    max_su_ratio = max(
        (
            r.budget_snapshot.spent_solver_units / max(r.budget_snapshot.max_solver_units, 1e-12)
            for r in all_runs
        ),
        default=0.0,
    )
    overdraft_usd_ok = (max_usd_ratio <= 1.0) and all(
        not r.budget_snapshot.overdraft_detected for r in all_runs
    )
    overdraft_su_ok = max_su_ratio <= 1.0

    # 3. Cached pricing arithmetic independently verified from ledger.jsonl
    sas_cached_tokens = 0
    max_pricing_err = 0.0
    for (arm, _tier), r_dir in run_dirs.items():
        ledger_file = r_dir / "ledger.jsonl"
        for line in ledger_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("kind") != "llm_call":
                continue
            usage = TokenUsage(
                input_tokens_uncached=int(entry["input_tokens_uncached"]),
                input_tokens_cached=int(entry["input_tokens_cached"]),
                output_tokens=int(entry["output_tokens"]),
                thinking_tokens=int(entry["thinking_tokens"]),
            )
            if arm == ArmName.SAS:
                sas_cached_tokens += usage.input_tokens_cached
            expected_usd = float(pricing.compute_cost_decimal(str(entry["model_id"]), usage))
            err = abs(float(entry["usd_cost"]) - expected_usd)
            max_pricing_err = max(max_pricing_err, err)

    pricing_ok = (sas_cached_tokens > 0) and (max_pricing_err <= 1e-12)

    # 4. Reproducibility & replay
    repro_ok = (len(repeat_diffs) == 0) and (len(replay_diffs) == 0) and (replay_real_spend == 0.0)

    # 5. Zero unbilled calls
    unbilled_mismatches: list[str] = []
    for idx, r in enumerate(all_runs):
        if r.llm_dispatch_count != r.budget_snapshot.total_llm_calls:
            unbilled_mismatches.append(f"run_{idx}_{r.arm_name.value}_llm")
        if sum(r.env_call_counts.values()) != r.budget_snapshot.total_solver_calls:
            unbilled_mismatches.append(f"run_{idx}_{r.arm_name.value}_solver")
    unbilled_ok = len(unbilled_mismatches) == 0

    checks = (
        GateCheck(
            name="zero_overdraft_usd",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if overdraft_usd_ok else CheckStatus.FAIL,
            threshold="<= 1.00 * max_usd",
            measured=round(max_usd_ratio, 6),
            detail=f"Max spent_usd / max_usd across {len(all_runs)} runs = {max_usd_ratio:.6f}",
        ),
        GateCheck(
            name="zero_overdraft_solver",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if overdraft_su_ok else CheckStatus.FAIL,
            threshold="<= 1.00 * max_solver_units",
            measured=round(max_su_ratio, 6),
            detail=f"Max spent_su / max_su across {len(all_runs)} runs = {max_su_ratio:.6f}",
        ),
        GateCheck(
            name="exact_cached_pricing_arithmetic",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if pricing_ok else CheckStatus.FAIL,
            threshold="cached_tok > 0 AND max_err <= 1e-12",
            measured=float(f"{max_pricing_err:.3e}"),
            detail=f"SAS cached tokens={sas_cached_tokens}, max Decimal err={max_pricing_err:.3e}",
        ),
        GateCheck(
            name="bit_for_bit_reproducibility_and_replay",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if repro_ok else CheckStatus.FAIL,
            threshold="0 mismatches AND replay_real_spend == 0.0",
            measured=len(repeat_diffs) + len(replay_diffs),
            detail=(
                f"repeat_diffs={repeat_diffs}, replay_diffs={replay_diffs}, "
                f"replay_real_spend={replay_real_spend}"
            ),
        ),
        GateCheck(
            name="zero_unbilled_calls",
            check_class=CheckClass.FIXED,
            status=CheckStatus.PASS if unbilled_ok else CheckStatus.FAIL,
            threshold="0 unbilled LLM or solver calls",
            measured=len(unbilled_mismatches),
            detail=f"mismatches={unbilled_mismatches}",
        ),
    )

    verdict, verdict_detail = aggregate_verdict(checks)
    per_run_summary: dict[str, Any] = {
        f"{tier.value}:{arm.value}": {
            "status": res.status,
            "stop_reason": res.stop_reason,
            "compactions": res.compactions,
            "spent_usd": res.budget_snapshot.spent_usd,
            "max_usd": res.budget_snapshot.max_usd,
            "stranded_usd_at_stop": res.budget_snapshot.stranded_usd_at_stop,
            "spent_solver_units": res.budget_snapshot.spent_solver_units,
            "max_solver_units": res.budget_snapshot.max_solver_units,
            "stranded_su_at_stop": res.budget_snapshot.stranded_su_at_stop,
            "cached_input_token_share": res.cached_input_token_share,
            "composite_score": res.oracle_score.composite_score,
        }
        for (arm, tier), res in primary_runs.items()
    }
    report = GateReport(
        gate_id="gate-s1",
        title=f"[{execution_mode.value}] Gate S1 — Budget & Replay Integrity",
        execution_mode=execution_mode,
        model_id=model_id,
        verdict=verdict,
        verdict_detail=verdict_detail,
        checks=checks,
        metrics={
            "n_total_runs": len(all_runs),
            "sas_cached_tokens_total": sas_cached_tokens,
            "max_pricing_error_usd": max_pricing_err,
            "max_usd_ratio": max_usd_ratio,
            "max_solver_ratio": max_su_ratio,
            "stop_reasons": count_stop_reasons(all_runs),
            "runs": per_run_summary,
        },
        provenance=build_gate_provenance(
            execution_mode=execution_mode,
            model_id=model_id,
            temperature=temperature,
            real_api_spend_usd=real_spend,
        ),
        generated_utc=utc_now_iso(),
    )
    write_gate_report(report, reports_dir)
    return report
