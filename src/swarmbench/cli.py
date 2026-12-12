from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from swarmbench import __version__
from swarmbench.config import DEFAULT_MOCK_MODEL_ID, ArmName, BudgetTier, ExecutionMode

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_repo_root_on_path() -> None:
    if (_REPO_ROOT / "benchmarks").is_dir():
        root_str = str(_REPO_ROOT)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

_MODE_MAP: dict[str, ExecutionMode] = {
    "mock": ExecutionMode.MOCK_MECHANICS,
    "live": ExecutionMode.LIVE_LLM_MEASURED,
    "replay": ExecutionMode.REPLAY,
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level swarmbench CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="swarmbench",
        description="Matched-budget swarm vs. single-agent benchmark suite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("version", help="Print the swarmbench package version.")

    run_parser = subparsers.add_parser("run", help="Run a single arm on a benchmark instance.")
    run_parser.add_argument(
        "--arm",
        choices=[arm.value for arm in ArmName],
        required=True,
    )
    run_parser.add_argument("--track", choices=["netflow", "ressim"], default="netflow")
    run_parser.add_argument("--seed", type=int, default=101)
    run_parser.add_argument(
        "--tier",
        choices=[tier.value for tier in BudgetTier],
        default=BudgetTier.MEDIUM.value,
    )
    run_parser.add_argument("--mode", choices=["mock", "live", "replay"], default="mock")
    run_parser.add_argument("--model", type=str, default=None)
    run_parser.add_argument("--trace", type=str, default=None)
    run_parser.add_argument("--out", type=str, default="runs/latest")
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional explicit per-arm step/round cap (default: None, budget-driven).",
    )
    run_parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=400,
        help="Uniform per-run LLM call safety backstop (default: 400).",
    )

    gate_parser = subparsers.add_parser("gate", help="Run acceptance gates S1-S5.")
    gate_parser.add_argument(
        "--gate",
        choices=["s1", "s2", "s3", "s4", "s5", "all"],
        default="all",
    )
    gate_parser.add_argument("--mode", choices=["mock", "live", "replay"], default="mock")
    gate_parser.add_argument("--model", type=str, default=None)
    gate_parser.add_argument("--track", choices=["netflow", "ressim", "both"], default="netflow")
    gate_parser.add_argument("--out", type=str, default="benchmarks/reports")
    gate_parser.add_argument("--work-dir", type=str, default="runs/gates")
    gate_parser.add_argument(
        "--strict-calibrate",
        action="store_true",
        help="Exit non-zero if any CALIBRATE check returns FAIL or MARGINAL.",
    )

    report_parser = subparsers.add_parser("report", help="Generate summary reports and charts.")
    report_parser.add_argument("--reports-dir", type=str, default="benchmarks/reports")
    report_parser.add_argument("--out", type=str, default="benchmarks/reports")

    return parser


def _resolve_model(mode: ExecutionMode, model: str | None) -> str:
    if model is not None:
        return model
    if mode == ExecutionMode.LIVE_LLM_MEASURED:
        raise ValueError("--model is required when --mode live is selected")
    return DEFAULT_MOCK_MODEL_ID


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for swarmbench."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"swarmbench {__version__}")
        return 0

    if args.command == "run":
        _ensure_repo_root_on_path()
        from benchmarks.gates.runner import execute_arm_run

        mode = _MODE_MAP[args.mode]
        try:
            model_id = _resolve_model(mode, args.model)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        res, _ = execute_arm_run(
            arm_name=ArmName(args.arm),
            track=args.track,
            seed=args.seed,
            tier=BudgetTier(args.tier),
            execution_mode=mode,
            model_id=model_id,
            run_dir=Path(args.out),
            replay_traces_path=Path(args.trace) if args.trace else None,
            max_steps=args.max_steps,
            max_llm_calls=args.max_llm_calls,
        )
        summary = {
            "arm": res.arm_name.value,
            "track": res.track,
            "seed": res.seed,
            "tier": res.budget_tier.value,
            "execution_mode": res.execution_mode.value,
            "status": res.status,
            "stop_reason": res.stop_reason,
            "compactions": res.compactions,
            "composite_score": res.oracle_score.composite_score,
            "invariants_passed": res.oracle_score.invariants_passed,
            "spent_usd": res.budget_snapshot.spent_usd,
            "stranded_usd_at_stop": res.budget_snapshot.stranded_usd_at_stop,
            "spent_solver_units": res.budget_snapshot.spent_solver_units,
            "stranded_su_at_stop": res.budget_snapshot.stranded_su_at_stop,
            "final_state_hash": res.final_state_hash,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if args.command == "gate":
        _ensure_repo_root_on_path()
        from benchmarks.gates.harness.models import CheckClass, CheckStatus, GateVerdict
        from benchmarks.gates.runner import run_gates

        mode = _MODE_MAP[args.mode]
        try:
            model_id = _resolve_model(mode, args.model)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        reports = run_gates(
            [args.gate],
            execution_mode=mode,
            model_id=model_id,
            reports_dir=Path(args.out),
            work_dir=Path(args.work_dir),
            track=args.track,
        )
        fixed_failed = False
        calibrate_failed = False
        for gate_id, report in reports.items():
            print(f"{gate_id} [{report.execution_mode.value}]: {report.verdict_detail}")
            for chk in report.checks:
                if chk.check_class == CheckClass.FIXED:
                    if (
                        chk.status == CheckStatus.SKIPPED
                        and chk.verdict_tag == "RESSIM_NOT_INSTALLED"
                    ):
                        continue
                    if chk.status != CheckStatus.PASS:
                        fixed_failed = True
            if report.verdict != GateVerdict.PASS:
                calibrate_failed = True

        if fixed_failed or (args.strict_calibrate and calibrate_failed):
            return 1
        return 0

    if args.command == "report":
        _ensure_repo_root_on_path()
        from benchmarks.reports import generate_all_charts, generate_summary_report

        reports_dir = Path(args.reports_dir)
        out_dir = Path(args.out)
        try:
            charts = generate_all_charts(reports_dir, out_dir / "charts")
            summary_json, summary_md = generate_summary_report(
                reports_dir, charts, out_dir=out_dir
            )
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(f"Generated {len(charts)} charts -> {out_dir / 'charts'}")
        print(f"Summary written -> {summary_json} and {summary_md}")
        return 0

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
