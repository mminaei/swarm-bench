from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from swarmbench import __version__
from swarmbench.config import ArmName, BudgetTier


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

    report_parser = subparsers.add_parser("report", help="Generate summary reports and charts.")
    report_parser.add_argument("--reports-dir", type=str, default="benchmarks/reports")
    report_parser.add_argument("--out", type=str, default="benchmarks/reports")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for swarmbench."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "version":
        print(f"swarmbench {__version__}")
        return 0

    if args.command in {"run", "gate"}:
        print("Error: Wired in Task 13", file=sys.stderr)
        return 2

    if args.command == "report":
        print("Error: Wired in Task 14", file=sys.stderr)
        return 2

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
