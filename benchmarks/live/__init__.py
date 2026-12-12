"""Versioned live rematch harness and paired replicate statistics (Task 25)."""

from __future__ import annotations

from benchmarks.live.rematch import (
    CostGuardError,
    MaxTokensAudit,
    RematchConfig,
    RematchResult,
    ReplayAuditResult,
    audit_run_replay,
    audit_trace_max_tokens,
    run_live_rematch,
)
from benchmarks.live.stats import (
    LIVE_HEADLINE_VERDICTS,
    PREREGISTERED_DECISION_RULE,
    LiveHeadlineVerdict,
    PairedComparisonSummary,
    RunObservation,
    SeedReplicateSummary,
    classify_paired_verdict,
    compute_arm_efficiency_summary,
    compute_paired_comparison,
    compute_pooled_within_seed_sd,
    compute_seed_replicate_summaries,
    summarize_tier_observations,
)

__all__ = [
    "LIVE_HEADLINE_VERDICTS",
    "PREREGISTERED_DECISION_RULE",
    "CostGuardError",
    "LiveHeadlineVerdict",
    "MaxTokensAudit",
    "PairedComparisonSummary",
    "RematchConfig",
    "RematchResult",
    "ReplayAuditResult",
    "RunObservation",
    "SeedReplicateSummary",
    "audit_run_replay",
    "audit_trace_max_tokens",
    "classify_paired_verdict",
    "compute_arm_efficiency_summary",
    "compute_paired_comparison",
    "compute_pooled_within_seed_sd",
    "compute_seed_replicate_summaries",
    "run_live_rematch",
    "summarize_tier_observations",
]
