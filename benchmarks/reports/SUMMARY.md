# [MOCK_MECHANICS] swarm-bench Acceptance Summary

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

## Gate Verdicts (S1-S5)

| Gate | Title | Execution Mode | Verdict | Detail | Key Metrics | Report |
|---|---|---|---|---|---|---|
| GATE-S1 | [MOCK_MECHANICS] Gate S1 — Budget & Replay Integrity | `MOCK_MECHANICS` | `PASS` | `PASS` | runs=14, max_pricing_err=0.00e+00 | [gate-s1.md](gate-s1.md) |
| GATE-S2 | [MOCK_MECHANICS] Gate S2 — State Safety & Anti-Corruption | `MOCK_MECHANICS` | `PASS` | `PASS` | TypedGate=0/20, Guided=0/20, Prose=20/20 | [gate-s2.md](gate-s2.md) |
| GATE-S3 | [MOCK_MECHANICS] Gate S3 — Coordination Efficiency & Scheduler Targeting | `MOCK_MECHANICS` | `FAIL` | `FAIL (scheduler_top_half_solver_share)` | coord_reduction=94.9%, top_half_su=55.0% | [gate-s3.md](gate-s3.md) |
| GATE-S4 | [MOCK_MECHANICS] Gate S4 — Matched-Budget Head-to-Head | `MOCK_MECHANICS` | `FAIL` | `FAIL (SAS_WINS)` | guided_beats_sas_medium:0.0 | [gate-s4.md](gate-s4.md) |
| GATE-S5 | [MOCK_MECHANICS] Gate S5 — Tier-2 Black-Box Generalization | `MOCK_MECHANICS` | `FAIL` | `FAIL (SAS_WINS)` | guided_t2_beats_sas_medium_high:-6.2578 | [gate-s5.md](gate-s5.md) |

## Charts

### pareto_score_vs_usd (`MOCK_MECHANICS`)

![pareto_score_vs_usd](charts/pareto_score_vs_usd.png)

- Vector version: [pareto_score_vs_usd.svg](charts/pareto_score_vs_usd.svg)

### state_corruption_rate (`MOCK_MECHANICS`)

![state_corruption_rate](charts/state_corruption_rate.png)

- Vector version: [state_corruption_rate.svg](charts/state_corruption_rate.svg)

### coordination_token_share (`MOCK_MECHANICS`)

![coordination_token_share](charts/coordination_token_share.png)

- Vector version: [coordination_token_share.svg](charts/coordination_token_share.svg)

## Provenance

| Field | Value |
|---|---|
| Execution Mode | `MOCK_MECHANICS` |
| Model ID(s) | `mock-frontier-v1` |
| Real API Spend (USD) | `0.0` |
| Git Commit | `511ddd54183c71ddd7fda845aa1c762622ae3b9b` |
| Pricing SHA-256 | `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc` |
| Track 2 (`netflow`) Seeds | `[101, 102, 103, 104, 105]` |
| Track 1 (`ressim`) Seeds | `[201, 202, 203, 204, 205]` |
