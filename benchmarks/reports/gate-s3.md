# gate-s3: [MOCK_MECHANICS] Gate S3 — Coordination Efficiency & Scheduler Targeting

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (scheduler_top_half_solver_share)`
- **Generated UTC:** `2026-12-10T07:31:07.758098+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| coordination_token_reduction_pct | FIXED | PASS | >= 0.60 (non-zero symmetric numerator & denominator) | 0.9492 | - | mean MAS-Prose share=0.3668, MAS-TypedGate share=0.0186, MAS-Guided-T1 share=0.0227, reduction=94.9% |
| scheduler_top_half_solver_share | CALIBRATE | FAIL | >= 0.70 | 0.5499 | - | Mean top-half worker solver share across seeds 101..105 = 55.0% (per-seed={'101': 0.524, '102': 0.571, '103': 0.529, '104': 0.5, '105': 0.625}) |
| zero_overdraft | FIXED | PASS | <= 1.00 * cap | True | - | Checked all 15 Gate S3 runs against USD and SU caps |

## Provenance & Metrics

- **Git Commit:** `511ddd54183c71ddd7fda845aa1c762622ae3b9b`
- **Pricing SHA-256:** `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc`
- **Real API Spend (USD):** `0.0`

```json
{
  "coordination_share": {
    "MAS-Guided-T1": {
      "mean": 0.022658264730322297
    },
    "MAS-Prose": {
      "iqr": 0.006697047823028102,
      "mean": 0.3667759181128397,
      "median": 0.3692255338456739
    },
    "MAS-TypedGate": {
      "iqr": 0.004654329655591909,
      "mean": 0.01863669622386251,
      "median": 0.01898135968117552
    }
  },
  "coordination_token_reduction_pct": 0.9491877865925514,
  "scheduler_top_half_solver_share": {
    "iqr": 0.04761904761904756,
    "mean": 0.5499299719887956,
    "median": 0.5294117647058824,
    "per_seed": {
      "101": 0.5238095238095238,
      "102": 0.5714285714285714,
      "103": 0.5294117647058824,
      "104": 0.5,
      "105": 0.625
    }
  },
  "seeds": [
    101,
    102,
    103,
    104,
    105
  ],
  "tier": "MEDIUM"
}
```
