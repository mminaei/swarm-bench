# gate-s3: [MOCK_MECHANICS] Gate S3 — Coordination Efficiency & Scheduler Targeting

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (scheduler_top_half_solver_share)`
- **Generated UTC:** `2026-12-10T15:12:51.769092+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| coordination_token_reduction_pct | FIXED | PASS | >= 0.60 (non-zero symmetric numerator & denominator) | 0.9354 | - | mean MAS-Prose share=0.2867, MAS-TypedGate share=0.0185, MAS-Guided-T1 share=0.0216, reduction=93.5% |
| scheduler_top_half_solver_share | CALIBRATE | FAIL | >= 0.70 | 0.607 | - | Mean top-half worker solver share across seeds 101..105 = 60.7% (per-seed={'101': 0.562, '102': 0.714, '103': 0.55, '104': 0.625, '105': 0.583}) |
| zero_overdraft | FIXED | PASS | <= 1.00 * cap | True | - | Checked all 15 Gate S3 runs against USD and SU caps |

## Provenance & Metrics

- **Git Commit:** `595407afe662ff00a6eff409642b13038acf7ac5`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "coordination_share": {
    "MAS-Guided-T1": {
      "mean": 0.02157311277328657
    },
    "MAS-Prose": {
      "iqr": 0.006968108039214438,
      "mean": 0.28671935477473687,
      "median": 0.287346779313376
    },
    "MAS-TypedGate": {
      "iqr": 0.0032408570550126886,
      "mean": 0.018509549046049054,
      "median": 0.019173039635436658
    }
  },
  "coordination_token_reduction_pct": 0.9354436708306936,
  "scheduler_top_half_solver_share": {
    "iqr": 0.0625,
    "mean": 0.6070238095238095,
    "median": 0.5833333333333334,
    "per_seed": {
      "101": 0.5625,
      "102": 0.7142857142857143,
      "103": 0.55,
      "104": 0.625,
      "105": 0.5833333333333334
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
