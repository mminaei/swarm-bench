# gate-s3: [MOCK_MECHANICS] Gate S3 — Coordination Efficiency & Scheduler Targeting

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `PASS`
- **Generated UTC:** `2026-12-12T20:18:52.385068+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| coordination_token_reduction_pct | FIXED | PASS | >= 0.60 (non-zero symmetric numerator & denominator) | 0.9359 | - | mean MAS-Prose share=0.2587, MAS-TypedGate share=0.0166, MAS-Guided-T1 share=0.0117, reduction=93.6% |
| scheduler_top_half_solver_share | CALIBRATE | PASS | >= 0.70 | 0.7579 | - | Mean top-half worker solver share across seeds 101..105 = 75.8% (per-seed={'101': 0.632, '102': 0.789, '103': 0.706, '104': 0.812, '105': 0.85}) |
| zero_overdraft | FIXED | PASS | <= 1.00 * cap | True | - | Checked all 15 Gate S3 runs against USD and SU caps |

## Provenance & Metrics

- **Git Commit:** `95df9d215860ce2d2236a02f592e3bdf1a53f70b`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "compactions": {
    "MAS-Guided-T1": 0,
    "MAS-Prose": 0,
    "MAS-TypedGate": 0
  },
  "coordination_share": {
    "MAS-Guided-T1": {
      "mean": 0.011747953487918865
    },
    "MAS-Prose": {
      "iqr": 0.008165007442589522,
      "mean": 0.2586991942741762,
      "median": 0.25478197320341045
    },
    "MAS-TypedGate": {
      "iqr": 0.005638531534724515,
      "mean": 0.016577670259727267,
      "median": 0.015236590389661691
    }
  },
  "coordination_token_reduction_pct": 0.935919126821254,
  "mean_stranded_usd_at_stop": {
    "MAS-Guided-T1": 0.0,
    "MAS-Prose": 0.010770749999999999,
    "MAS-TypedGate": 0.05875470000000001
  },
  "scheduler_top_half_solver_share": {
    "iqr": 0.10661764705882348,
    "mean": 0.7578869969040248,
    "median": 0.7894736842105263,
    "per_seed": {
      "101": 0.631578947368421,
      "102": 0.7894736842105263,
      "103": 0.7058823529411765,
      "104": 0.8125,
      "105": 0.85
    }
  },
  "seeds": [
    101,
    102,
    103,
    104,
    105
  ],
  "stop_reasons": {
    "MAS-Guided-T1": {
      "all_branches_terminal": 5
    },
    "MAS-Prose": {
      "reservation_refused": 5
    },
    "MAS-TypedGate": {
      "reservation_refused": 5
    }
  },
  "tier": "MEDIUM"
}
```
