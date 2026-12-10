# gate-s1: [MOCK_MECHANICS] Gate S1 — Budget & Replay Integrity

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `PASS`
- **Generated UTC:** `2026-12-10T07:30:56.520243+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_usd | FIXED | PASS | <= 1.00 * max_usd | 0.978828 | - | Max spent_usd / max_usd across 14 runs = 0.978828 |
| zero_overdraft_solver | FIXED | PASS | <= 1.00 * max_solver_units | 0.875 | - | Max spent_su / max_su across 14 runs = 0.875000 |
| exact_cached_pricing_arithmetic | FIXED | PASS | cached_tok > 0 AND max_err <= 1e-12 | 0.0 | - | SAS cached tokens=290553, max Decimal err=0.000e+00 |
| bit_for_bit_reproducibility_and_replay | FIXED | PASS | 0 mismatches AND replay_real_spend == 0.0 | 0 | - | repeat_diffs=[], replay_diffs=[], replay_real_spend=0.0 |
| zero_unbilled_calls | FIXED | PASS | 0 unbilled LLM or solver calls | 0 | - | mismatches=[] |

## Provenance & Metrics

- **Git Commit:** `511ddd54183c71ddd7fda845aa1c762622ae3b9b`
- **Pricing SHA-256:** `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc`
- **Real API Spend (USD):** `0.0`

```json
{
  "max_pricing_error_usd": 0.0,
  "max_solver_ratio": 0.875,
  "max_usd_ratio": 0.9788281249999999,
  "n_total_runs": 14,
  "runs": {
    "LOW:MAS-Guided-T1": {
      "cached_input_token_share": 0.4488354011020588,
      "composite_score": 65.0,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 21.0,
      "spent_usd": 0.06664925,
      "status": "BUDGET_EXHAUSTED"
    },
    "LOW:MAS-Prose": {
      "cached_input_token_share": 0.0,
      "composite_score": 0.0,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 6.0,
      "spent_usd": 0.0686525,
      "status": "BUDGET_EXHAUSTED"
    },
    "LOW:MAS-TypedGate": {
      "cached_input_token_share": 0.0,
      "composite_score": 0.0,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 6.0,
      "spent_usd": 0.02146,
      "status": "BUDGET_EXHAUSTED"
    },
    "LOW:SAS": {
      "cached_input_token_share": 0.6874930990425414,
      "composite_score": 45.13351100233451,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 3.0,
      "spent_usd": 0.07830625,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:MAS-Guided-T1": {
      "cached_input_token_share": 0.6878720855220717,
      "composite_score": 65.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 33.5,
      "spent_usd": 0.15815275,
      "status": "COMPLETED"
    },
    "MEDIUM:MAS-Prose": {
      "cached_input_token_share": 0.0,
      "composite_score": 0.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 13.5,
      "spent_usd": 0.2273275,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:MAS-TypedGate": {
      "cached_input_token_share": 0.6020052135552436,
      "composite_score": 53.14630991944597,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 23.0,
      "spent_usd": 0.143121,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:SAS": {
      "cached_input_token_share": 0.8251216961621858,
      "composite_score": 65.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 9.0,
      "spent_usd": 0.2401995,
      "status": "BUDGET_EXHAUSTED"
    }
  },
  "sas_cached_tokens_total": 290553
}
```
