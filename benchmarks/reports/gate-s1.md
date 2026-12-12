# gate-s1: [MOCK_MECHANICS] Gate S1 — Budget & Replay Integrity

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `PASS`
- **Generated UTC:** `2026-12-12T20:18:42.827833+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_usd | FIXED | PASS | <= 1.00 * max_usd | 0.999969 | - | Max spent_usd / max_usd across 14 runs = 0.999969 |
| zero_overdraft_solver | FIXED | PASS | <= 1.00 * max_solver_units | 0.875 | - | Max spent_su / max_su across 14 runs = 0.875000 |
| exact_cached_pricing_arithmetic | FIXED | PASS | cached_tok > 0 AND max_err <= 1e-12 | 0.0 | - | SAS cached tokens=182957, max Decimal err=0.000e+00 |
| bit_for_bit_reproducibility_and_replay | FIXED | PASS | 0 mismatches AND replay_real_spend == 0.0 | 0 | - | repeat_diffs=[], replay_diffs=[], replay_real_spend=0.0 |
| zero_unbilled_calls | FIXED | PASS | 0 unbilled LLM or solver calls | 0 | - | mismatches=[] |

## Provenance & Metrics

- **Git Commit:** `95df9d215860ce2d2236a02f592e3bdf1a53f70b`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "max_pricing_error_usd": 0.0,
  "max_solver_ratio": 0.875,
  "max_usd_ratio": 0.99996875,
  "n_total_runs": 14,
  "runs": {
    "LOW:MAS-Guided-T1": {
      "cached_input_token_share": 0.3742541618592385,
      "compactions": 0,
      "composite_score": 47.92722843449258,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 21.0,
      "spent_usd": 0.06853325,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "no_fundable_grant",
      "stranded_su_at_stop": 0.0,
      "stranded_usd_at_stop": 0.0
    },
    "LOW:MAS-Prose": {
      "cached_input_token_share": 0.24984136140755697,
      "compactions": 0,
      "composite_score": 0.0,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 6.0,
      "spent_usd": 0.05810275,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 18.0,
      "stranded_usd_at_stop": 0.02189725
    },
    "LOW:MAS-TypedGate": {
      "cached_input_token_share": 0.2565470031043541,
      "compactions": 0,
      "composite_score": 23.077025971293587,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 5.0,
      "spent_usd": 0.03103575,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 19.0,
      "stranded_usd_at_stop": 0.04896425
    },
    "LOW:SAS": {
      "cached_input_token_share": 0.6220569609976293,
      "compactions": 0,
      "composite_score": 72.05530362681773,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 4.0,
      "spent_usd": 0.0799975,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 20.0,
      "stranded_usd_at_stop": 2.5e-06
    },
    "MEDIUM:MAS-Guided-T1": {
      "cached_input_token_share": 0.647195091877835,
      "compactions": 0,
      "composite_score": 89.65635450945454,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 38.5,
      "spent_usd": 0.18554175,
      "status": "COMPLETED",
      "stop_reason": "all_branches_terminal",
      "stranded_su_at_stop": 0.0,
      "stranded_usd_at_stop": 0.0
    },
    "MEDIUM:MAS-Prose": {
      "cached_input_token_share": 0.3685287324805163,
      "compactions": 0,
      "composite_score": 0.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 15.0,
      "spent_usd": 0.23645125,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 45.0,
      "stranded_usd_at_stop": 0.01354875
    },
    "MEDIUM:MAS-TypedGate": {
      "cached_input_token_share": 0.04248671878089614,
      "compactions": 0,
      "composite_score": 48.082866181453625,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 15.0,
      "spent_usd": 0.20034575,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 45.0,
      "stranded_usd_at_stop": 0.04965425
    },
    "MEDIUM:SAS": {
      "cached_input_token_share": 0.6993927027628156,
      "compactions": 2,
      "composite_score": 90.42049588221488,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 8.5,
      "spent_usd": 0.22954925,
      "status": "BUDGET_EXHAUSTED",
      "stop_reason": "reservation_refused",
      "stranded_su_at_stop": 51.5,
      "stranded_usd_at_stop": 0.02045075
    }
  },
  "sas_cached_tokens_total": 182957,
  "stop_reasons": {
    "all_branches_terminal": 3,
    "no_fundable_grant": 1,
    "reservation_refused": 10
  }
}
```
