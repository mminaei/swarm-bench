# gate-s1: [MOCK_MECHANICS] Gate S1 — Budget & Replay Integrity

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `PASS`
- **Generated UTC:** `2026-12-10T15:12:40.116510+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_usd | FIXED | PASS | <= 1.00 * max_usd | 0.968113 | - | Max spent_usd / max_usd across 14 runs = 0.968113 |
| zero_overdraft_solver | FIXED | PASS | <= 1.00 * max_solver_units | 0.875 | - | Max spent_su / max_su across 14 runs = 0.875000 |
| exact_cached_pricing_arithmetic | FIXED | PASS | cached_tok > 0 AND max_err <= 1e-12 | 0.0 | - | SAS cached tokens=269597, max Decimal err=0.000e+00 |
| bit_for_bit_reproducibility_and_replay | FIXED | PASS | 0 mismatches AND replay_real_spend == 0.0 | 0 | - | repeat_diffs=[], replay_diffs=[], replay_real_spend=0.0 |
| zero_unbilled_calls | FIXED | PASS | 0 unbilled LLM or solver calls | 0 | - | mismatches=[] |

## Provenance & Metrics

- **Git Commit:** `595407afe662ff00a6eff409642b13038acf7ac5`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "max_pricing_error_usd": 0.0,
  "max_solver_ratio": 0.875,
  "max_usd_ratio": 0.9681125,
  "n_total_runs": 14,
  "runs": {
    "LOW:MAS-Guided-T1": {
      "cached_input_token_share": 0.4618415025194686,
      "composite_score": 51.54104322592019,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 21.0,
      "spent_usd": 0.07270575,
      "status": "COMPLETED"
    },
    "LOW:MAS-Prose": {
      "cached_input_token_share": 0.33053264472365684,
      "composite_score": 0.0,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 6.0,
      "spent_usd": 0.077449,
      "status": "BUDGET_EXHAUSTED"
    },
    "LOW:MAS-TypedGate": {
      "cached_input_token_share": 0.0,
      "composite_score": 11.18587631424645,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 6.0,
      "spent_usd": 0.02123,
      "status": "BUDGET_EXHAUSTED"
    },
    "LOW:SAS": {
      "cached_input_token_share": 0.6436033397966048,
      "composite_score": 48.171089121739286,
      "max_solver_units": 24.0,
      "max_usd": 0.08,
      "spent_solver_units": 3.0,
      "spent_usd": 0.07010475,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:MAS-Guided-T1": {
      "cached_input_token_share": 0.6277661538461539,
      "composite_score": 65.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 26.0,
      "spent_usd": 0.1324815,
      "status": "COMPLETED"
    },
    "MEDIUM:MAS-Prose": {
      "cached_input_token_share": 0.46684136479331567,
      "composite_score": 0.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 18.0,
      "spent_usd": 0.21991725,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:MAS-TypedGate": {
      "cached_input_token_share": 0.5918226367031496,
      "composite_score": 41.997417636519366,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 22.0,
      "spent_usd": 0.1343075,
      "status": "BUDGET_EXHAUSTED"
    },
    "MEDIUM:SAS": {
      "cached_input_token_share": 0.8161194153166117,
      "composite_score": 65.0,
      "max_solver_units": 60.0,
      "max_usd": 0.25,
      "spent_solver_units": 9.0,
      "spent_usd": 0.239192,
      "status": "BUDGET_EXHAUSTED"
    }
  },
  "sas_cached_tokens_total": 269597
}
```
