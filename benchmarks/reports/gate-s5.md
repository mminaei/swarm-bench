# gate-s5: [MOCK_MECHANICS] Gate S5 — Tier-2 Black-Box Generalization

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-10T07:32:05.716708+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_adjoint_calls_enforced | FIXED | PASS | 0 adjoint calls across all Gate S5 runs | 0 | - | Observed evaluate_adjoint calls = 0 |
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S5 runs within USD and solver-unit budgets |
| guided_t2_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T2 physical/bounds invariants verified at MEDIUM & HIGH |
| guided_t2_beats_sas_medium_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | -6.2578 | SAS_WINS | MEDIUM mean=-6.258 [-14.010, -0.782]; HIGH mean=-1.991 [-4.409, +0.000] |
| guided_t2_beats_mas_prose_medium_high | CALIBRATE | MARGINAL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 6.0 | - | MEDIUM mean=+24.088 [+2.202, +47.000]; HIGH mean=+6.000 [-21.000, +39.000] |
| low_tier_head_to_head | REPORT | INFO | observational report | -11.5172 | - | (MAS-Guided-T2 - SAS) LOW: mean=-11.517, 95% CI=[-33.656, +8.572] |

## Provenance & Metrics

- **Git Commit:** `511ddd54183c71ddd7fda845aa1c762622ae3b9b`
- **Pricing SHA-256:** `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc`
- **Real API Spend (USD):** `0.0`

```json
{
  "n_total_runs": 45,
  "paired_bootstrap": {
    "netflow": {
      "guided_t2_minus_mas_prose": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 39.0,
          "ci_low": -21.0,
          "exact_sign_losses": 1,
          "exact_sign_ties": 3,
          "exact_sign_wins": 1,
          "iqr_diff": 0.0,
          "mean_diff": 6.0,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 27.895466141333163,
          "ci_low": -12.996741897275493,
          "exact_sign_losses": 2,
          "exact_sign_ties": 0,
          "exact_sign_wins": 3,
          "iqr_diff": 37.833094872990216,
          "mean_diff": 8.529553221224294,
          "median_diff": 21.02940441182224,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 47.0,
          "ci_low": 2.2019688988027992,
          "exact_sign_losses": 1,
          "exact_sign_ties": 0,
          "exact_sign_wins": 4,
          "iqr_diff": 27.652162842338782,
          "mean_diff": 24.087611345246103,
          "median_diff": 20.0,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_t2_minus_sas": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 0.0,
          "ci_low": -4.409363373745059,
          "exact_sign_losses": 2,
          "exact_sign_ties": 3,
          "exact_sign_wins": 0,
          "iqr_diff": 3.908793662451039,
          "mean_diff": -1.9909602795751582,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 8.571765127586568,
          "ci_low": -33.65630160405037,
          "exact_sign_losses": 3,
          "exact_sign_ties": 1,
          "exact_sign_wins": 1,
          "iqr_diff": 20.414793374714048,
          "mean_diff": -11.517228469450064,
          "median_diff": -6.50615791000385,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": -0.7817587324902078,
          "ci_low": -14.0097849244132,
          "exact_sign_losses": 3,
          "exact_sign_ties": 2,
          "exact_sign_wins": 0,
          "iqr_diff": 6.046007735424752,
          "mean_diff": -6.257821405351241,
          "median_diff": -3.908793662451039,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      }
    }
  },
  "total_adjoint_calls": 0,
  "tracks": {
    "netflow": {
      "HIGH": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 58.0,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6878270147988104,
          "mean_coarse_calls": 56.0,
          "mean_simulated_wall_time_s": 28.07128348020604,
          "mean_solver_units": 37.6,
          "mean_usd": 0.14953585,
          "mean_wall_time_s": 1.1115546010027173,
          "median": 65.0,
          "min": 30.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 30.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 52.0,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.0,
          "mean_coarse_calls": 80.0,
          "mean_simulated_wall_time_s": 179.05915842660005,
          "mean_solver_units": 20.0,
          "mean_usd": 0.59169,
          "mean_wall_time_s": 0.8432093599985819,
          "median": 65.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 0.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 71.04600773542475,
          "mean": 59.99096027957516,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.8842698703221104,
          "mean_coarse_calls": 65.0,
          "mean_simulated_wall_time_s": 130.80707286137218,
          "mean_solver_units": 28.45,
          "mean_usd": 0.57773325,
          "mean_wall_time_s": 0.7708917481970274,
          "median": 65.0,
          "min": 33.90879366245104,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 71.04600773542475,
            "104": 33.90879366245104,
            "105": 65.0
          }
        }
      },
      "LOW": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.2,
          "iqr": 45.0,
          "max": 65.0,
          "mean": 36.27817365488632,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.3577293303826184,
          "mean_coarse_calls": 24.6,
          "mean_simulated_wall_time_s": 14.093542857196297,
          "mean_solver_units": 15.35,
          "mean_usd": 0.0468549,
          "mean_wall_time_s": 0.30976772340072783,
          "median": 51.39086827443157,
          "min": 0.0,
          "per_seed_scores": {
            "101": 51.39086827443157,
            "102": 65.0,
            "103": 0.0,
            "104": 55.0,
            "105": 10.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.0,
          "iqr": 13.970595588177758,
          "max": 37.166905127009784,
          "mean": 27.74862043366202,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.0,
          "mean_coarse_calls": 16.0,
          "mean_simulated_wall_time_s": 29.397784004199202,
          "mean_solver_units": 4.0,
          "mean_usd": 0.07999300000000001,
          "mean_wall_time_s": 0.19331846079730894,
          "median": 27.605601453122564,
          "min": 20.0,
          "per_seed_scores": {
            "101": 20.0,
            "102": 37.166905127009784,
            "103": 27.605601453122564,
            "104": 33.97059558817776,
            "105": 20.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 23.98823252198438,
          "max": 65.0,
          "mean": 47.79540212433638,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.7011575264566365,
          "mean_coarse_calls": 11.0,
          "mean_simulated_wall_time_s": 23.475521979390177,
          "mean_solver_units": 4.55,
          "mean_usd": 0.07326915,
          "mean_wall_time_s": 0.11797494039637968,
          "median": 51.75639740008138,
          "min": 30.414793374714048,
          "per_seed_scores": {
            "101": 57.89702618443542,
            "102": 65.0,
            "103": 51.75639740008138,
            "104": 33.90879366245104,
            "105": 30.414793374714048
          }
        }
      },
      "MEDIUM": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 21.334305628880415,
          "max": 65.0,
          "mean": 53.73313887422391,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6045722682177783,
          "mean_coarse_calls": 47.2,
          "mean_simulated_wall_time_s": 21.64442482640792,
          "mean_solver_units": 29.8,
          "mean_usd": 0.1034804,
          "mean_wall_time_s": 0.691039485996589,
          "median": 65.0,
          "min": 30.0,
          "per_seed_scores": {
            "101": 43.665694371119585,
            "102": 65.0,
            "103": 65.0,
            "104": 30.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 45.0,
          "max": 55.87980048722785,
          "mean": 29.645527528977812,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.0,
          "mean_coarse_calls": 32.0,
          "mean_simulated_wall_time_s": 76.74247651920305,
          "mean_solver_units": 8.0,
          "mean_usd": 0.24987949999999998,
          "mean_wall_time_s": 0.4115543448016979,
          "median": 27.34783715766122,
          "min": 0.0,
          "per_seed_scores": {
            "101": 55.87980048722785,
            "102": 55.0,
            "103": 0.0,
            "104": 10.0,
            "105": 27.34783715766122
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 71.04600773542475,
          "mean": 59.99096027957516,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.8361914365225311,
          "mean_coarse_calls": 34.0,
          "mean_simulated_wall_time_s": 68.96503385219724,
          "mean_solver_units": 14.7,
          "mean_usd": 0.24170345000000001,
          "mean_wall_time_s": 0.368634816998383,
          "median": 65.0,
          "min": 33.90879366245104,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 71.04600773542475,
            "104": 33.90879366245104,
            "105": 65.0
          }
        }
      }
    }
  }
}
```
