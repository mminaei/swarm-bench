# gate-s4: [MOCK_MECHANICS] Gate S4 — Matched-Budget Head-to-Head

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-10T07:31:40.295135+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S4 runs within USD and solver-unit budgets |
| guided_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T1 physical/bounds invariant pass at MEDIUM & HIGH |
| guided_beats_sas_medium | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | 0.0 | SAS_WINS | (MAS-Guided-T1 - SAS) MEDIUM: mean=+0.000, 95% CI=[+0.000, +0.000], wins=0/5 |
| guided_beats_sas_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | -3.0944 | SAS_WINS | (MAS-Guided-T1 - SAS) HIGH: mean=-3.094, 95% CI=[-9.283, +0.000], wins=0/5 |
| guided_beats_mas_prose_medium_high | CALIBRATE | PASS | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 36.8822 | - | MEDIUM mean=+43.737 [+21.780, +65.000]; HIGH mean=+36.882 [+6.647, +65.000] |
| low_tier_head_to_head | REPORT | INFO | observational report | -19.163 | - | (MAS-Guided-T1 - SAS) LOW: mean=-19.163, 95% CI=[-48.027, +7.947] |

## Provenance & Metrics

- **Git Commit:** `511ddd54183c71ddd7fda845aa1c762622ae3b9b`
- **Pricing SHA-256:** `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc`
- **Real API Spend (USD):** `0.0`

```json
{
  "n_total_runs": 60,
  "paired_bootstrap": {
    "netflow": {
      "guided_minus_mas_prose": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 65.0,
          "ci_low": 6.64666348451947,
          "exact_sign_losses": 1,
          "exact_sign_ties": 1,
          "exact_sign_wins": 3,
          "iqr_diff": 65.0,
          "mean_diff": 36.88222116150649,
          "median_diff": 65.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 65.0,
          "ci_low": 9.304194624403806,
          "exact_sign_losses": 1,
          "exact_sign_ties": 1,
          "exact_sign_wins": 3,
          "iqr_diff": 65.0,
          "mean_diff": 37.76806487480127,
          "median_diff": 65.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 65.0,
          "ci_low": 21.779775912560343,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 51.42065507281541,
          "mean_diff": 43.73717129447806,
          "median_diff": 65.0,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_minus_sas": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 0.0,
          "ci_low": -9.283271104890513,
          "exact_sign_losses": 1,
          "exact_sign_ties": 4,
          "exact_sign_wins": 0,
          "iqr_diff": 0.0,
          "mean_diff": -3.094423701630171,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 7.946595599066197,
          "ci_low": -48.0267022004669,
          "exact_sign_losses": 2,
          "exact_sign_ties": 2,
          "exact_sign_wins": 1,
          "iqr_diff": 50.68146742835887,
          "mean_diff": -19.162995686138675,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 0.0,
          "ci_low": 0.0,
          "exact_sign_losses": 0,
          "exact_sign_ties": 5,
          "exact_sign_wins": 0,
          "iqr_diff": 0.0,
          "mean_diff": 0.0,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      }
    }
  },
  "tracks": {
    "netflow": {
      "HIGH": {
        "MAS-Guided-T1": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 61.90557629836983,
          "mean_cached_input_share": 0.6847558178027691,
          "mean_coordination_share": 0.02010718833597634,
          "mean_simulated_wall_time_s": 28.88597969219962,
          "mean_solver_units": 36.7,
          "mean_usd": 0.19876529999999998,
          "mean_wall_time_s": 0.799731499797781,
          "median": 65.0,
          "min": 49.52788149184914,
          "per_seed_scores": {
            "101": 49.52788149184914,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.6,
          "iqr": 60.11677568431669,
          "max": 65.0,
          "mean": 25.023355136863337,
          "mean_cached_input_share": 0.0,
          "mean_coordination_share": 0.33693356773324146,
          "mean_simulated_wall_time_s": 146.27164294660557,
          "mean_solver_units": 44.4,
          "mean_usd": 0.582046,
          "mean_wall_time_s": 1.0193979639996542,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 60.11677568431669,
            "102": 0.0,
            "103": 0.0,
            "104": 65.0,
            "105": 0.0
          }
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.7847661501740145,
          "mean_coordination_share": 0.008036143305732182,
          "mean_simulated_wall_time_s": 25.074662616000857,
          "mean_solver_units": 53.8,
          "mean_usd": 0.45528810000000003,
          "mean_wall_time_s": 1.3495151084061945,
          "median": 65.0,
          "min": 65.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.8792690935994086,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 113.10767676940478,
          "mean_solver_units": 18.0,
          "mean_usd": 0.5899793,
          "mean_wall_time_s": 0.6088440195977455,
          "median": 65.0,
          "min": 65.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        }
      },
      "LOW": {
        "MAS-Guided-T1": {
          "invariant_violation_rate": 0.2,
          "iqr": 50.68146742835887,
          "max": 65.0,
          "mean": 41.86370651432823,
          "mean_cached_input_share": 0.2830275931519953,
          "mean_coordination_share": 0.03502241835942206,
          "mean_simulated_wall_time_s": 13.171358883391367,
          "mean_solver_units": 14.2,
          "mean_usd": 0.044460299999999994,
          "mean_wall_time_s": 0.2548268614016706,
          "median": 65.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 14.318532571641128,
            "104": 65.0,
            "105": 0.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.8,
          "iqr": 0.0,
          "max": 20.478208197634785,
          "mean": 4.095641639526957,
          "mean_cached_input_share": 0.0,
          "mean_coordination_share": 0.40317454094221733,
          "mean_simulated_wall_time_s": 24.783785241399308,
          "mean_solver_units": 6.0,
          "mean_usd": 0.0662365,
          "mean_wall_time_s": 0.159662493201904,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 0.0,
            "103": 20.478208197634785,
            "104": 0.0,
            "105": 0.0
          }
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.6,
          "iqr": 10.0,
          "max": 36.61377749428315,
          "mean": 9.32275549885663,
          "mean_cached_input_share": 0.0,
          "mean_coordination_share": 0.049025252776772735,
          "mean_simulated_wall_time_s": 1.9975,
          "mean_solver_units": 5.7,
          "mean_usd": 0.021672,
          "mean_wall_time_s": 0.1031934405938955,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 36.61377749428315,
            "103": 0.0,
            "104": 10.0,
            "105": 0.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 61.0267022004669,
          "mean_cached_input_share": 0.6917333423266872,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 22.13775249980914,
          "mean_solver_units": 3.6,
          "mean_usd": 0.07845955,
          "mean_wall_time_s": 0.09334391099982894,
          "median": 65.0,
          "min": 45.13351100233451,
          "per_seed_scores": {
            "101": 45.13351100233451,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        }
      },
      "MEDIUM": {
        "MAS-Guided-T1": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.6361877750756577,
          "mean_coordination_share": 0.022658264730322297,
          "mean_simulated_wall_time_s": 22.57336818699609,
          "mean_solver_units": 28.0,
          "mean_usd": 0.13659335,
          "mean_wall_time_s": 0.6017193006031448,
          "median": 65.0,
          "min": 65.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.6,
          "iqr": 51.42065507281541,
          "max": 54.8934884547943,
          "mean": 21.26282870552194,
          "mean_cached_input_share": 0.0,
          "mean_coordination_share": 0.3667759181128397,
          "mean_simulated_wall_time_s": 67.05559270700265,
          "mean_solver_units": 13.8,
          "mean_usd": 0.2302045,
          "mean_wall_time_s": 0.34816484760085586,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 51.42065507281541,
            "103": 54.8934884547943,
            "104": 0.0,
            "105": 0.0
          }
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 62.629261983889194,
          "mean_cached_input_share": 0.6173744344151696,
          "mean_coordination_share": 0.01863669622386251,
          "mean_simulated_wall_time_s": 11.516960589799563,
          "mean_solver_units": 23.8,
          "mean_usd": 0.1459093,
          "mean_wall_time_s": 0.4929802622005809,
          "median": 65.0,
          "min": 53.14630991944597,
          "per_seed_scores": {
            "101": 53.14630991944597,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.8263036656938899,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 59.19034812200058,
          "mean_solver_units": 9.6,
          "mean_usd": 0.2409761,
          "mean_wall_time_s": 0.2830183256039163,
          "median": 65.0,
          "min": 65.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        }
      }
    }
  }
}
```
