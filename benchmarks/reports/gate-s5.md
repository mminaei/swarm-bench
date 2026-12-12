# gate-s5: [MOCK_MECHANICS] Gate S5 — Tier-2 Black-Box Generalization

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-12T20:19:45.406515+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_adjoint_calls_enforced | FIXED | PASS | 0 adjoint calls across all Gate S5 runs | 0 | - | Observed evaluate_adjoint calls = 0 |
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S5 runs within USD and solver-unit budgets |
| guided_t2_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T2 physical/bounds invariants verified at MEDIUM & HIGH |
| guided_t2_beats_sas_medium_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | -0.4164 | SAS_WINS | MEDIUM mean=-0.416 [-9.416, +6.630]; HIGH mean=+14.986 [+4.372, +25.600] |
| guided_t2_beats_mas_prose_medium_high | CALIBRATE | PASS | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 27.7295 | - | MEDIUM mean=+38.047 [+28.776, +44.504]; HIGH mean=+27.730 [+19.566, +34.479] |
| low_tier_head_to_head | REPORT | INFO | observational report | 3.3328 | - | (MAS-Guided-T2 - SAS) LOW: mean=+3.333, 95% CI=[-23.879, +31.147] |

## Provenance & Metrics

- **Git Commit:** `95df9d215860ce2d2236a02f592e3bdf1a53f70b`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "n_total_runs": 45,
  "paired_bootstrap": {
    "netflow": {
      "guided_t2_minus_mas_prose": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 34.47880627877654,
          "ci_low": 19.566006576852754,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 10.681616520862107,
          "mean_diff": 27.729524949052017,
          "median_diff": 31.105703952217105,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 36.0971463357112,
          "ci_low": -5.653250234502875,
          "exact_sign_losses": 1,
          "exact_sign_ties": 0,
          "exact_sign_wins": 4,
          "iqr_diff": 18.29259380007472,
          "mean_diff": 17.180050500254858,
          "median_diff": 14.226552627207731,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 44.50404814843388,
          "ci_low": 28.775967103758546,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 6.588418784631692,
          "mean_diff": 38.0473362998308,
          "median_diff": 41.045381892625,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_t2_minus_sas": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 25.599897107292044,
          "ci_low": 4.371778423604297,
          "exact_sign_losses": 1,
          "exact_sign_ties": 0,
          "exact_sign_wins": 4,
          "iqr_diff": 20.223763000765018,
          "mean_diff": 14.98583776544817,
          "median_diff": 15.028371488549084,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 31.147380497790827,
          "ci_low": -23.87937189946397,
          "exact_sign_losses": 2,
          "exact_sign_ties": 0,
          "exact_sign_wins": 3,
          "iqr_diff": 16.71767493387072,
          "mean_diff": 3.3327775553404377,
          "median_diff": 8.227021854093621,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 6.629919904330353,
          "ci_low": -9.416001222108315,
          "exact_sign_losses": 2,
          "exact_sign_ties": 0,
          "exact_sign_wins": 3,
          "iqr_diff": 4.652043279125934,
          "mean_diff": -0.41637922049647075,
          "median_diff": 2.1518897203687075,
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
          "iqr": 24.304379078510955,
          "max": 89.6340627488446,
          "mean": 76.99926014903147,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.7463526008359302,
          "mean_coarse_calls": 153.0,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 49.08026587779169,
          "mean_solver_units": 65.85,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.3071935,
          "mean_wall_time_s": 0.9346746216004249,
          "median": 84.05021909896482,
          "min": 60.551524382961986,
          "per_seed_scores": {
            "101": 60.551524382961986,
            "102": 84.05021909896482,
            "103": 89.6340627488446,
            "104": 63.22805771793751,
            "105": 87.53243679644847
          },
          "stop_reasons": {
            "all_branches_terminal": 5
          },
          "total_compactions": 0
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.0,
          "iqr": 6.04902756690759,
          "max": 60.00281446736838,
          "mean": 49.269735199979465,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.46508335726203526,
          "mean_coarse_calls": 334.8,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 206.65901529041815,
          "mean_solver_units": 83.7,
          "mean_stranded_su_at_stop": 36.3,
          "mean_stranded_usd_at_stop": 4.45e-06,
          "mean_usd": 0.5999955499999999,
          "mean_wall_time_s": 2.077378139400389,
          "median": 53.71892018047035,
          "min": 25.822503230503443,
          "per_seed_scores": {
            "101": 25.822503230503443,
            "102": 60.00281446736838,
            "103": 53.71892018047035,
            "104": 50.37770527732377,
            "105": 56.42673284423136
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 5.865621294967866,
          "max": 69.02184761041573,
          "mean": 62.013422383583304,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.7802919907600885,
          "mean_coarse_calls": 129.6,
          "mean_compactions": 5.0,
          "mean_simulated_wall_time_s": 139.32908049955387,
          "mean_solver_units": 45.8,
          "mean_stranded_su_at_stop": 74.2,
          "mean_stranded_usd_at_stop": 0.0061601,
          "mean_usd": 0.5938399000000001,
          "mean_wall_time_s": 0.5822303462016862,
          "median": 62.200680884347804,
          "min": 56.01843885420573,
          "per_seed_scores": {
            "101": 64.34588293195756,
            "102": 69.02184761041573,
            "103": 62.200680884347804,
            "104": 56.01843885420573,
            "105": 58.480261636989695
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 25
        }
      },
      "LOW": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 9.01685939126287,
          "max": 53.356286486056945,
          "mean": 42.120925590228566,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.5627330333000324,
          "mean_coarse_calls": 38.2,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 25.6726128683961,
          "mean_solver_units": 20.15,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.06981535,
          "mean_wall_time_s": 0.3399947153986432,
          "median": 50.67754214138019,
          "min": 10.0,
          "per_seed_scores": {
            "101": 50.67754214138019,
            "102": 10.0,
            "103": 53.356286486056945,
            "104": 43.77696996622142,
            "105": 52.79382935748429
          },
          "stop_reasons": {
            "no_fundable_grant": 5
          },
          "total_compactions": 0
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 14.126110408643054,
          "max": 39.129733858849214,
          "mean": 24.94087508997371,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.34371730568034653,
          "mean_coarse_calls": 36.0,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 37.83716888520051,
          "mean_solver_units": 9.0,
          "mean_stranded_su_at_stop": 15.0,
          "mean_stranded_usd_at_stop": 5.7000000000000005e-06,
          "mean_usd": 0.07999429999999999,
          "mean_wall_time_s": 0.2068519348045811,
          "median": 30.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 34.8503759998312,
            "103": 39.129733858849214,
            "104": 30.0,
            "105": 20.724265591188146
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.2,
          "iqr": 7.138358414035196,
          "max": 55.94495228358521,
          "mean": 38.78814803488813,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6763601282440679,
          "mean_coarse_calls": 21.6,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 19.75223351378576,
          "mean_solver_units": 6.8,
          "mean_stranded_su_at_stop": 17.2,
          "mean_stranded_usd_at_stop": 0.0058176,
          "mean_usd": 0.07418240000000001,
          "mean_wall_time_s": 0.08649145800154656,
          "median": 44.56680750339067,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 55.94495228358521,
            "103": 43.14531098671479,
            "104": 50.283669400749986,
            "105": 44.56680750339067
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        }
      },
      "MEDIUM": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 10.43766147612017,
          "max": 70.552916737863,
          "mean": 60.89938094710751,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6418493395233438,
          "mean_coarse_calls": 122.0,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 44.500242623790406,
          "mean_solver_units": 48.1,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.1559901,
          "mean_wall_time_s": 0.6194136385980528,
          "median": 61.045381892625,
          "min": 46.12028747978051,
          "per_seed_scores": {
            "101": 61.045381892625,
            "102": 70.552916737863,
            "103": 46.12028747978051,
            "104": 58.17032857457444,
            "105": 68.60799005069461
          },
          "stop_reasons": {
            "all_branches_terminal": 5
          },
          "total_compactions": 0
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 12.51382591481562,
          "max": 37.76591687855235,
          "mean": 22.852044647276703,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.43438083049209986,
          "mean_coarse_calls": 131.4,
          "mean_compactions": 0.0,
          "mean_simulated_wall_time_s": 85.52254704119756,
          "mean_solver_units": 32.85,
          "mean_stranded_su_at_stop": 27.15,
          "mean_stranded_usd_at_stop": 0.00354535,
          "mean_usd": 0.24645465,
          "mean_wall_time_s": 0.6751670226047282,
          "median": 23.980480443015534,
          "min": 0.0,
          "per_seed_scores": {
            "101": 20.0,
            "102": 32.51382591481562,
            "103": 0.0,
            "104": 37.76591687855235,
            "105": 23.980480443015534
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 4.7679543598838094,
          "max": 66.84368795803152,
          "mean": 61.31576016760398,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.7608061807159985,
          "mean_coarse_calls": 59.4,
          "mean_compactions": 1.0,
          "mean_simulated_wall_time_s": 60.1684931624157,
          "mean_solver_units": 20.25,
          "mean_stranded_su_at_stop": 39.75,
          "mean_stranded_usd_at_stop": 0.0109443,
          "mean_usd": 0.23905569999999998,
          "mean_wall_time_s": 0.250333618192235,
          "median": 61.98819639191946,
          "min": 56.01843885420573,
          "per_seed_scores": {
            "101": 61.98819639191946,
            "102": 66.84368795803152,
            "103": 63.248215996873505,
            "104": 56.01843885420573,
            "105": 58.480261636989695
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 5
        }
      }
    }
  }
}
```
