# gate-s4: [MOCK_MECHANICS] Gate S4 — Matched-Budget Head-to-Head

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-10T15:13:26.727600+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S4 runs within USD and solver-unit budgets |
| guided_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T1 physical/bounds invariant pass at MEDIUM & HIGH |
| guided_beats_sas_medium | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | 0.0 | SAS_WINS | (MAS-Guided-T1 - SAS) MEDIUM: mean=+0.000, 95% CI=[+0.000, +0.000], wins=0/5 |
| guided_beats_sas_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | 0.0 | SAS_WINS | (MAS-Guided-T1 - SAS) HIGH: mean=+0.000, 95% CI=[+0.000, +0.000], wins=0/5 |
| guided_beats_mas_prose_medium_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 0.0 | - | MEDIUM mean=+39.000 [+15.000, +63.000]; HIGH mean=+0.000 [+0.000, +0.000] |
| low_tier_head_to_head | REPORT | INFO | observational report | -1.3954 | - | (MAS-Guided-T1 - SAS) LOW: mean=-1.395, 95% CI=[-6.208, +2.022] |

## Provenance & Metrics

- **Git Commit:** `595407afe662ff00a6eff409642b13038acf7ac5`
- **Pricing SHA-256:** `c979ffc621bfda8c4f90f929d99fa62d661125bb6fb50cbc3017782573e55ade`
- **Real API Spend (USD):** `0.0`

```json
{
  "n_total_runs": 60,
  "paired_bootstrap": {
    "netflow": {
      "guided_minus_mas_prose": {
        "HIGH": {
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
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 62.9306195726821,
          "ci_low": 16.165990222399163,
          "exact_sign_losses": 1,
          "exact_sign_ties": 0,
          "exact_sign_wins": 4,
          "iqr_diff": 13.458956774079809,
          "mean_diff": 44.85808874360451,
          "median_diff": 54.653097863410494,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 63.0,
          "ci_low": 15.0,
          "exact_sign_losses": 0,
          "exact_sign_ties": 1,
          "exact_sign_wins": 4,
          "iqr_diff": 55.0,
          "mean_diff": 39.0,
          "median_diff": 55.0,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_minus_sas": {
        "HIGH": {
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
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 2.0219724625085433,
          "ci_low": -6.208141281953703,
          "exact_sign_losses": 1,
          "exact_sign_ties": 3,
          "exact_sign_wins": 1,
          "iqr_diff": 0.0,
          "mean_diff": -1.3953896064817202,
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
          "mean": 65.0,
          "mean_cached_input_share": 0.7162426193736218,
          "mean_coordination_share": 0.014536960573182964,
          "mean_simulated_wall_time_s": 34.246996807203395,
          "mean_solver_units": 36.2,
          "mean_usd": 0.22406245,
          "mean_wall_time_s": 0.9334692802047357,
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
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.4531333375681631,
          "mean_coordination_share": 0.2841534533823274,
          "mean_simulated_wall_time_s": 183.74775911401258,
          "mean_solver_units": 58.2,
          "mean_usd": 0.57598235,
          "mean_wall_time_s": 1.355745066801319,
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
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 65.0,
          "mean_cached_input_share": 0.7774165776101394,
          "mean_coordination_share": 0.00832631630134754,
          "mean_simulated_wall_time_s": 24.063416110398247,
          "mean_solver_units": 51.8,
          "mean_usd": 0.44344125000000006,
          "mean_wall_time_s": 1.2869067238003482,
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
          "mean_cached_input_share": 0.8744886493584139,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 105.14990514841278,
          "mean_solver_units": 17.4,
          "mean_usd": 0.581142,
          "mean_wall_time_s": 0.591857226396678,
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
          "invariant_violation_rate": 0.0,
          "iqr": 10.346902136589506,
          "max": 65.0,
          "mean": 60.238828217866136,
          "mean_cached_input_share": 0.4859432245059561,
          "mean_coordination_share": 0.030101062661588917,
          "mean_simulated_wall_time_s": 28.414737044579816,
          "mean_solver_units": 20.1,
          "mean_usd": 0.06879634999999999,
          "mean_wall_time_s": 0.30396814639680086,
          "median": 65.0,
          "min": 51.54104322592019,
          "per_seed_scores": {
            "101": 51.54104322592019,
            "102": 65.0,
            "103": 65.0,
            "104": 54.653097863410494,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.8,
          "iqr": 0.0,
          "max": 76.90369737130813,
          "mean": 15.380739474261626,
          "mean_cached_input_share": 0.32924464848389123,
          "mean_coordination_share": 0.34915934901952095,
          "mean_simulated_wall_time_s": 32.174690524797185,
          "mean_solver_units": 6.0,
          "mean_usd": 0.07774385,
          "mean_wall_time_s": 0.16336267659789883,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 0.0,
            "103": 76.90369737130813,
            "104": 0.0,
            "105": 0.0
          }
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.2,
          "iqr": 4.3185325716411285,
          "max": 36.61377749428315,
          "mean": 14.423637276034146,
          "mean_cached_input_share": 0.0,
          "mean_coordination_share": 0.04942514869347423,
          "mean_simulated_wall_time_s": 1.9899999999999998,
          "mean_solver_units": 5.6,
          "mean_usd": 0.021679999999999998,
          "mean_wall_time_s": 0.08719657040201127,
          "median": 11.18587631424645,
          "min": 0.0,
          "per_seed_scores": {
            "101": 11.18587631424645,
            "102": 36.61377749428315,
            "103": 14.318532571641128,
            "104": 10.0,
            "105": 0.0
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 61.63421782434786,
          "mean_cached_input_share": 0.6598374821474952,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 20.954429226401263,
          "mean_solver_units": 3.0,
          "mean_usd": 0.07404079999999999,
          "mean_wall_time_s": 0.055876636604079974,
          "median": 65.0,
          "min": 48.171089121739286,
          "per_seed_scores": {
            "101": 48.171089121739286,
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
          "mean_cached_input_share": 0.6166519185898316,
          "mean_coordination_share": 0.02157311277328657,
          "mean_simulated_wall_time_s": 33.38779747319292,
          "mean_solver_units": 27.0,
          "mean_usd": 0.1300641,
          "mean_wall_time_s": 0.64410172199714,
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
          "invariant_violation_rate": 0.4,
          "iqr": 55.0,
          "max": 65.0,
          "mean": 26.0,
          "mean_cached_input_share": 0.4695321489056975,
          "mean_coordination_share": 0.28671935477473687,
          "mean_simulated_wall_time_s": 75.83999250438879,
          "mean_solver_units": 19.5,
          "mean_usd": 0.21941335,
          "mean_wall_time_s": 0.43943381339195187,
          "median": 10.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 65.0,
            "103": 55.0,
            "104": 10.0,
            "105": 0.0
          }
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 60.39948352730387,
          "mean_cached_input_share": 0.5958415269679598,
          "mean_coordination_share": 0.018509549046049054,
          "mean_simulated_wall_time_s": 11.741331146389712,
          "mean_solver_units": 22.8,
          "mean_usd": 0.14225325,
          "mean_wall_time_s": 0.5133221780066378,
          "median": 65.0,
          "min": 41.997417636519366,
          "per_seed_scores": {
            "101": 41.997417636519366,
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
          "mean_cached_input_share": 0.8158540981826162,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 55.302209124228696,
          "mean_solver_units": 9.0,
          "mean_usd": 0.23444115000000001,
          "mean_wall_time_s": 0.2361155203951057,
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
