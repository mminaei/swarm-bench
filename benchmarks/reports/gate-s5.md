# gate-s5: [MOCK_MECHANICS] Gate S5 — Tier-2 Black-Box Generalization

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-10T15:13:57.911550+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_adjoint_calls_enforced | FIXED | PASS | 0 adjoint calls across all Gate S5 runs | 0 | - | Observed evaluate_adjoint calls = 0 |
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S5 runs within USD and solver-unit budgets |
| guided_t2_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T2 physical/bounds invariants verified at MEDIUM & HIGH |
| guided_t2_beats_sas_medium_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | -6.2867 | SAS_WINS | MEDIUM mean=-6.287 [-31.466, +9.841]; HIGH mean=+2.801 [-1.135, +9.539] |
| guided_t2_beats_mas_prose_medium_high | CALIBRATE | MARGINAL | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 12.6216 | - | MEDIUM mean=+15.254 [-3.498, +28.288]; HIGH mean=+12.622 [+0.000, +37.865] |
| low_tier_head_to_head | REPORT | INFO | observational report | 5.1066 | - | (MAS-Guided-T2 - SAS) LOW: mean=+5.107, 95% CI=[-4.538, +17.482] |

## Provenance & Metrics

- **Git Commit:** `595407afe662ff00a6eff409642b13038acf7ac5`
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
          "ci_high": 37.86489453377019,
          "ci_low": 0.0,
          "exact_sign_losses": 0,
          "exact_sign_ties": 4,
          "exact_sign_wins": 1,
          "iqr_diff": 0.0,
          "mean_diff": 12.621631511256728,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 33.94690729541414,
          "ci_low": 15.279443782491375,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 4.566142191404889,
          "mean_diff": 23.831300696352464,
          "median_diff": 23.382787165467924,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 28.28775124468898,
          "ci_low": -3.4983121688788854,
          "exact_sign_losses": 1,
          "exact_sign_ties": 0,
          "exact_sign_wins": 4,
          "iqr_diff": 5.769710917333782,
          "mean_diff": 15.254367937412866,
          "median_diff": 19.252634974440824,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_t2_minus_sas": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 9.538861827895595,
          "ci_low": -1.135105466229814,
          "exact_sign_losses": 1,
          "exact_sign_ties": 3,
          "exact_sign_wins": 1,
          "iqr_diff": 0.0,
          "mean_diff": 2.8012521205552603,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 17.48192628940786,
          "ci_low": -4.53789152367411,
          "exact_sign_losses": 2,
          "exact_sign_ties": 1,
          "exact_sign_wins": 2,
          "iqr_diff": 12.124942492925008,
          "mean_diff": 5.106598798226903,
          "median_diff": 0.0,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 9.84145764658808,
          "ci_low": -31.46636061208661,
          "exact_sign_losses": 2,
          "exact_sign_ties": 1,
          "exact_sign_wins": 2,
          "iqr_diff": 9.742885200388159,
          "mean_diff": -6.2867400027880835,
          "median_diff": 0.0,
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
          "mean": 64.62163151125672,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6785182127383427,
          "mean_coarse_calls": 48.8,
          "mean_simulated_wall_time_s": 34.16172628203524,
          "mean_solver_units": 34.6,
          "mean_usd": 0.1527677,
          "mean_wall_time_s": 0.826950048195431,
          "median": 65.0,
          "min": 63.10815755628364,
          "per_seed_scores": {
            "101": 63.10815755628364,
            "102": 65.0,
            "103": 65.0,
            "104": 65.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 52.0,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.4858300865941345,
          "mean_coarse_calls": 170.4,
          "mean_simulated_wall_time_s": 219.77815156438618,
          "mean_solver_units": 42.6,
          "mean_usd": 0.5943606,
          "mean_wall_time_s": 1.584306907991413,
          "median": 65.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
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
          "mean": 61.82037939070146,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.8790711611744845,
          "mean_coarse_calls": 59.0,
          "mean_simulated_wall_time_s": 126.14297402021944,
          "mean_solver_units": 26.75,
          "mean_usd": 0.5826515999999999,
          "mean_wall_time_s": 0.872869299800368,
          "median": 65.0,
          "min": 49.10189695350734,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 49.10189695350734,
            "104": 65.0,
            "105": 65.0
          }
        }
      },
      "LOW": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 23.119139575306207,
          "max": 65.0,
          "mean": 53.38310618892622,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.5670248041431822,
          "mean_coarse_calls": 30.4,
          "mean_simulated_wall_time_s": 27.720412556214722,
          "mean_solver_units": 21.0,
          "mean_usd": 0.06848675,
          "mean_wall_time_s": 0.46122213499620557,
          "median": 53.382787165467924,
          "min": 41.651883354469405,
          "per_seed_scores": {
            "101": 41.651883354469405,
            "102": 65.0,
            "103": 41.88086042469379,
            "104": 53.382787165467924,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.0,
          "iqr": 8.922663074828463,
          "max": 40.72818693172471,
          "mean": 29.55180549257376,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.3675206178553312,
          "mean_coarse_calls": 16.0,
          "mean_simulated_wall_time_s": 33.16021159019903,
          "mean_solver_units": 4.0,
          "mean_usd": 0.0727953,
          "mean_wall_time_s": 0.18796211180160755,
          "median": 30.0,
          "min": 21.946212477599,
          "per_seed_scores": {
            "101": 21.946212477599,
            "102": 40.72818693172471,
            "103": 32.00364556418678,
            "104": 30.0,
            "105": 23.08098248935832
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 3.7203600005926987,
          "max": 65.0,
          "mean": 48.276507390699315,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6936499182537693,
          "mean_coarse_calls": 12.0,
          "mean_simulated_wall_time_s": 24.515510560797996,
          "mean_solver_units": 5.0,
          "mean_usd": 0.07851,
          "mean_wall_time_s": 0.1321446397982072,
          "median": 45.77557563484113,
          "min": 36.123527412233486,
          "per_seed_scores": {
            "101": 45.77557563484113,
            "102": 65.0,
            "103": 49.10189695350734,
            "104": 45.381536952914644,
            "105": 36.123527412233486
          }
        }
      },
      "MEDIUM": {
        "MAS-Guided-T2": {
          "invariant_violation_rate": 0.0,
          "iqr": 0.0,
          "max": 65.0,
          "mean": 54.0,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.6205856366110509,
          "mean_coarse_calls": 53.6,
          "mean_simulated_wall_time_s": 32.11942525560386,
          "mean_solver_units": 33.0,
          "mean_usd": 0.11901275,
          "mean_wall_time_s": 0.8766271472035442,
          "median": 65.0,
          "min": 10.0,
          "per_seed_scores": {
            "101": 65.0,
            "102": 65.0,
            "103": 65.0,
            "104": 10.0,
            "105": 65.0
          }
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.0,
          "iqr": 15.258130582577103,
          "max": 46.630635880864105,
          "mean": 38.745632062587134,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.44905908201489764,
          "mean_coarse_calls": 61.6,
          "mean_simulated_wall_time_s": 89.2485455784225,
          "mean_solver_units": 15.4,
          "mean_usd": 0.24050955,
          "mean_wall_time_s": 0.632960351993097,
          "median": 40.86092496353032,
          "min": 30.0,
          "per_seed_scores": {
            "101": 30.489234442982074,
            "102": 45.747365025559176,
            "103": 40.86092496353032,
            "104": 30.0,
            "105": 46.630635880864105
          }
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 8.705541069977542,
          "max": 66.03734413041062,
          "mean": 60.286740002788086,
          "mean_adjoint_calls": 0.0,
          "mean_cached_input_share": 0.8260660962806593,
          "mean_coarse_calls": 32.0,
          "mean_simulated_wall_time_s": 65.79187091924834,
          "mean_solver_units": 14.0,
          "mean_usd": 0.2418649,
          "mean_wall_time_s": 0.3715057713969145,
          "median": 65.0,
          "min": 49.10189695350734,
          "per_seed_scores": {
            "101": 66.03734413041062,
            "102": 65.0,
            "103": 49.10189695350734,
            "104": 65.0,
            "105": 56.29445893002246
          }
        }
      }
    }
  }
}
```
