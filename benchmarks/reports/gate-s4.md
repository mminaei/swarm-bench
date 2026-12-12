# gate-s4: [MOCK_MECHANICS] Gate S4 — Matched-Budget Head-to-Head

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `FAIL (SAS_WINS)`
- **Generated UTC:** `2026-12-12T20:19:15.604597+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| zero_overdraft_all_runs | FIXED | PASS | <= 1.00 * cap | True | - | 100% of Gate S4 runs within USD and solver-unit budgets |
| guided_zero_invariant_violations_medium_high | FIXED | PASS | 0 violations at MEDIUM & HIGH | True | - | MAS-Guided-T1 physical/bounds invariant pass at MEDIUM & HIGH |
| guided_beats_sas_medium | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | -1.1853 | SAS_WINS | (MAS-Guided-T1 - SAS) MEDIUM: mean=-1.185, 95% CI=[-2.437, -0.033], wins=1/5 |
| guided_beats_sas_high | CALIBRATE | FAIL | mean_diff > 0 AND 95% CI low > 0 | -1.1461 | SAS_WINS | (MAS-Guided-T1 - SAS) HIGH: mean=-1.146, 95% CI=[-3.471, +0.946], wins=1/5 |
| guided_beats_mas_prose_medium_high | CALIBRATE | PASS | mean_diff > 0 AND 95% CI low > 0 at MEDIUM & HIGH | 45.4363 | - | MEDIUM mean=+61.887 [+42.093, +81.682]; HIGH mean=+45.436 [+27.192, +69.655] |
| low_tier_head_to_head | REPORT | INFO | observational report | 0.7369 | - | (MAS-Guided-T1 - SAS) LOW: mean=+0.737, 95% CI=[-12.546, +11.705] |

## Provenance & Metrics

- **Git Commit:** `95df9d215860ce2d2236a02f592e3bdf1a53f70b`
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
          "ci_high": 69.65474804855707,
          "ci_low": 27.192063229121278,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 22.46803594502606,
          "mean_diff": 45.43628887426259,
          "median_diff": 39.07910424579025,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 74.36950825667961,
          "ci_low": 56.15601662662618,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 5.664580747122102,
          "mean_diff": 66.22384290032176,
          "median_diff": 68.4991989148266,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": 81.68197830834022,
          "ci_low": 42.092661067041185,
          "exact_sign_losses": 0,
          "exact_sign_ties": 0,
          "exact_sign_wins": 5,
          "iqr_diff": 47.4435837150202,
          "mean_diff": 61.887319687690706,
          "median_diff": 48.51237983958995,
          "n_pairs": 5,
          "n_resamples": 10000
        }
      },
      "guided_minus_sas": {
        "HIGH": {
          "alpha": 0.05,
          "ci_high": 0.9460140609222947,
          "ci_low": -3.47134204952624,
          "exact_sign_losses": 4,
          "exact_sign_ties": 0,
          "exact_sign_wins": 1,
          "iqr_diff": 1.571698265487754,
          "mean_diff": -1.1460758500918131,
          "median_diff": -1.2578523926357974,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "LOW": {
          "alpha": 0.05,
          "ci_high": 11.70525714240826,
          "ci_low": -12.546313604808276,
          "exact_sign_losses": 2,
          "exact_sign_ties": 0,
          "exact_sign_wins": 3,
          "iqr_diff": 13.048885469484652,
          "mean_diff": 0.7368863813932194,
          "median_diff": 4.826328776467044,
          "n_pairs": 5,
          "n_resamples": 10000
        },
        "MEDIUM": {
          "alpha": 0.05,
          "ci_high": -0.03346720480871852,
          "ci_low": -2.4367924632223548,
          "exact_sign_losses": 4,
          "exact_sign_ties": 0,
          "exact_sign_wins": 1,
          "iqr_diff": 1.6340334878444338,
          "mean_diff": -1.1852889768818984,
          "median_diff": -0.764141372760335,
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
          "iqr": 1.058322424017561,
          "max": 94.3197912958832,
          "mean": 91.61164807087216,
          "mean_cached_input_share": 0.7364722795294116,
          "mean_compactions": 0.8,
          "mean_coordination_share": 0.008553011044229033,
          "mean_simulated_wall_time_s": 53.15,
          "mean_solver_units": 51.2,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.326712,
          "mean_wall_time_s": 0.7618992181902285,
          "median": 91.99447047187081,
          "min": 87.849040489425,
          "per_seed_scores": {
            "101": 94.3197912958832,
            "102": 92.47663026059968,
            "103": 91.99447047187081,
            "104": 91.41830783658212,
            "105": 87.849040489425
          },
          "stop_reasons": {
            "all_branches_terminal": 5
          },
          "total_compactions": 4
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.2,
          "iqr": 20.62487490974253,
          "max": 69.32925491596917,
          "mean": 46.17535919660958,
          "mean_cached_input_share": 0.4384796401007325,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.21826202303213232,
          "mean_simulated_wall_time_s": 143.18099355619051,
          "mean_solver_units": 47.4,
          "mean_stranded_su_at_stop": 72.6,
          "mean_stranded_usd_at_stop": 0.0406537,
          "mean_usd": 0.5593463,
          "mean_wall_time_s": 0.9839162967924494,
          "median": 48.769936243634746,
          "min": 0.0,
          "per_seed_scores": {
            "101": 46.07636495685071,
            "102": 66.70123986659324,
            "103": 69.32925491596917,
            "104": 0.0,
            "105": 48.769936243634746
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 31.187159536840184,
          "max": 79.45183012988635,
          "mean": 50.22492987919796,
          "mean_cached_input_share": 0.067232035498521,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.0101460663174018,
          "mean_simulated_wall_time_s": 11.592654090008,
          "mean_solver_units": 24.1,
          "mean_stranded_su_at_stop": 95.9,
          "mean_stranded_usd_at_stop": 0.1075877,
          "mean_usd": 0.49241229999999997,
          "mean_wall_time_s": 0.4853601197944954,
          "median": 50.48565972926326,
          "min": 30.0,
          "per_seed_scores": {
            "101": 61.187159536840184,
            "102": 79.45183012988635,
            "103": 50.48565972926326,
            "104": 30.0,
            "105": 30.0
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 1.0895384767588894,
          "max": 95.577643688519,
          "mean": 92.75772392096397,
          "mean_cached_input_share": 0.7155892136652007,
          "mean_compactions": 6.0,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 106.36665766219839,
          "mean_solver_units": 19.0,
          "mean_stranded_su_at_stop": 101.0,
          "mean_stranded_usd_at_stop": 0.011160100000000001,
          "mean_usd": 0.5888399,
          "mean_wall_time_s": 0.32347942620399406,
          "median": 93.08350300268178,
          "min": 89.00304947328776,
          "per_seed_scores": {
            "101": 95.577643688519,
            "102": 92.51744248178622,
            "103": 93.60698095854511,
            "104": 89.00304947328776,
            "105": 93.08350300268178
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 30
        }
      },
      "LOW": {
        "MAS-Guided-T1": {
          "invariant_violation_rate": 0.0,
          "iqr": 5.664580747122102,
          "max": 79.53369566639509,
          "mean": 66.22384290032176,
          "mean_cached_input_share": 0.38060843584061094,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.022495988828479148,
          "mean_simulated_wall_time_s": 22.880000000000003,
          "mean_solver_units": 20.2,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.069142,
          "mean_wall_time_s": 0.24575562879326754,
          "median": 68.4991989148266,
          "min": 47.92722843449258,
          "per_seed_scores": {
            "101": 47.92722843449258,
            "102": 68.4991989148266,
            "103": 79.53369566639509,
            "104": 70.4118361165083,
            "105": 64.7472553693862
          },
          "stop_reasons": {
            "no_fundable_grant": 5
          },
          "total_compactions": 0
        },
        "MAS-Prose": {
          "invariant_violation_rate": 1.0,
          "iqr": 0.0,
          "max": 0.0,
          "mean": 0.0,
          "mean_cached_input_share": 0.2735763341276573,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.35676808401166493,
          "mean_simulated_wall_time_s": 26.49023514940287,
          "mean_solver_units": 6.0,
          "mean_stranded_su_at_stop": 18.0,
          "mean_stranded_usd_at_stop": 0.02019375,
          "mean_usd": 0.05980624999999999,
          "mean_wall_time_s": 0.12415895179728978,
          "median": 0.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 0.0,
            "103": 0.0,
            "104": 0.0,
            "105": 0.0
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.4,
          "iqr": 23.077025971293587,
          "max": 30.0,
          "mean": 14.615405194258717,
          "mean_cached_input_share": 0.16511730906636002,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.04363148015570413,
          "mean_simulated_wall_time_s": 2.9575,
          "mean_solver_units": 5.3,
          "mean_stranded_su_at_stop": 18.7,
          "mean_stranded_usd_at_stop": 0.051326000000000004,
          "mean_usd": 0.028673999999999998,
          "mean_wall_time_s": 0.0868593773979228,
          "median": 20.0,
          "min": 0.0,
          "per_seed_scores": {
            "101": 23.077025971293587,
            "102": 30.0,
            "103": 0.0,
            "104": 0.0,
            "105": 20.0
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 10.186501103688045,
          "max": 74.27563626147122,
          "mean": 65.48695651892852,
          "mean_cached_input_share": 0.62614979540308,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 14.622779640600783,
          "mean_solver_units": 3.8,
          "mean_stranded_su_at_stop": 20.2,
          "mean_stranded_usd_at_stop": 0.0032779500000000004,
          "mean_usd": 0.07672205,
          "mean_wall_time_s": 0.05679764180677012,
          "median": 63.67287013835955,
          "min": 55.562170044864466,
          "per_seed_scores": {
            "101": 72.05530362681773,
            "102": 63.67287013835955,
            "103": 61.86880252312969,
            "104": 74.27563626147122,
            "105": 55.562170044864466
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        }
      },
      "MEDIUM": {
        "MAS-Guided-T1": {
          "invariant_violation_rate": 0.0,
          "iqr": 6.003728506538181,
          "max": 90.29240134160105,
          "mean": 87.11029700109583,
          "mean_cached_input_share": 0.6755850552508755,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.011747953487918865,
          "mean_simulated_wall_time_s": 45.82000000000001,
          "mean_solver_units": 34.7,
          "mean_stranded_su_at_stop": 0.0,
          "mean_stranded_usd_at_stop": 0.0,
          "mean_usd": 0.18885544999999998,
          "mean_wall_time_s": 0.5166068533959333,
          "median": 89.65635450945454,
          "min": 81.95311420878654,
          "per_seed_scores": {
            "101": 89.65635450945454,
            "102": 89.8266717260876,
            "103": 90.29240134160105,
            "104": 83.82294321954942,
            "105": 81.95311420878654
          },
          "stop_reasons": {
            "all_branches_terminal": 5
          },
          "total_compactions": 0
        },
        "MAS-Prose": {
          "invariant_violation_rate": 0.4,
          "iqr": 45.06025126617577,
          "max": 47.613900931653255,
          "mean": 25.222977313405124,
          "mean_cached_input_share": 0.35838170369671984,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.2586991942741762,
          "mean_simulated_wall_time_s": 73.51076550639351,
          "mean_solver_units": 14.1,
          "mean_stranded_su_at_stop": 45.9,
          "mean_stranded_usd_at_stop": 0.010770749999999999,
          "mean_usd": 0.23922925,
          "mean_wall_time_s": 0.3677585141907912,
          "median": 33.4407343691966,
          "min": 0.0,
          "per_seed_scores": {
            "101": 0.0,
            "102": 47.613900931653255,
            "103": 0.0,
            "104": 45.06025126617577,
            "105": 33.4407343691966
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "MAS-TypedGate": {
          "invariant_violation_rate": 0.0,
          "iqr": 18.082866181453625,
          "max": 66.61244709249138,
          "mean": 37.90022484118656,
          "mean_cached_input_share": 0.15786607373982509,
          "mean_compactions": 0.0,
          "mean_coordination_share": 0.016577670259727267,
          "mean_simulated_wall_time_s": 8.75881505601341,
          "mean_solver_units": 15.9,
          "mean_stranded_su_at_stop": 44.1,
          "mean_stranded_usd_at_stop": 0.05875470000000001,
          "mean_usd": 0.1912453,
          "mean_wall_time_s": 0.30562401260249317,
          "median": 30.0,
          "min": 14.805810931987807,
          "per_seed_scores": {
            "101": 48.082866181453625,
            "102": 66.61244709249138,
            "103": 14.805810931987807,
            "104": 30.0,
            "105": 30.0
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 0
        },
        "SAS": {
          "invariant_violation_rate": 0.0,
          "iqr": 8.103491609896068,
          "max": 93.37856491628463,
          "mean": 88.29558597797772,
          "mean_cached_input_share": 0.7134997362061137,
          "mean_compactions": 2.0,
          "mean_coordination_share": 0.0,
          "mean_simulated_wall_time_s": 45.559100753008394,
          "mean_solver_units": 8.7,
          "mean_stranded_su_at_stop": 51.3,
          "mean_stranded_usd_at_stop": 0.016961399999999998,
          "mean_usd": 0.23303859999999998,
          "mean_wall_time_s": 0.13733395739691331,
          "median": 90.42049588221488,
          "min": 81.37993202646211,
          "per_seed_scores": {
            "101": 90.42049588221488,
            "102": 93.37856491628463,
            "103": 92.20121433741154,
            "104": 84.09772272751547,
            "105": 81.37993202646211
          },
          "stop_reasons": {
            "reservation_refused": 5
          },
          "total_compactions": 10
        }
      }
    }
  }
}
```
