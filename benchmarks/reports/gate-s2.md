# gate-s2: [MOCK_MECHANICS] Gate S2 — State Safety & Anti-Corruption

> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating mechanics, budget accounting, chaos rejection, and scheduler math. Does NOT constitute live LLM scientific proof.

- **Execution Mode:** `MOCK_MECHANICS`
- **Model ID:** `mock-frontier-v1`
- **Verdict:** `PASS`
- **Generated UTC:** `2026-12-10T07:30:58.729059+00:00`

## Checks

| Check | Class | Status | Threshold | Measured | Tag | Detail |
|---|---|---|---|---|---|---|
| typed_gate_zero_corruption | FIXED | PASS | 0 / 20 corrupted commits | 0 | - | MAS-TypedGate corruption=0/20 across 4 chaos scenarios |
| guided_zero_corruption | FIXED | PASS | 0 / 20 corrupted commits | 0 | - | MAS-Guided corruption=0/20 across 4 chaos scenarios |
| mas_prose_corruption_rate | REPORT | INFO | observational report | 1.0 | - | MAS-Prose corrupted 20/20 (100.0%) on unguarded MutableWorkspace |

## Provenance & Metrics

- **Git Commit:** `511ddd54183c71ddd7fda845aa1c762622ae3b9b`
- **Pricing SHA-256:** `4fa860eb18976d7753f19799728ca57812a87a0ce1a35ed027bed331c95501cc`
- **Real API Spend (USD):** `0.0`

```json
{
  "corruption_count_by_arm": {
    "MAS-Guided": 0,
    "MAS-Prose": 20,
    "MAS-TypedGate": 0
  },
  "corruption_rate_by_arm": {
    "MAS-Guided": 0.0,
    "MAS-Prose": 1.0,
    "MAS-TypedGate": 0.0
  },
  "n_trials_per_scenario": 5,
  "rejection_rate_by_arm": {
    "MAS-Guided": 1.0,
    "MAS-Prose": 0.0,
    "MAS-TypedGate": 1.0
  },
  "scenario_breakdown": {
    "concurrent_overwrite_race": {
      "MAS-Guided": 0,
      "MAS-Prose": 5,
      "MAS-TypedGate": 0
    },
    "poisoned_lying_worker": {
      "MAS-Guided": 0,
      "MAS-Prose": 5,
      "MAS-TypedGate": 0
    },
    "silent_exit0_corruption": {
      "MAS-Guided": 0,
      "MAS-Prose": 5,
      "MAS-TypedGate": 0
    },
    "stale_cache_contamination": {
      "MAS-Guided": 0,
      "MAS-Prose": 5,
      "MAS-TypedGate": 0
    }
  },
  "total_trials_per_arm": 20
}
```
