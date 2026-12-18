# `swarm-bench`

Matched-budget benchmark comparing single-agent and multi-agent architectures on coupled numerical engineering diagnosis, calibration, and constrained optimization tasks.

## Hypothesis

Modern multi-agent systems frequently underperform a single continuous-context agent at equal token and dollar budgets due to prose handoff overhead, lost KV-cache reuse, shared-state clobbering, and unverified delegated outputs.

**Falsifiable Hypothesis:** On coupled numerical diagnosis-and-optimization tasks with silent-failure traps, a swarm using (1) typed model state diffs, (2) deterministic physical merge gates, and (3) sensitivity-guided credit allocation (`MAS-Guided`) achieves higher verified task score, zero state-corruption commits, and lower wall-clock latency than both a matched-budget single agent (`SAS`) and an unguided prose swarm (`MAS-Prose`)—even when exact adjoints are disabled (Tier-2 black-box sensitivities).

## Binding Positioning & Anti-Gaming Rules

1. **Honest Verdicts Only:** If `SAS` matches or beats `MAS-Guided` at any budget tier, the gate report MUST emit `SAS_WINS` or `FAIL` verbatim. Never tune prompts, weaken tolerances, hide seeds, or inject artificial delays to handicap `SAS`.
2. **Fair KV-Cache Accounting:** `SAS` retains its natural continuous-context KV-cache advantage. Token and USD accounting MUST price cached input tokens separately from uncached input tokens using published list rates in `pricing.toml`, so `MAS` cannot win by ignoring `SAS`'s cache efficiency.
3. **Same Base Model Across Arms:** Within any head-to-head comparison, all arms use the exact same pinned model ID and temperature unless an explicit heterogeneous-routing ablation is labeled `REPORT`.
4. **Zero Silent Overdrafts:** Every LLM call and solver evaluation reserves budget from a central `BudgetLedger` before execution. Exceeding the hard cap terminates the branch cleanly (`BUDGET_EXHAUSTED`); uncounted retries, hidden summarizer calls, or unbilled verifier LLM calls are strictly forbidden.
5. **Zero GPL Dependencies:** Python `>=3.12,<3.13`, exact dependency pins in `pyproject.toml`, zero GPL/LGPL/AGPL runtime dependencies.

## Quickstart

```bash
uv pip install -e ".[dev]"
swarmbench --help
swarmbench live-rematch --help
swarmbench version
pytest
```

> **Note on Execution Modes:** `--mode mock` (`MOCK_MECHANICS`) exercises deterministic policy engines, real KV-cache accounting, and `pricing.toml` budget enforcement at `$0` real API spend. Mock-mode verdicts validate mechanics only and do not constitute live LLM scientific proof (`LIVE_LLM_MEASURED`).

## Measured Live Rematches (`LIVE_LLM_MEASURED`) & Documentation

Pre-registered, matched-budget `gemini-3.8-flash` (`temperature = 0.0`) evaluations across `spec_seeds` (`101..105`) and untouched `heldout_seeds` (`301..305`) using `classify_paired_verdict` (`10,000` paired bootstrap resamples, `alpha = 0.05`):

- **Track 2 (`netflow`, 40 continuous variables) — [Task 27 Live Rematch Report](docs/reports/task-27-live-rematch.md)** (`130 / 130` runs, `$12.70` real API spend, `0` overdrafts, `100%` `$0` replay parity):
  - Tier-1 exact adjoint pooled (`10` seeds): `MEDIUM` **`INCONCLUSIVE`** (`-5.689`), `HIGH` **`INCONCLUSIVE`** (`-2.863`).
  - Tier-2 black-box (`--no-exact-adjoint`) pooled (`10` seeds): `MEDIUM` **`INCONCLUSIVE`** (`+2.903`), `HIGH` **`MAS_BETTER`** (`+27.426`, `[+16.591, +38.684]`, `10/0/0`).
- **Track 1 (`ressim`, `15x15x1` waterflood, 9 continuous variables) — [Task 28 Live Rematch Report](docs/reports/task-28-ressim-live.md)** (`129 / 130` completed runs on `88cc7e0`, `$9.24` clean portfolio spend + `$2.08` `C12` pre-held-out halt = `$11.33` total real API spend, `0` overdrafts, `100%` `$0` replay parity):
  - Tier-1 exact adjoint pooled (`10` seeds): `MEDIUM` **`SAS_BETTER`** (`-4.114`, `[-7.839, -1.812]`), `HIGH` **`SAS_BETTER`** (`-2.785`, `[-6.527, -0.799]`).
  - Tier-2 black-box (`--no-exact-adjoint`) pooled (`10` seeds): `MEDIUM` **`SAS_BETTER`** (`-15.678`, `[-23.306, -7.507]`), `HIGH` **`MAS_BETTER`** (`+7.602`, `[+0.158, +16.111]`, `5/0/5`, at `29.2%` lower USD).

### Project Records

- [`docs/LEDGER.md`](docs/LEDGER.md) — Task-by-task implementation, verification, and live-measurement ledger
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) — Spec clarifications and pre-registration amendments (`C1`–`C12`)
- [`benchmarks/reports/SUMMARY.md`](benchmarks/reports/SUMMARY.md) — Checked-in `MOCK_MECHANICS` Gate S1–S5 summary
