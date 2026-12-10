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
swarmbench version
pytest
```

> **Note on Execution Modes:** `--mode mock` (`MOCK_MECHANICS`) exercises deterministic policy engines, real KV-cache accounting, and `pricing.toml` budget enforcement at `$0` real API spend. Mock-mode verdicts validate mechanics only and do not constitute live LLM scientific proof (`LIVE_LLM_MEASURED`).
