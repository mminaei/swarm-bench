# Implementation Brief — Task 14: Report & Chart Generator + End-to-End `$0` Mock Validation

- **Phase:** Phase 5 — Gates S1–S5 & Report Generation
- **Dependencies:** `Task 03`, `Task 13`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rule 1: Honest Verdicts Only), §7 (`--mode mock` `$0` CI verification), §8 (Gates S1–S5 reports), §9 (Task 14)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1

---

## 1. Goal

Implement the report and chart generator (`benchmarks/reports/charts.py` and `benchmarks/reports/summary.py`), wire `swarmbench report` in the CLI, and execute a complete end-to-end `$0` deterministic mock-mode validation run across all five gates (S1–S5) generating `benchmarks/reports/gate-s1.{json,md}` .. `gate-s5.{json,md}`, `benchmarks/reports/SUMMARY.md`, `benchmarks/reports/summary.json`, and clean publication-grade PNG + SVG charts (`pareto_score_vs_usd`, `state_corruption_rate`, `coordination_token_share`) derived **strictly** from `gate-s*.json` with explicit `MOCK_MECHANICS` provenance banners.

---

## 2. Exact Files to Create or Modify

Create:
- `benchmarks/reports/__init__.py`
- `benchmarks/reports/charts.py`
- `benchmarks/reports/summary.py`
- `tests/integration/test_report_generation.py`

Modify:
- `src/swarmbench/cli.py` (wire `swarmbench report` subcommand)

Generated artifacts produced by the end-to-end `$0` mock validation run:
- `benchmarks/reports/gate-s1.json`, `benchmarks/reports/gate-s1.md`
- `benchmarks/reports/gate-s2.json`, `benchmarks/reports/gate-s2.md`
- `benchmarks/reports/gate-s3.json`, `benchmarks/reports/gate-s3.md`
- `benchmarks/reports/gate-s4.json`, `benchmarks/reports/gate-s4.md`
- `benchmarks/reports/gate-s5.json`, `benchmarks/reports/gate-s5.md`
- `benchmarks/reports/summary.json`, `benchmarks/reports/SUMMARY.md`
- `benchmarks/reports/charts/pareto_score_vs_usd.png`, `benchmarks/reports/charts/pareto_score_vs_usd.svg`
- `benchmarks/reports/charts/state_corruption_rate.png`, `benchmarks/reports/charts/state_corruption_rate.svg`
- `benchmarks/reports/charts/coordination_token_share.png`, `benchmarks/reports/charts/coordination_token_share.svg`

---

## 3. Concrete Python 3.12 Interfaces & Specifications

### 3.1 `benchmarks/reports/charts.py`
Uses `matplotlib.use("Agg")` (headless, deterministic, zero GUI dependency; sets `svg.hashsalt` and deterministic rcParams so output is clean and reproducible):
```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from benchmarks.gates.harness.models import GateReport


@dataclass(frozen=True, slots=True)
class ChartArtifact:
    name: str
    png_path: Path
    svg_path: Path
    execution_mode: str


def plot_pareto_score_vs_usd(
    gate_s4: GateReport,
    gate_s5: GateReport | None,
    charts_dir: Path,
) -> ChartArtifact:
    """Plot Verified Composite Score (y-axis, [0, 100]) vs. Equalized USD Budget
    (x-axis: LOW, MEDIUM, HIGH realized USD) for SAS, MAS-Prose, MAS-TypedGate,
    MAS-Guided-T1, and optional MAS-Guided-T2 overlay, with IQR error bars, clear
    legend, grid, and prominent subtitle banner stating:
      'Execution Mode: MOCK_MECHANICS ($0 API spend — mechanics validation only)'
      OR 'Execution Mode: LIVE_LLM_MEASURED (model: <id>)'
    Writes both .png (dpi=180) and .svg.
    """
    ...


def plot_state_corruption_rate(
    gate_s2: GateReport,
    charts_dir: Path,
) -> ChartArtifact:
    """Bar chart of Adversarial Chaos Suite (20 trials) state corruption/clobber rate (%)
    comparing MAS-Prose vs. MAS-TypedGate vs. MAS-Guided, annotated with exact n/20
    counts and per-scenario breakdown, plus execution mode banner.
    Writes both .png (dpi=180) and .svg.
    """
    ...


def plot_coordination_token_share(
    gate_s3: GateReport,
    gate_s4: GateReport,
    charts_dir: Path,
) -> ChartArtifact:
    """Stacked bar chart of token share by arm:
    (a) Coordination/handoff tokens vs. task/tool tokens, annotated with cached input %
    and the >= 60% reduction line between MAS-Prose and MAS-TypedGate, plus execution mode banner.
    Writes both .png (dpi=180) and .svg.
    """
    ...


def generate_all_charts(reports_dir: Path, charts_dir: Path) -> tuple[ChartArtifact, ...]:
    """Load gate-s2.json, gate-s3.json, gate-s4.json (and optional gate-s5.json) strictly
    from reports_dir — NEVER hardcoding numbers — and generate all 3 chart pairs.
    Raises FileNotFoundError if any required gate JSON is missing.
    """
    ...
```

### 3.2 `benchmarks/reports/summary.py`
```python
from __future__ import annotations

from pathlib import Path
from benchmarks.reports.charts import ChartArtifact


def generate_summary_report(
    reports_dir: Path,
    charts: tuple[ChartArtifact, ...],
) -> tuple[Path, Path]:
    """Read gate-s1.json .. gate-s5.json from reports_dir and generate:
    1. summary.json: machine-readable aggregate table of all 5 gates, verdicts,
       execution_mode, real_api_spend_usd, git_commit, pricing_sha256, and chart paths.
    2. SUMMARY.md: executive summary featuring:
       - Prominent H1 prefix (`# [MOCK_MECHANICS] swarm-bench Summary` vs `# [LIVE_LLM_MEASURED] ...`)
         and MOCK_MECHANICS vs LIVE_LLM_MEASURED banner matching the JSONs.
       - Verbatim verdict table for Gates S1–S5 including an explicit `execution_mode` column on
         every row (preserving `FAIL (SAS_WINS)` and `PASS WITH DIFFICULTY` verbatim if any
         CALIBRATE gate reported them!).
       - Embedded relative Markdown links to charts/*.png and gate-s*.md.
       - Provenance table (git SHA, pricing SHA-256, seeds, real_api_spend_usd).
    Returns (summary_json_path, summary_md_path).
    """
    ...
```

### 3.3 CLI Wiring (`src/swarmbench/cli.py`)
- `swarmbench report --reports-dir benchmarks/reports --out benchmarks/reports` invokes `generate_all_charts` + `generate_summary_report` and returns `0` (or `1` with clear message if required gate JSONs are missing).

---

## 4. Explicit Numerical & Accounting Tolerances

| Check | Class | Tolerance / Rule |
|---|---|---|
| Single source of truth for charts & summary | `FIXED` | 100% of plotted values & summary numbers loaded from `gate-s*.json` (zero hardcoded numbers) |
| Execution-mode honesty banner | `FIXED` | Every chart SVG/PNG and `SUMMARY.md` explicitly displays `MOCK_MECHANICS` or `LIVE_LLM_MEASURED` matching `gate-s*.json` |
| End-to-end mock API spend | `FIXED` | `real_api_spend_usd == 0.0` across all 5 gates in `--mode mock` |
| Chart artifacts completeness | `FIXED` | All 6 files (3 PNG + 3 SVG) non-empty (`> 1 KB` each), valid PNG header (`\x89PNG`) and valid `<svg` XML root |
| Honesty firewall pass | `FIXED` | `run_honesty_firewall(REPO_ROOT) == []` after generating all reports |
| Full test suite green | `FIXED` | 100% of `tests/unit/` and `tests/integration/` pass (optional `ressim` tests pass if installed or cleanly skip with `RESSIM_NOT_INSTALLED`) |

---

## 5. Exact Unit & Integration Tests (`tests/integration/test_report_generation.py`)

Write and pass ALL of the following tests:
1. `test_end_to_end_cli_mock_gates_and_report_generation`: Runs `swarmbench.cli.main(["gate", "--gate", "all", "--mode", "mock", "--out", str(tmp_path)])` followed by `swarmbench.cli.main(["report", "--reports-dir", str(tmp_path), "--out", str(tmp_path)])`; asserts:
   - Exit code `0` for `report`, all 5 `gate-s1..s5.{json,md}` exist and pass `verify_json_md_parity`.
   - `summary.json` and `SUMMARY.md` exist and match every gate verdict verbatim.
   - All 3 PNG (`\x89PNG` magic bytes, `> 1024` bytes) and 3 SVG (`<svg` tag containing `"MOCK_MECHANICS"`, `> 1024` bytes) charts exist!
   - `real_api_spend_usd == 0.0` in `summary.json`.
2. `test_generated_repo_reports_pass_honesty_firewall`: Verifies `run_honesty_firewall(REPO_ROOT) == []` once `benchmarks/reports/` is populated by the validation run!
3. **Negative test — `test_report_generator_fails_fast_when_gate_json_missing`**: Invokes `generate_all_charts` on an empty directory; asserts `FileNotFoundError` is raised (never fabricates placeholder charts!).
4. **Negative test — `test_summary_preserves_fail_sas_wins_verbatim`**: Passes a synthetic `gate-s4.json` with `verdict_detail="FAIL (SAS_WINS)"` into `generate_summary_report`; asserts BOTH `summary.json` and `SUMMARY.md` display `"FAIL (SAS_WINS)"` verbatim and NEVER relabel it as `PASS`!

---

## 6. Definition of Done & Commit Message Format

- Execute the end-to-end `$0` mock validation run cleanly (note: all `FIXED` mechanics invariants across S1–S5 MUST pass; any honest `FAIL (SAS_WINS)` or `PASS WITH DIFFICULTY` `CALIBRATE` verdict in `MOCK_MECHANICS` MUST be recorded verbatim without tuning `MockAgentCapability` to disguise it):
  ```bash
  swarmbench gate --gate all --mode mock --out benchmarks/reports
  swarmbench report --reports-dir benchmarks/reports --out benchmarks/reports
  ```
- `ruff check src benchmarks tests` exits `0`.
- `mypy src benchmarks` exits `0`.
- `pytest` (entire repository suite, including `tests/unit/test_claims_grep.py` honesty firewall) passes 100%.
- Update `docs/LEDGER.md` row `Task 14` to `DONE` with exact gate verdict summary (explicitly tagged `MOCK_MECHANICS`).
- Commit message format:
  ```text
  feat(reports): add Pareto/chaos/token chart generator, summary report, and mock validation (Task 14)

  Builds matplotlib PNG/SVG chart generation and SUMMARY.md aggregation directly
  from gate JSON reports with explicit MOCK_MECHANICS banners, wires swarmbench
  report CLI, and validates the complete $0 mock pipeline end to end.
  ```
