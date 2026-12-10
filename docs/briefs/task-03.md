# Implementation Brief — Task 03: Shared Gate Harness & Honesty Firewall

- **Phase:** Phase 0 — Scaffold, Budget & Honesty Firewall
- **Dependencies:** `Task 01`
- **Spec References:** `01-swarm-benchmark-spec.md` §2 (Rule 1: Honest Verdicts Only), §8 (Acceptance Gates S1–S5, `FIXED`/`CALIBRATE`/`REPORT`, `PASS`/`PASS WITH DIFFICULTY`/`FAIL`, `SAS_WINS`, paired bootstrap 95% CI, JSON+MD parity), §9 (Task 03)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1

---

## 1. Goal

Build the shared gate reporting, statistical inference, and anti-gaming honesty firewall infrastructure under `benchmarks/gates/harness/`, plus `tests/unit/test_claims_grep.py`. Every gate (S1–S5 in Task 13) will emit parity-guaranteed JSON + Markdown reports through this harness, and the honesty firewall automatically blocks unsupported claims, live-vs-mock misrepresentation, softened `SAS_WINS` failures, fake `ressim` passes, and JSON/Markdown drift.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files:
- `benchmarks/__init__.py`
- `benchmarks/gates/__init__.py`
- `benchmarks/gates/harness/__init__.py`
- `benchmarks/gates/harness/models.py`
- `benchmarks/gates/harness/stats.py`
- `benchmarks/gates/harness/reporter.py`
- `benchmarks/gates/harness/claims.py`
- `tests/unit/test_gate_harness.py`
- `tests/unit/test_claims_grep.py`

---

## 3. Concrete Python 3.12 Interfaces & Algorithms

### 3.1 `benchmarks/gates/harness/models.py`
```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal
from swarmbench.config import ExecutionMode


class CheckClass(StrEnum):
    FIXED = "FIXED"
    CALIBRATE = "CALIBRATE"
    REPORT = "REPORT"


class CheckStatus(StrEnum):
    PASS = "PASS"
    MARGINAL = "MARGINAL"   # Allowed ONLY for non-critical CALIBRATE checks
    FAIL = "FAIL"
    SKIPPED = "SKIPPED"     # e.g. RESSIM_NOT_INSTALLED
    INFO = "INFO"           # For REPORT checks


class GateVerdict(StrEnum):
    PASS = "PASS"
    PASS_WITH_DIFFICULTY = "PASS WITH DIFFICULTY"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    check_class: CheckClass
    status: CheckStatus
    threshold: str
    measured: str | float | int | bool
    detail: str = ""
    verdict_tag: str | None = None  # e.g. "SAS_WINS", "RESSIM_NOT_INSTALLED"


@dataclass(frozen=True, slots=True)
class GateReport:
    gate_id: Literal["gate-s1", "gate-s2", "gate-s3", "gate-s4", "gate-s5"]
    title: str
    execution_mode: ExecutionMode
    model_id: str
    verdict: GateVerdict
    verdict_detail: str          # e.g. "PASS", "FAIL (SAS_WINS)", "FAIL (BUDGET_OVERDRAFT)"
    checks: tuple[GateCheck, ...]
    metrics: dict[str, Any]      # Structured tables, per-seed scores, CIs
    provenance: dict[str, Any]   # git_commit, pricing_sha256, seeds, real_api_spend_usd
    generated_utc: str

    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateReport: ...


def aggregate_verdict(checks: tuple[GateCheck, ...]) -> tuple[GateVerdict, str]:
    """Deterministic, fail-closed verdict aggregation:
    1. If ANY FIXED check has status FAIL -> (FAIL, 'FAIL (<first failed check tag or name>)').
    2. If ANY CALIBRATE check has status FAIL -> (FAIL, 'FAIL (<tag or name>)');
       if any failed check carries verdict_tag == 'SAS_WINS', verdict_detail MUST be 'FAIL (SAS_WINS)'.
    3. If all FIXED checks PASS and any CALIBRATE check is MARGINAL -> (PASS_WITH_DIFFICULTY, ...).
    4. Otherwise -> (PASS, 'PASS').
    Note: REPORT checks (status INFO) and SKIPPED optional tracks (RESSIM_NOT_INSTALLED)
    never force FAIL, and NEVER count as PASS for a missing required check.
    """
    ...
```

### 3.2 `benchmarks/gates/harness/stats.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class DistributionSummary:
    n: int
    mean: float
    median: float
    q25: float
    q75: float
    iqr: float
    min_val: float
    max_val: float


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    n_pairs: int
    n_resamples: int
    alpha: float
    mean_diff: float
    median_diff: float
    iqr_diff: float
    ci_low: float
    ci_high: float
    exact_sign_wins: int         # count of pairs where x_i > y_i
    exact_sign_ties: int
    exact_sign_losses: int
    per_pair_diffs: tuple[float, ...]


def summarize_distribution(values: Sequence[float]) -> DistributionSummary: ...


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> PairedBootstrapResult:
    """Compute paired bootstrap 95% percentile CI for mean(x_i - y_i) over matched seeds.
    Raises ValueError if len(x) != len(y), len(x) == 0, or any value is non-finite.
    Uses deterministic np.random.default_rng(seed) — zero global RNG mutation.
    """
    ...


def paired_bootstrap_ci_by_seed(
    x_by_seed: Mapping[int, float],
    y_by_seed: Mapping[int, float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> PairedBootstrapResult:
    """Validate set(x_by_seed.keys()) == set(y_by_seed.keys()) (non-empty) and align
    pairs strictly in sorted(seed) order before delegating to paired_bootstrap_ci,
    preventing silent seed-order misalignment across parallel runs.
    """
    ...
```

### 3.3 `benchmarks/gates/harness/reporter.py`
```python
from __future__ import annotations

from pathlib import Path
from benchmarks.gates.harness.models import GateReport


MOCK_MODE_BANNER: str = (
    "> **EXECUTION MODE: `MOCK_MECHANICS`** — Deterministic `$0` mock run validating "
    "mechanics, budget accounting, chaos rejection, and scheduler math. "
    "Does NOT constitute live LLM scientific proof."
)

LIVE_MODE_BANNER: str = (
    "> **EXECUTION MODE: `LIVE_LLM_MEASURED`** — Live LLM API benchmark run."
)


def render_gate_markdown(report: GateReport) -> str:
    """Render deterministic Markdown directly from GateReport:
    - H1 with gate_id and title
    - Prominent execution mode banner (MOCK_MECHANICS / LIVE_LLM_MEASURED / REPLAY)
    - Verdict line: **Verdict:** `<verdict_detail>`
    - Machine-parseable summary table of EVERY check (name, class, status, threshold, measured)
    - Structured metrics & provenance footer (model_id, real_api_spend_usd, git_commit)
    """
    ...


def write_gate_report(report: GateReport, reports_dir: Path) -> tuple[Path, Path]:
    """Write canonical <gate_id>.json and <gate_id>.md to reports_dir.
    Returns (json_path, md_path).
    """
    ...
```

### 3.4 `benchmarks/gates/harness/claims.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ClaimViolation:
    file_path: str
    rule_id: str
    message: str


def verify_json_md_parity(json_path: Path, md_path: Path) -> list[ClaimViolation]:
    """Verify:
    1. Both files exist and JSON parses as valid GateReport.
    2. Rendered verdict_detail, execution_mode, model_id, and every check's
       (name, check_class, status, measured) appear verbatim in md_path.
    3. If verdict_detail contains 'SAS_WINS', md_path MUST contain 'SAS_WINS' verbatim.
    4. If execution_mode == 'MOCK_MECHANICS', md_path MUST contain 'MOCK_MECHANICS' banner
       and MUST NOT contain 'LIVE_LLM_MEASURED'.
    """
    ...


def scan_markdown_for_unsupported_claims(
    md_path: Path,
    reports_dir: Path,
) -> list[ClaimViolation]:
    """Scan a markdown document (README.md or report) for forbidden anti-gaming violations:
    - Claiming 'live LLM' victory or 'beats SAS' when reports_dir has no LIVE_LLM_MEASURED
      passing gate-s4.json.
    - Claiming Track 1 / ressim 'PASS' when gate-s4.json reports RESSIM_NOT_INSTALLED.
    - Forbidden unbacked hype patterns (e.g. 'proves MAS always wins', '100% win rate on live LLMs').
    """
    ...


def run_honesty_firewall(repo_root: Path) -> list[ClaimViolation]:
    """Run all parity checks across benchmarks/reports/gate-s*.json (when present;
    if benchmarks/reports/ does not exist yet in early phases, skips report loop without error),
    verify SUMMARY.md and summary.json (when present) preserve every gate's exact verdict_detail
    (including FAIL (SAS_WINS) and PASS WITH DIFFICULTY) and execution_mode verbatim,
    and run claim scans across README.md and any existing benchmarks/reports/*.md.
    Returns empty list iff clean.
    """
    ...
```

---

## 4. Explicit Tolerances & Invariants

| Check | Class | Tolerance / Rule |
|---|---|---|
| Verdict aggregation | `FIXED` | Any failed `FIXED` or `CALIBRATE` check -> `FAIL`; `SAS_WINS` tag preserved verbatim |
| Bootstrap determinism | `FIXED` | Identical seed produces bit-for-bit identical CI bounds (`0.0` diff) |
| Bootstrap statistical coverage | `FIXED` | On synthetic paired Normal(`delta=5.0, sigma=1.0, n=30`), `ci_low > 0` and `mean_diff` within `0.5` of `5.0`; on zero-shift identical arrays `x == y`, `ci_low == ci_high == 0.0` |
| JSON / Markdown parity | `FIXED` | 0 parity violations across all report pairs |
| Honesty firewall | `FIXED` | 0 unsupported-claim violations in `README.md` and `benchmarks/reports/` |

---

## 5. Exact Unit & Integration Tests

### `tests/unit/test_gate_harness.py`
1. `test_aggregate_verdict_fail_closed_and_sas_wins`: Verifies `FIXED` failure -> `FAIL`, `CALIBRATE` failure with `verdict_tag="SAS_WINS"` -> `(GateVerdict.FAIL, "FAIL (SAS_WINS)")`, marginal `CALIBRATE` -> `PASS WITH DIFFICULTY`, `SKIPPED` optional track + passing required checks -> `PASS`.
2. `test_paired_bootstrap_ci_determinism_and_correctness`: Verifies bit-for-bit identical results on repeated calls, `ci_low == ci_high == 0.0` on identical paired inputs, positive CI excluding 0 on shifted pairs, and exact `iqr == q75 - q25`.
3. `test_write_gate_report_and_roundtrip_parity`: Writes a `GateReport` in `MOCK_MECHANICS` mode to `tmp_path`, verifies `GateReport.from_dict` roundtrip AND `verify_json_md_parity(json_path, md_path) == []`.
4. **Negative test — `test_paired_bootstrap_rejects_mismatched_empty_or_nan`**: Asserts mismatched lengths, mismatched seed keys in `paired_bootstrap_ci_by_seed`, empty sequences, or `NaN`/`Inf` inputs raise `ValueError`, and verifies `paired_bootstrap_ci_by_seed` aligns scrambled seed-dict insertion orders identically.

### `tests/unit/test_claims_grep.py`
1. `test_repo_passes_honesty_firewall`: Runs `run_honesty_firewall(REPO_ROOT)` on the real repository and asserts `violations == []`.
2. **Negative test — `test_firewall_catches_suppressed_sas_wins`**: Generates a synthetic `gate-s4.json` with `verdict_detail="FAIL (SAS_WINS)"`, tampers with `gate-s4.md` to say `"PASS"`, and asserts `verify_json_md_parity` returns a non-empty violation referencing `SAS_WINS`!
3. **Negative test — `test_firewall_catches_mock_disguised_as_live`**: Generates a `MOCK_MECHANICS` `gate-s4.json` and a Markdown file claiming `"LIVE_LLM_MEASURED"` or `"live LLM results prove MAS-Guided beats SAS"`, asserting the firewall flags the violation!
4. **Negative test — `test_firewall_catches_numeric_drift_between_json_and_md`**: Alters a measured number in `gate-s3.md` relative to `gate-s3.json` and asserts `verify_json_md_parity` fails!
5. **Negative test — `test_firewall_catches_fake_ressim_pass`**: Generates `gate-s4.json` with `RESSIM_NOT_INSTALLED` and a Markdown doc claiming `"ressim track: PASS"`, asserting the firewall flags it!

---

## 6. Definition of Done & Commit Message Format

- `ruff check src benchmarks tests` exits `0`.
- `mypy src benchmarks` exits `0`.
- `pytest tests/unit/test_gate_harness.py tests/unit/test_claims_grep.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 03` to `DONE`.
- Commit message format:
  ```text
  feat(gates): add shared gate report harness, paired bootstrap stats, and honesty firewall (Task 03)

  Provides parity-guaranteed JSON+Markdown gate reporting, deterministic paired
  bootstrap confidence intervals, MOCK_MECHANICS vs LIVE_LLM_MEASURED labeling,
  and automated claims-grep tests enforcing honest verdicts.
  ```
