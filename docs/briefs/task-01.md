# Implementation Brief — Task 01: Repository Scaffold, `pyproject.toml`, CLI, `pricing.toml`, and `README.md`

- **Phase:** Phase 0 — Scaffold, Budget & Honesty Firewall
- **Dependencies:** None (root task)
- **Spec References:** `01-swarm-benchmark-spec.md` §1 (Purpose & Core Scientific Hypothesis), §2 (Binding Positioning & Anti-Gaming Rules, Rules 1–5), §3 (`pricing.toml` & three budget tiers `LOW`, `MEDIUM`, `HIGH`), §7 (Execution Modes), §9 (Task 01)
- **Clarifications Referenced:** `docs/DEVIATIONS.md` C1, C5

---

## 1. Goal

Establish the clean, reproducible Python 3.12 repository scaffold for `swarm-bench`: exact `==` dependency pins with zero GPL runtime dependencies, a versioned static `pricing.toml` separating uncached input, cached input, output, and thinking tokens, centralized configuration constants (`BudgetTier`, `ExecutionMode`, solver-unit weights, default tier caps), the `swarmbench` CLI skeleton (`run`, `gate`, `report`, `version`), `.gitignore`, and a `README.md` that encodes all five binding anti-gaming rules verbatim without making any unsupported benchmark claims.

---

## 2. Exact Files to Create or Modify

Create ONLY the following files (no stray files):
- `pyproject.toml`
- `.gitignore`
- `pricing.toml`
- `README.md`
- `src/swarmbench/__init__.py`
- `src/swarmbench/config.py`
- `src/swarmbench/cli.py`
- `tests/__init__.py`
- `tests/unit/__init__.py`
- `tests/integration/__init__.py`
- `tests/unit/test_scaffold.py`

Do NOT create implementation files belonging to later tasks (`ledger/`, `state/`, `gates/`, `envs/`, `llm/`, `arms/`, `benchmarks/`).

---

## 3. Concrete Specifications & Python 3.12 Interfaces

### 3.1 `pyproject.toml`
- Build backend: `hatchling.build` (`requires = ["hatchling==1.33.0"]` — MIT licensed, fast, zero GPL).
- `requires-python = ">=3.12,<3.13"` (**FIXED**).
- Exact `==` pinned runtime dependencies (ALL MIT / BSD / PSF / Apache-2.0 / MPL-2.0; **ZERO GPL/LGPL/AGPL**):
  ```toml
  dependencies = [
      "numpy==2.5.5",
      "scipy==1.18.1",
      "pydantic==2.14.4",
      "httpx==0.29.0",
      "matplotlib==3.11.2",
  ]
  ```
- Optional dependency groups (exact `==` pins):
  ```toml
  [project.optional-dependencies]
  dev = [
      "pytest==9.2.0",
      "ruff==0.17.6",
      "mypy==2.4.1",
  ]
  ressim = [
      "ressim==0.1.0",
  ]
  ```
- Console script entry point:
  ```toml
  [project.scripts]
  swarmbench = "swarmbench.cli:main"
  ```
- Tool configurations in `pyproject.toml`:
  - `[tool.ruff]`: `target-version = "py312"`, `line-length = 100`, `src = ["src", "benchmarks", "tests"]`, lint select `["E", "F", "I", "UP", "B", "SIM", "RUF"]`.
  - `[tool.mypy]`: `python_version = "3.12"`, `strict = true`, `warn_return_any = true`, `warn_unused_configs = true`, with overrides `ignore_missing_imports = true` ONLY for `["scipy.*", "matplotlib.*", "ressim.*"]`.
  - `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, `addopts = "-ra --strict-markers"`, custom markers `slow`, `ressim`, `live`.

### 3.2 `.gitignore`
Ignore standard Python/build/IDE/run debris plus Windows WSL metadata:
- `__pycache__/`, `*.py[cod]`, `.venv/`, `dist/`, `build/`, `*.egg-info/`
- `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`
- `*:Zone.Identifier`
- `runs/` (ad-hoc run directories; keep `benchmarks/reports/` tracked only when generated explicitly in Task 14)

### 3.3 `pricing.toml`
Versioned static pricing table in repo root (read via stdlib `tomllib`, SHA-256 hashed into every run's `provenance.json`):
```toml
schema_version = "1.0.0"
effective_date = "2026-12-01"
currency = "USD"

[models."mock-frontier-v1"]
provider = "mock"
input_uncached_per_1m_usd = 2.50
input_cached_per_1m_usd = 0.25
output_per_1m_usd = 10.00
thinking_per_1m_usd = 10.00
min_cacheable_prefix_tokens = 1024

[models."gpt-4.1-2025-04-14"]
provider = "openai"
input_uncached_per_1m_usd = 2.00
input_cached_per_1m_usd = 0.50
output_per_1m_usd = 8.00
thinking_per_1m_usd = 8.00
min_cacheable_prefix_tokens = 1024

[models."claude-sonnet-4-20250514"]
provider = "anthropic"
input_uncached_per_1m_usd = 3.00
input_cached_per_1m_usd = 0.30
output_per_1m_usd = 15.00
thinking_per_1m_usd = 15.00
min_cacheable_prefix_tokens = 1024

[models."gemini-2.5-pro-preview-05-06"]
provider = "gemini"
input_uncached_per_1m_usd = 1.25
input_cached_per_1m_usd = 0.3125
output_per_1m_usd = 10.00
thinking_per_1m_usd = 10.00
min_cacheable_prefix_tokens = 1024
```
*Invariant:* Every model entry MUST define strictly positive `input_uncached_per_1m_usd > 0`, `input_cached_per_1m_usd >= 0`, `input_cached_per_1m_usd <= input_uncached_per_1m_usd`, `output_per_1m_usd > 0`, `thinking_per_1m_usd > 0` (thinking tokens are never free).

### 3.4 `src/swarmbench/__init__.py`
```python
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
```

### 3.5 `src/swarmbench/config.py`
```python
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

# Solver-unit weights (Spec Section 3, FIXED)
SOLVER_UNIT_FORWARD: Final[float] = 1.0
SOLVER_UNIT_ADJOINT: Final[float] = 1.5
SOLVER_UNIT_COARSE: Final[float] = 0.25

# Physical conservation invariant threshold (Spec Section 4.2, FIXED)
CONSERVATION_RESIDUAL_TOL: Final[float] = 1e-4

# Deterministic benchmark seeds for Track 2 netflow (Spec Section 5, FIXED)
NETFLOW_BENCHMARK_SEEDS: Final[tuple[int, ...]] = (101, 102, 103, 104, 105)
RESSIM_BENCHMARK_SEEDS: Final[tuple[int, ...]] = (201, 202, 203, 204, 205)

DEFAULT_PRICING_PATH: Final[Path] = Path(__file__).resolve().parents[2] / "pricing.toml"
DEFAULT_MOCK_MODEL_ID: Final[str] = "mock-frontier-v1"


class BudgetTier(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ExecutionMode(StrEnum):
    MOCK_MECHANICS = "MOCK_MECHANICS"
    LIVE_LLM_MEASURED = "LIVE_LLM_MEASURED"
    REPLAY = "REPLAY"


class ArmName(StrEnum):
    SAS = "SAS"
    MAS_PROSE = "MAS-Prose"
    MAS_TYPED_GATE = "MAS-TypedGate"
    MAS_GUIDED_T1 = "MAS-Guided-T1"
    MAS_GUIDED_T2 = "MAS-Guided-T2"


@dataclass(frozen=True, slots=True)
class BudgetCap:
    """Hard matched-budget capsule governing one benchmark run."""

    max_usd: float
    max_solver_units: float

    def __post_init__(self) -> None:
        if self.max_usd <= 0.0 or not (self.max_usd < float("inf")):
            raise ValueError(f"max_usd must be finite and > 0, got {self.max_usd}")
        if self.max_solver_units <= 0.0 or not (self.max_solver_units < float("inf")):
            raise ValueError(
                f"max_solver_units must be finite and > 0, got {self.max_solver_units}"
            )


NETFLOW_BUDGET_CAPS: Final[dict[BudgetTier, BudgetCap]] = {
    BudgetTier.LOW: BudgetCap(max_usd=0.08, max_solver_units=24.0),
    BudgetTier.MEDIUM: BudgetCap(max_usd=0.25, max_solver_units=60.0),
    BudgetTier.HIGH: BudgetCap(max_usd=0.60, max_solver_units=120.0),
}

RESSIM_BUDGET_CAPS: Final[dict[BudgetTier, BudgetCap]] = {
    BudgetTier.LOW: BudgetCap(max_usd=0.08, max_solver_units=16.0),
    BudgetTier.MEDIUM: BudgetCap(max_usd=0.25, max_solver_units=36.0),
    BudgetTier.HIGH: BudgetCap(max_usd=0.60, max_solver_units=72.0),
}


def get_budget_cap(track: str, tier: BudgetTier) -> BudgetCap:
    """Return the matched-budget cap for a given track ('netflow' or 'ressim') and tier."""
    if track == "netflow":
        return NETFLOW_BUDGET_CAPS[tier]
    if track == "ressim":
        return RESSIM_BUDGET_CAPS[tier]
    raise ValueError(f"Unknown benchmark track: {track!r}")
```

### 3.6 `src/swarmbench/cli.py`
Stdlib `argparse` CLI (zero extra deps):
```python
from __future__ import annotations

import argparse
from collections.abc import Sequence

def build_parser() -> argparse.ArgumentParser: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```
Subcommands registered in `build_parser()`:
- `version`: prints `swarmbench <__version__>` and returns `0`.
- `run`: flags `--arm {SAS,MAS-Prose,MAS-TypedGate,MAS-Guided-T1,MAS-Guided-T2}`, `--track {netflow,ressim}`, `--seed <int>`, `--tier {LOW,MEDIUM,HIGH}`, `--mode {mock,live,replay}`, `--model <str>`, `--trace <path>`, `--out <path>`. In Task 01, invokes a clean stub raising `NotImplementedError("Wired in Task 13")` (returns exit code `2` with message to stderr).
- `gate`: flags `--gate {s1,s2,s3,s4,s5,all}`, `--mode {mock,live,replay}`, `--model <str>`, `--track {netflow,ressim,both}`, `--out <path>`. Stub returning exit code `2` until Task 13.
- `report`: flags `--reports-dir <path>`, `--out <path>`. Stub returning exit code `2` until Task 14.

### 3.7 `README.md`
Must include:
- Project overview & falsifiable hypothesis (matching `01-swarm-benchmark-spec.md` §1).
- The **5 Binding Positioning & Anti-Gaming Rules** (§2: Honest Verdicts Only including verbatim `SAS_WINS`/`FAIL`, Fair KV-Cache Accounting, Same Base Model Across Arms, Zero Silent Overdrafts, Zero GPL Dependencies).
- Quickstart instructions (`uv pip install -e ".[dev]"`, `swarmbench --help`, `pytest`, and notice that mock mode is `MOCK_MECHANICS` and does not constitute live LLM scientific proof).
- **STRICT PROHIBITION:** Do NOT include fabricated benchmark percentages, claimed live LLM wins, or unverified speedups (Task 03's `test_claims_grep.py` will enforce this!).

---

## 4. Explicit Tolerances & Invariants

| Rule | Class | Exact Value / Constraint |
|---|---|---|
| Python runtime range | `FIXED` | `>=3.12,<3.13` |
| Dependency pinning | `FIXED` | 100% of direct runtime and dev dependencies pinned with `==` |
| Runtime GPL dependencies | `FIXED` | `0` runtime direct or transitive packages with GPL/LGPL/AGPL license |
| Solver unit weights | `FIXED` | `forward = 1.0`, `adjoint = 1.5`, `coarse = 0.25` |
| Conservation residual threshold | `FIXED` | `< 1e-4` |
| Pricing rates sanity | `FIXED` | `input_uncached > 0`, `0 <= input_cached <= input_uncached`, `output > 0`, `thinking > 0` |
| Budget tier default caps | `FIXED` | `LOW(0.08, 24.0)`, `MEDIUM(0.25, 60.0)`, `HIGH(0.60, 120.0)` for `netflow` |

---

## 5. Exact Unit & Integration Tests (`tests/unit/test_scaffold.py`)

Write and pass ALL of the following tests:
1. `test_python_version_spec_in_pyproject`: Parses `pyproject.toml` via `tomllib`, asserts `requires-python == ">=3.12,<3.13"`.
2. `test_all_dependencies_strictly_pinned`: Asserts EVERY entry in `[project].dependencies` and `[project.optional-dependencies]` (`dev`, `ressim`) uses exact `==` pinning (fails if any `>=`, `~=`, `^`, `*`, or unpinned name exists).
3. `test_no_gpl_runtime_dependencies`: Walks `importlib.metadata` for all installed runtime dependencies (BFS over `Requires-Dist` excluding optional extras), strips benign compatibility phrases (`"gpl-compatible"`, `"not gpl"`), evaluates SPDX `OR` dual-license expressions (permitting packages offering a permissive `MIT`/`BSD`/`Apache-2.0`/`PSF-2.0`/`MPL-2.0`/`ISC` alternative), and fails if ANY package's effective `License`, `License-Expression`, or `Classifier` requires `GPL`, `LGPL`, or `AGPL` (case-insensitive).
4. `test_pricing_toml_valid_and_complete`: Loads `pricing.toml`, verifies `schema_version`, `effective_date`, `mock-frontier-v1` plus at least one OpenAI, Anthropic, and Gemini model, and validates rate inequalities (`0 <= cached <= uncached`, `thinking > 0`, `output > 0`).
5. `test_cli_help_and_version`: Runs `swarmbench.cli.main(["version"])` (exit `0`) and `build_parser().parse_args(...)` for `run`, `gate`, `report`.
6. `test_readme_contains_binding_rules`: Verifies `README.md` mentions `SAS_WINS`, KV-cache accounting, zero overdraft, zero GPL, and contains no unsupported live-win claims.
7. **Negative test — `test_budget_cap_rejects_invalid_values`**: Asserts `BudgetCap(max_usd=0.0, max_solver_units=10.0)`, `BudgetCap(max_usd=-1.0, max_solver_units=10.0)`, `BudgetCap(max_usd=float("nan"), max_solver_units=10.0)`, `BudgetCap(max_usd=1.0, max_solver_units=0.0)`, and `get_budget_cap("unknown", BudgetTier.LOW)` ALL raise `ValueError`.
8. **Negative test — `test_gpl_detector_catches_injected_gpl_license`**: Tests the license-checker helper function directly against a synthetic metadata dict containing `"License": "GNU General Public License v3 (GPLv3)"` and `"License-Expression": "LGPL-2.1-only"`, asserting the checker raises/flags BOTH (proving the GPL check is non-vacuous!).

---

## 6. Definition of Done & Commit Message Format

- Editable install succeeds in Python 3.12 (`python3.12 -m pip install --no-build-isolation -e .` or `uv pip install -e ".[dev]"`).
- `ruff check src tests` exits `0`.
- `mypy src` exits `0` (`strict = true`).
- `pytest tests/unit/test_scaffold.py` passes 100%.
- Update `docs/LEDGER.md` row `Task 01` to `DONE` with test output summary.
- Commit message format:
  ```text
  chore(scaffold): initialize swarm-bench package, pins, pricing, and CLI (Task 01)

  Establishes the Python 3.12 project scaffold with exact == dependency pins,
  zero-GPL verification, versioned pricing.toml, core budget/mode config,
  argparse CLI skeleton, and anti-gaming README baseline.
  ```
