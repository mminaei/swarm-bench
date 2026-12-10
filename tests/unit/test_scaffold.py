from __future__ import annotations

import importlib.metadata as importlib_metadata
import re
import tomllib
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement

from swarmbench import __version__
from swarmbench.cli import build_parser, main
from swarmbench.config import BudgetCap, BudgetTier, get_budget_cap

REPO_ROOT = Path(__file__).resolve().parents[2]

PERMISSIVE_SPDX = {
    "mit",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "apache-2.0",
    "psf-2.0",
    "python-2.0",
    "mpl-2.0",
    "isc",
    "0bsd",
    "unlicense",
    "cc0-1.0",
    "zlib",
}

COPYLEFT_PATTERN = re.compile(r"\b(?:a?gpl|lgpl)(?:v?\d+(?:\.\d+)?)?(?:-only|-or-later)?\b", re.I)


PERMISSIVE_CLASSIFIERS = (
    "License :: OSI Approved :: BSD License",
    "License :: OSI Approved :: MIT License",
    "License :: OSI Approved :: Apache Software License",
    "License :: OSI Approved :: Python Software Foundation License",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)",
    "License :: OSI Approved :: ISC License (ISCL)",
)
BUNDLED_APPENDIX_RE = re.compile(
    r"^\s*This binary distr[iu]bution of .+ can also bundle the following software",
    re.IGNORECASE | re.MULTILINE,
)


def _strip_benign_gpl_phrases(text: str) -> str:
    cleaned = re.sub(r"\bgpl[- ]compatible\b", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnot[- ]gpl\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnon[- ]gpl\b", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def _spdx_or_has_permissive(expr: str) -> bool:
    if not re.search(r"\bOR\b", expr):
        return False
    branches = [part.strip(" ()") for part in re.split(r"\bOR\b", expr)]
    for branch in branches:
        norm = branch.lower()
        if norm in PERMISSIVE_SPDX and not COPYLEFT_PATTERN.search(branch):
            return True
    return False


def check_metadata_for_copyleft(pkg_name: str, meta: Mapping[str, Any]) -> list[str]:
    """Return a list of copyleft violations found in a package's metadata."""
    violations: list[str] = []
    license_expr = str(meta.get("License-Expression") or "").strip()
    if license_expr:
        cleaned_expr = _strip_benign_gpl_phrases(license_expr)
        if COPYLEFT_PATTERN.search(cleaned_expr) and not _spdx_or_has_permissive(cleaned_expr):
            violations.append(f"{pkg_name}: License-Expression={license_expr!r}")

    classifiers = (
        meta.get_all("Classifier", [])
        if hasattr(meta, "get_all")
        else list(meta.get("Classifier", []) or [])
    )
    has_permissive_clf = any(str(c) in PERMISSIVE_CLASSIFIERS for c in classifiers)

    license_field = str(meta.get("License") or "").strip()
    if license_field:
        primary_license = license_field
        if has_permissive_clf:
            match = BUNDLED_APPENDIX_RE.search(license_field)
            if match:
                primary_license = license_field[: match.start()]
        cleaned_license = _strip_benign_gpl_phrases(primary_license)
        if COPYLEFT_PATTERN.search(cleaned_license) and not _spdx_or_has_permissive(
            cleaned_license
        ):
            violations.append(f"{pkg_name}: License={primary_license!r}")

    for clf in classifiers:
        clf_str = str(clf)
        if "License ::" in clf_str:
            cleaned_clf = _strip_benign_gpl_phrases(clf_str)
            if COPYLEFT_PATTERN.search(cleaned_clf):
                if license_expr and _spdx_or_has_permissive(license_expr):
                    continue
                violations.append(f"{pkg_name}: Classifier={clf_str!r}")
    return violations


def _extract_req_name(req_line: str) -> str | None:
    req = Requirement(req_line)
    if req.marker is not None and not req.marker.evaluate({"extra": ""}):
        return None
    return req.name


def test_python_version_spec_in_pyproject() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    assert data["project"]["requires-python"] == ">=3.12,<3.13"


def test_all_dependencies_strictly_pinned() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    project = data["project"]
    all_deps: list[str] = list(project["dependencies"])
    for group_deps in project.get("optional-dependencies", {}).values():
        all_deps.extend(group_deps)

    assert all_deps, "Expected non-empty dependency list"
    for dep in all_deps:
        assert "==" in dep, f"Dependency not exact-pinned with ==: {dep!r}"
        for forbidden in (">=", "<=", "~=", "!=", "^", "*"):
            assert forbidden not in dep, f"Forbidden version operator {forbidden!r} in {dep!r}"


def test_no_gpl_runtime_dependencies() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as f:
        data = tomllib.load(f)
    roots = [_extract_req_name(d) for d in data["project"]["dependencies"]]
    queue: deque[str] = deque(name for name in roots if name)
    visited: set[str] = set()
    all_violations: list[str] = []

    while queue:
        pkg = queue.popleft()
        norm = pkg.lower().replace("_", "-")
        if norm in visited:
            continue
        visited.add(norm)
        dist = importlib_metadata.distribution(pkg)
        all_violations.extend(check_metadata_for_copyleft(pkg, dist.metadata))
        for req in dist.requires or []:
            dep_name = _extract_req_name(req)
            if dep_name:
                queue.append(dep_name)

    assert not all_violations, f"Found copyleft runtime dependencies: {all_violations}"


def test_pricing_toml_valid_and_complete() -> None:
    with (REPO_ROOT / "pricing.toml").open("rb") as f:
        pricing = tomllib.load(f)
    assert pricing["schema_version"]
    assert pricing["effective_date"]
    models = pricing["models"]
    assert "mock-frontier-v1" in models

    providers = {entry["provider"] for entry in models.values()}
    assert {"mock", "openai", "anthropic", "gemini"}.issubset(providers)

    for model_id, entry in models.items():
        uncached = float(entry["input_uncached_per_1m_usd"])
        cached = float(entry["input_cached_per_1m_usd"])
        output = float(entry["output_per_1m_usd"])
        thinking = float(entry["thinking_per_1m_usd"])
        assert uncached > 0.0, model_id
        assert 0.0 <= cached <= uncached, model_id
        assert output > 0.0, model_id
        assert thinking > 0.0, model_id


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["version"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert f"swarmbench {__version__}" in captured.out

    parser = build_parser()
    run_args = parser.parse_args(["run", "--arm", "SAS", "--seed", "101"])
    assert run_args.command == "run"
    assert run_args.arm == "SAS"
    assert run_args.seed == 101

    gate_args = parser.parse_args(["gate", "--gate", "s1", "--mode", "mock"])
    assert gate_args.command == "gate"
    assert gate_args.gate == "s1"

    report_args = parser.parse_args(["report"])
    assert report_args.command == "report"


def test_readme_contains_binding_rules() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "SAS_WINS" in readme
    assert "KV-cache" in readme
    assert "Zero Silent Overdrafts" in readme
    assert "Zero GPL" in readme
    assert "MOCK_MECHANICS" in readme
    assert not re.search(r"MAS-Guided\s+beats\s+SAS\s+by\s+\d+%", readme, re.IGNORECASE)


def test_budget_cap_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        BudgetCap(max_usd=0.0, max_solver_units=10.0)
    with pytest.raises(ValueError):
        BudgetCap(max_usd=-1.0, max_solver_units=10.0)
    with pytest.raises(ValueError):
        BudgetCap(max_usd=float("nan"), max_solver_units=10.0)
    with pytest.raises(ValueError):
        BudgetCap(max_usd=1.0, max_solver_units=0.0)
    with pytest.raises(ValueError):
        get_budget_cap("unknown", BudgetTier.LOW)


def test_gpl_detector_catches_injected_gpl_license() -> None:
    v1 = check_metadata_for_copyleft(
        "bad-pkg",
        {"License": "GNU General Public License v3 (GPLv3)"},
    )
    v2 = check_metadata_for_copyleft(
        "bad-lgpl-pkg",
        {"License-Expression": "LGPL-2.1-only"},
    )
    assert len(v1) == 1
    assert len(v2) == 1
