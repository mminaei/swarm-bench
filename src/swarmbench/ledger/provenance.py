from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from swarmbench.config import ExecutionMode


@dataclass(frozen=True, slots=True)
class RunProvenance:
    schema_version: str
    git_commit: str
    git_dirty: bool
    seed: int
    problem_spec_sha256: str
    model_id: str
    temperature: float
    pricing_sha256: str
    execution_mode: ExecutionMode
    python_version: str
    platform: str
    installed_packages: dict[str, str]
    created_utc: str


def sha256_canonical_json(payload: Any) -> str:
    """SHA-256 hex digest of canonical JSON (sorted keys, compact, allow_nan=False)."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _detect_git_info(repo_root: Path) -> tuple[str, bool]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=repo_root,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit, bool(dirty_out)
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def _collect_installed_packages() -> dict[str, str]:
    pkgs: dict[str, str] = {}
    for dist in importlib_metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            pkgs[str(name)] = str(dist.version)
    return dict(sorted(pkgs.items(), key=lambda kv: kv[0].lower()))


def capture_provenance(
    *,
    seed: int,
    problem_spec: dict[str, Any],
    model_id: str,
    temperature: float,
    pricing_sha256: str,
    execution_mode: ExecutionMode,
    repo_root: Path | None = None,
) -> RunProvenance:
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[3]
    git_commit, git_dirty = _detect_git_info(root)
    return RunProvenance(
        schema_version="1.0.0",
        git_commit=git_commit,
        git_dirty=git_dirty,
        seed=seed,
        problem_spec_sha256=sha256_canonical_json(problem_spec),
        model_id=model_id,
        temperature=temperature,
        pricing_sha256=pricing_sha256,
        execution_mode=execution_mode,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        installed_packages=_collect_installed_packages(),
        created_utc=datetime.now(UTC).isoformat(),
    )


def write_run_artifacts(
    run_dir: Path,
    *,
    config_payload: dict[str, Any],
    provenance: RunProvenance,
) -> tuple[Path, Path]:
    """Write canonical config.json and provenance.json inside run_dir (creating dir if needed)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    provenance_path = run_dir / "provenance.json"

    config_text = json.dumps(config_payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    prov_dict = asdict(provenance)
    prov_dict["execution_mode"] = provenance.execution_mode.value
    prov_text = json.dumps(prov_dict, sort_keys=True, indent=2, allow_nan=False) + "\n"

    config_path.write_text(config_text, encoding="utf-8")
    provenance_path.write_text(prov_text, encoding="utf-8")
    return config_path, provenance_path
