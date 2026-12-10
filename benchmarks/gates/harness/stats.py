from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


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
    exact_sign_wins: int
    exact_sign_ties: int
    exact_sign_losses: int
    per_pair_diffs: tuple[float, ...]


def _validate_finite_sequence(values: Sequence[float], name: str) -> NDArray[np.float64]:
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty")
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def summarize_distribution(values: Sequence[float]) -> DistributionSummary:
    arr = _validate_finite_sequence(values, "values")
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    return DistributionSummary(
        n=int(arr.size),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        q25=q25,
        q75=q75,
        iqr=q75 - q25,
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
    )


def paired_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> PairedBootstrapResult:
    """Compute paired bootstrap 95% percentile CI for mean(x_i - y_i) over matched seeds."""
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")
    if not (0.0 < alpha < 1.0) or not math.isfinite(alpha):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    arr_x = _validate_finite_sequence(x, "x")
    arr_y = _validate_finite_sequence(y, "y")
    if arr_x.shape != arr_y.shape:
        raise ValueError(f"Length mismatch: len(x)={len(x)} != len(y)={len(y)}")

    diffs = arr_x - arr_y
    n = int(diffs.size)
    q25 = float(np.percentile(diffs, 25))
    q75 = float(np.percentile(diffs, 75))

    if np.all(diffs == 0.0):
        ci_low = 0.0
        ci_high = 0.0
    else:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, n, size=(n_resamples, n))
        boot_means = diffs[indices].mean(axis=1)
        ci_low = float(np.quantile(boot_means, alpha / 2.0))
        ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    return PairedBootstrapResult(
        n_pairs=n,
        n_resamples=n_resamples,
        alpha=alpha,
        mean_diff=float(np.mean(diffs)),
        median_diff=float(np.median(diffs)),
        iqr_diff=q75 - q25,
        ci_low=ci_low,
        ci_high=ci_high,
        exact_sign_wins=int(np.sum(diffs > 0.0)),
        exact_sign_ties=int(np.sum(diffs == 0.0)),
        exact_sign_losses=int(np.sum(diffs < 0.0)),
        per_pair_diffs=tuple(float(v) for v in diffs.tolist()),
    )


def paired_bootstrap_ci_by_seed(
    x_by_seed: Mapping[int, float],
    y_by_seed: Mapping[int, float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> PairedBootstrapResult:
    """Validate identical seed keys and align strictly in sorted(seed) order."""
    if not x_by_seed or set(x_by_seed.keys()) != set(y_by_seed.keys()):
        raise ValueError(
            "x_by_seed and y_by_seed must be non-empty and share identical seed keys: "
            f"{sorted(x_by_seed.keys())} vs {sorted(y_by_seed.keys())}"
        )
    ordered_seeds = sorted(x_by_seed.keys())
    x_vals = [x_by_seed[s] for s in ordered_seeds]
    y_vals = [y_by_seed[s] for s in ordered_seeds]
    return paired_bootstrap_ci(
        x_vals,
        y_vals,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )
