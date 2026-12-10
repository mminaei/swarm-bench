from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from benchmarks.gates.harness.models import GateReport
from swarmbench.config import ArmName, BudgetTier, ExecutionMode

_ARM_STYLES: dict[str, tuple[str, str, str]] = {
    ArmName.SAS.value: ("#1f77b4", "o", "-"),
    ArmName.MAS_PROSE.value: ("#d62728", "s", "--"),
    ArmName.MAS_TYPED_GATE.value: ("#ff7f0e", "^", "-."),
    ArmName.MAS_GUIDED_T1.value: ("#2ca02c", "D", "-"),
    ArmName.MAS_GUIDED_T2.value: ("#9467bd", "P", ":"),
}


@dataclass(frozen=True, slots=True)
class ChartArtifact:
    name: str
    png_path: Path
    svg_path: Path
    execution_mode: str


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "svg.hashsalt": "swarm-bench-v1",
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
        }
    )


def _mode_banner_text(report: GateReport) -> str:
    if report.execution_mode == ExecutionMode.MOCK_MECHANICS:
        return "Execution Mode: MOCK_MECHANICS ($0 API spend — mechanics validation only)"
    if report.execution_mode == ExecutionMode.LIVE_LLM_MEASURED:
        return f"Execution Mode: LIVE_LLM_MEASURED (model: {report.model_id})"
    return f"Execution Mode: {report.execution_mode.value} (model: {report.model_id})"


def _save_figure(fig: Any, charts_dir: Path, name: str, mode: ExecutionMode) -> ChartArtifact:
    charts_dir.mkdir(parents=True, exist_ok=True)
    png_path = charts_dir / f"{name}.png"
    svg_path = charts_dir / f"{name}.svg"
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return ChartArtifact(
        name=name,
        png_path=png_path,
        svg_path=svg_path,
        execution_mode=mode.value,
    )


def _primary_track_dict(metrics: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    tracks = metrics.get("tracks", {})
    if not tracks:
        raise ValueError("Gate report metrics missing 'tracks' payload")
    trk_name = "netflow" if "netflow" in tracks else next(iter(sorted(tracks.keys())))
    return trk_name, dict(tracks[trk_name])


def plot_pareto_score_vs_usd(
    gate_s4: GateReport,
    gate_s5: GateReport | None,
    charts_dir: Path,
) -> ChartArtifact:
    """Plot Verified Composite Score vs. Equalized Realized USD across budget tiers."""
    _configure_matplotlib()
    trk_name, s4_track = _primary_track_dict(gate_s4.metrics)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    tiers = (BudgetTier.LOW.value, BudgetTier.MEDIUM.value, BudgetTier.HIGH.value)

    for arm in (
        ArmName.SAS.value,
        ArmName.MAS_PROSE.value,
        ArmName.MAS_TYPED_GATE.value,
        ArmName.MAS_GUIDED_T1.value,
    ):
        xs: list[float] = []
        ys: list[float] = []
        yerrs: list[float] = []
        for t in tiers:
            entry = s4_track.get(t, {}).get(arm)
            if not entry:
                continue
            xs.append(float(entry["mean_usd"]))
            ys.append(float(entry["median"]))
            yerrs.append(float(entry.get("iqr", 0.0)) * 0.5)
        if xs:
            color, marker, ls = _ARM_STYLES[arm]
            ax.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=arm,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=7,
                capsize=4,
            )

    if gate_s5 is not None and gate_s5.metrics.get("tracks"):
        s5_tracks = gate_s5.metrics["tracks"]
        s5_trk = s5_tracks.get(trk_name)
        if isinstance(s5_trk, dict):
            xs_t2: list[float] = []
            ys_t2: list[float] = []
            yerrs_t2: list[float] = []
            arm_t2 = ArmName.MAS_GUIDED_T2.value
            for t in tiers:
                entry = s5_trk.get(t, {}).get(arm_t2)
                if not entry:
                    continue
                xs_t2.append(float(entry["mean_usd"]))
                ys_t2.append(float(entry["median"]))
                yerrs_t2.append(float(entry.get("iqr", 0.0)) * 0.5)
            if xs_t2:
                color, marker, ls = _ARM_STYLES[arm_t2]
                ax.errorbar(
                    xs_t2,
                    ys_t2,
                    yerr=yerrs_t2,
                    label=f"{arm_t2} (no adjoint)",
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.8,
                    markersize=7,
                    capsize=4,
                )

    ax.set_xlabel("Equalized Realized Spend (USD)")
    ax.set_ylabel("Verified Composite Score [0-100] (Median +/- 0.5 IQR)")
    ax.set_ylim(-2.0, 105.0)
    ax.set_title(
        f"Pareto Frontier: Score vs. USD Spend ({trk_name})\n{_mode_banner_text(gate_s4)}",
        pad=10,
    )
    ax.legend(loc="best", frameon=True)
    return _save_figure(fig, charts_dir, "pareto_score_vs_usd", gate_s4.execution_mode)


def plot_state_corruption_rate(
    gate_s2: GateReport,
    charts_dir: Path,
) -> ChartArtifact:
    """Plot Adversarial Chaos Suite state corruption rate (%) across architectures."""
    _configure_matplotlib()
    counts = dict(gate_s2.metrics.get("corruption_count_by_arm", {}))
    rates = dict(gate_s2.metrics.get("corruption_rate_by_arm", {}))
    total = int(gate_s2.metrics.get("total_trials_per_arm", 20))
    arms = ["MAS-Prose", "MAS-TypedGate", "MAS-Guided"]
    pct_vals = [100.0 * float(rates.get(a, 0.0)) for a in arms]
    colors = ["#d62728", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    bars = ax.bar(arms, pct_vals, color=colors, width=0.52, edgecolor="#333333")
    for bar, arm, val in zip(bars, arms, pct_vals, strict=True):
        cnt = int(counts.get(arm, 0))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{cnt}/{total} ({val:.0f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylim(0.0, max(112.0, max(pct_vals, default=0.0) + 15.0))
    ax.set_ylabel("Corrupted Commits Landed (%)")
    ax.set_title(
        f"Adversarial Chaos Suite ({total} Trials): State Corruption Rate\n"
        f"{_mode_banner_text(gate_s2)}",
        pad=10,
    )
    return _save_figure(fig, charts_dir, "state_corruption_rate", gate_s2.execution_mode)


def plot_coordination_token_share(
    gate_s3: GateReport,
    gate_s4: GateReport,
    charts_dir: Path,
) -> ChartArtifact:
    """Plot stacked coordination vs. task/tool token share annotated with KV-cache share."""
    _configure_matplotlib()
    coord_map = dict(gate_s3.metrics.get("coordination_share", {}))
    reduction = float(gate_s3.metrics.get("coordination_token_reduction_pct", 0.0))
    _, s4_track = _primary_track_dict(gate_s4.metrics)
    med_s4 = dict(s4_track.get(BudgetTier.MEDIUM.value, {}))

    arms = [
        ArmName.SAS.value,
        ArmName.MAS_PROSE.value,
        ArmName.MAS_TYPED_GATE.value,
        ArmName.MAS_GUIDED_T1.value,
    ]
    coord_pcts: list[float] = []
    task_pcts: list[float] = []
    cached_pcts: list[float] = []

    for arm in arms:
        if arm in coord_map and "mean" in coord_map[arm]:
            c_share = float(coord_map[arm]["mean"])
        else:
            c_share = float(med_s4.get(arm, {}).get("mean_coordination_share", 0.0))
        c_pct = 100.0 * max(0.0, min(1.0, c_share))
        coord_pcts.append(c_pct)
        task_pcts.append(100.0 - c_pct)
        cached_pcts.append(100.0 * float(med_s4.get(arm, {}).get("mean_cached_input_share", 0.0)))

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.bar(arms, coord_pcts, label="Coordination / Handoff Tokens (%)", color="#e67e22", width=0.52)
    ax.bar(
        arms,
        task_pcts,
        bottom=coord_pcts,
        label="Task / Tool / Physics Tokens (%)",
        color="#3498db",
        width=0.52,
    )
    for idx, (c_pct, kv_pct) in enumerate(zip(coord_pcts, cached_pcts, strict=True)):
        ax.text(
            idx,
            102.0,
            f"Coord: {c_pct:.1f}%\nKV-cache: {kv_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.axhline(
        max(0.0, coord_pcts[1] * 0.40),
        color="#2ca02c",
        linestyle="--",
        linewidth=1.4,
        label=f"60% Reduction Threshold vs MAS-Prose (Measured: {reduction:.1%})",
    )
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("Token Composition (%)")
    ax.set_title(
        f"Coordination Token Share & Prefix KV-Cache Utilization (MEDIUM)\n"
        f"{_mode_banner_text(gate_s3)}",
        pad=10,
    )
    ax.legend(loc="lower right", frameon=True)
    return _save_figure(fig, charts_dir, "coordination_token_share", gate_s3.execution_mode)


def _load_gate_json(path: Path) -> GateReport:
    if not path.exists():
        raise FileNotFoundError(f"Required gate JSON report missing: {path}")
    return GateReport.from_dict(json.loads(path.read_text(encoding="utf-8")))


def generate_all_charts(reports_dir: Path, charts_dir: Path) -> tuple[ChartArtifact, ...]:
    """Load gate-s2.json, gate-s3.json, gate-s4.json (and optional gate-s5.json) strictly
    from reports_dir and generate all 3 chart PNG/SVG pairs.
    """
    gate_s2 = _load_gate_json(reports_dir / "gate-s2.json")
    gate_s3 = _load_gate_json(reports_dir / "gate-s3.json")
    gate_s4 = _load_gate_json(reports_dir / "gate-s4.json")
    s5_path = reports_dir / "gate-s5.json"
    gate_s5 = _load_gate_json(s5_path) if s5_path.exists() else None

    return (
        plot_pareto_score_vs_usd(gate_s4, gate_s5, charts_dir),
        plot_state_corruption_rate(gate_s2, charts_dir),
        plot_coordination_token_share(gate_s3, gate_s4, charts_dir),
    )
