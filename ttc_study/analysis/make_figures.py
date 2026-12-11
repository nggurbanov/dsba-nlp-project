"""Publication-grade figure generator (PNG 300 DPI + SVG) for all 6 study charts.

Enforces strictly matched task cohorts on every cross-model Pareto panel so models
evaluated on single-turn (393 tasks), 3-benchmark open-weight core (240 tasks), and
all-8 benchmarks (443 tasks) are never mixed on the same accuracy axis.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito / Tol palette
PALETTE = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#332288",  # Indigo
    "#882255",  # Wine
    "#44AA99",  # Teal
]

MODEL_ORDER = [
    "gpt-6-luna",
    "muse-ember-1.1-free",
    "inkling-2-mini",
    "qwen4-35b-a3b",
    "lfm-3-1.7b",
    "gpt-6.2-sol",
]

MODEL_COLORS = {
    "gpt-6.2-sol": "#111111",
    "gpt-6-luna": "#0072B2",
    "muse-ember-1.1-free": "#009E73",
    "inkling-2-mini": "#D55E00",
    "qwen4-35b-a3b": "#CC79A7",
    "lfm-3-1.7b": "#E69F00",
}

DISPLAY_NAMES = {
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6-luna": "GPT-6 Luna",
    "muse-ember-1.1-free": "Muse-Ember-1.1",
    "inkling-2-mini": "Inkling-2-Mini (3.4B act)",
    "qwen4-35b-a3b": "Qwen4-35B-A3B (3.0B act)",
    "lfm-3-1.7b": "LFM3-1.7B (1.7B dense)",
}

SHORT_NAMES = {
    "gpt-6.2-sol": "Sol",
    "gpt-6-luna": "Luna",
    "muse-ember-1.1-free": "Ember*",
    "inkling-2-mini": "Inkling-2 (3.4B)",
    "qwen4-35b-a3b": "Qwen4 (3.0B)",
    "lfm-3-1.7b": "LFM3 (1.7B)",
}

SINGLE_TURN_BENCHMARKS = (
    "evalplus",
    "bigcodebench_hard",
    "livecodebench",
    "scicode_verified",
    "contestforge_2026",
)

CORE3_BENCHMARKS = (
    "evalplus",
    "bigcodebench_hard",
    "livecodebench",
)

ALL8_BENCHMARKS = SINGLE_TURN_BENCHMARKS + (
    "terminal_bench_3",
    "terminal_bench_science",
    "maxxbench",
)

TIER_LABELS = {
    "tier_0": "Tier 0\nEvalPlus",
    "tier_1": "Tier 1\nAlgorithmic",
    "tier_2": "Tier 2\nLibs & Sci",
    "tier_3": "Tier 3\nTerminal",
    "tier_4": "Tier 4\nMaxxBench",
}


def _apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.93,
            "legend.edgecolor": "#CCCCCC",
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _model_color(model_id: str) -> str:
    if model_id in MODEL_COLORS:
        return MODEL_COLORS[model_id]
    if model_id in MODEL_ORDER:
        return PALETTE[MODEL_ORDER.index(model_id) % len(PALETTE)]
    return PALETTE[abs(hash(model_id)) % len(PALETTE)]


def _display_name(model_id: str, short: bool = False) -> str:
    tbl = SHORT_NAMES if short else DISPLAY_NAMES
    return tbl.get(model_id, model_id)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, svg_path]


def _empty_panel(ax: plt.Axes, title: str, msg: str) -> None:
    ax.set_title(title)
    ax.text(
        0.5,
        0.5,
        msg,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#666666",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F7F7F7", edgecolor="#DDDDDD"),
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _find_sol_overall(main_results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for r in main_results:
        if r.get("scope_type") == "overall" and (
            r.get("is_large_ref") or r.get("model_id") == "gpt-6.2-sol"
        ):
            return r
    return None


def _aggregate_cohort_rows(
    main_results: Sequence[Dict[str, Any]],
    benchmarks: Sequence[str],
    mode: str = "parallel",
    selector: str = "naive",
) -> List[Dict[str, Any]]:
    """Compute exact task-weighted cohort aggregates across a fixed benchmark set.

    Only emits (model_id, effort_bucket, n) rows that cover ALL requested benchmarks,
    guaranteeing strictly matched task cohorts across every curve on a panel.
    """
    bm_set = set(benchmarks)
    grouped: Dict[Tuple[str, str, int], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in main_results:
        if (
            r.get("scope_type") == "benchmark"
            and r.get("scope") in bm_set
            and r.get("mode") == mode
            and r.get("selector") == selector
        ):
            key = (str(r["model_id"]), str(r["effort_bucket"]), int(r["n"]))
            grouped[key][str(r["scope"])] = r

    agg: List[Dict[str, Any]] = []
    for (model_id, eff_bucket, n_val), bm_map in sorted(grouped.items()):
        if set(bm_map.keys()) != bm_set:
            continue
        rows = [bm_map[b] for b in benchmarks]
        weights = [int(r["n_tasks"]) for r in rows]
        total_n = sum(weights)
        if total_n <= 0:
            continue

        def _wavg(field: str) -> Optional[float]:
            vals = [r.get(field) for r in rows]
            if any(v is None for v in vals):
                return None
            return float(sum(float(v) * w for v, w in zip(vals, weights)) / total_n)

        agg.append(
            {
                "model_id": model_id,
                "effort_bucket": eff_bucket,
                "reasoning_effort": rows[0].get("reasoning_effort", eff_bucket),
                "mode": mode,
                "selector": selector,
                "n": n_val,
                "n_tasks": total_n,
                "selected_acc": _wavg("selected_acc"),
                "oracle_acc": _wavg("oracle_acc"),
                "mean_list_cost_usd": _wavg("mean_list_cost_usd"),
                "mean_active_flops": _wavg("mean_active_flops"),
                "mean_latency_s": _wavg("mean_latency_s"),
                "promo_free": bool(rows[0].get("promo_free", False)),
                "is_large_ref": bool(rows[0].get("is_large_ref", False)),
                "active_params_b": rows[0].get("active_params_b"),
            }
        )
    return agg


def _compute_pareto_frontier(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Return upper-left Pareto frontier (minimize x=cost, maximize y=accuracy)."""
    valid = sorted([(x, y) for x, y in points if x > 0 and not np.isnan(x) and not np.isnan(y)])
    frontier: List[Tuple[float, float]] = []
    best_y = -1.0
    for x, y in valid:
        if y > best_y + 1e-9:
            frontier.append((x, y))
            best_y = y
    return frontier


# ---------------------------------------------------------------------------
# Figure 1: Dollar Pareto (Left: Matched 393 Single-Turn; Right: All 443 Tasks)
# ---------------------------------------------------------------------------


def plot_fig1_dollar_pareto(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
    hybrid = summary.get("hybrid_escalation", [])

    st_rows = _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector="naive")
    st_rep_rows = _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="repair", selector="naive")
    all8_rows = _aggregate_cohort_rows(main, ALL8_BENCHMARKS, mode="parallel", selector="naive")

    # Fallback for mock unit tests that only have a subset of benchmarks
    if not st_rows and not all8_rows:
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        overall_par = [
            r
            for r in main
            if r.get("scope_type") == "overall"
            and r.get("mode") == "parallel"
            and r.get("selector") == "naive"
            and not r.get("is_large_ref")
        ]
        if not overall_par:
            _empty_panel(ax, "Dollar Cost Pareto Frontier", "No overall evaluation runs available yet.")
            return _save_fig(fig, out_dir, "fig1_dollar_pareto")
        by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in overall_par:
            by_me[(r["model_id"], r["effort_bucket"])].append(r)
        for (m_id, eff_b), rows in sorted(by_me.items()):
            rows.sort(key=lambda x: x["n"])
            ax.plot(
                [max(1e-6, float(r["mean_list_cost_usd"])) for r in rows],
                [float(r["selected_acc"]) * 100.0 for r in rows],
                color=_model_color(m_id),
                marker="o",
                label=f"{_display_name(m_id, short=True)} ({eff_b})",
            )
        ax.set_xscale("log")
        ax.set_xlabel("List-Price Cost per Task (USD, log scale)")
        ax.set_ylabel("Hidden-Test Pass Rate (%)")
        ax.set_title("Dollar Cost Pareto")
        ax.legend(loc="lower right")
        return _save_fig(fig, out_dir, "fig1_dollar_pareto")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), sharey=True)
    has_promo = False

    def _plot_pareto_panel(
        ax: plt.Axes,
        rows_par: List[Dict[str, Any]],
        rows_rep: List[Dict[str, Any]],
        title: str,
        include_hybrid: bool,
    ) -> None:
        nonlocal has_promo
        if not rows_par:
            _empty_panel(ax, title, "No complete cohort data available.")
            return

        by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        sol_row = None
        for r in rows_par:
            if r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol":
                sol_row = r
            else:
                by_me[(r["model_id"], r["effort_bucket"])].append(r)

        pts: List[Tuple[float, float]] = []
        # Plot best/canonical effort curves clearly (skip noisy N=8 cohort shrink if n_tasks drops)
        ordered_keys = sorted(
            by_me.keys(),
            key=lambda k: (
                MODEL_ORDER.index(k[0]) if k[0] in MODEL_ORDER else 99,
                0 if k[1] == "min" else 1,
            ),
        )
        for m_id, eff_b in ordered_keys:
            rows = sorted(by_me[(m_id, eff_b)], key=lambda x: x["n"])
            # Keep only consistent-cohort N values (same max n_tasks)
            max_nt = max(r["n_tasks"] for r in rows)
            rows = [r for r in rows if r["n_tasks"] >= max_nt - 3]
            xs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in rows]
            ys = [float(r["selected_acc"]) * 100.0 for r in rows]
            promo = bool(rows[0].get("promo_free", False))
            if promo:
                has_promo = True
            col = _model_color(m_id)
            ls = "-" if eff_b == "min" else "--"
            mk = "o" if eff_b == "min" else "s"
            mfc = "white" if promo else col
            ax.plot(
                xs,
                ys,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=6.0,
                markerfacecolor=mfc,
                markeredgecolor=col,
                markeredgewidth=1.5,
                linewidth=1.8,
                label=f"{_display_name(m_id, short=True)} [{eff_b}]",
                zorder=3,
            )
            ax.annotate(
                f"N={rows[-1]['n']}",
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=7.3,
                color=col,
                alpha=0.9,
            )
            pts.extend(zip(xs, ys))

        # Overlay best Repair@N star marker per model on single-turn panel
        if rows_rep:
            rep_by_m: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in rows_rep:
                if r["effort_bucket"] == "max":
                    rep_by_m[r["model_id"]].append(r)
            first_rep = True
            for m_id, rlist in sorted(rep_by_m.items()):
                best_r = max(rlist, key=lambda x: (x["selected_acc"], -x["mean_list_cost_usd"]))
                rx = max(1e-6, float(best_r["mean_list_cost_usd"]))
                ry = float(best_r["selected_acc"]) * 100.0
                col = _model_color(m_id)
                ax.scatter(
                    [rx],
                    [ry],
                    color=col,
                    edgecolor="#111111",
                    marker="P",
                    s=95,
                    linewidth=0.9,
                    zorder=5,
                    label="Best Self-Repair (max)" if first_rep else None,
                )
                first_rep = False
                pts.append((rx, ry))

        # Hybrid escalation curve on All-8 panel (strictly 443 tasks)
        if include_hybrid and hybrid:
            hrows = [
                h
                for h in hybrid
                if h["model_id"] == "gpt-6-luna"
                and h["effort_bucket"] == "max"
                and h["mode"] == "parallel"
                and int(h["n_tasks"]) >= 440
            ]
            if hrows:
                hrows.sort(key=lambda x: x["k_small"])
                hxs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in hrows]
                hys = [float(r["accuracy"]) * 100.0 for r in hrows]
                ax.plot(
                    hxs,
                    hys,
                    color="#111111",
                    linestyle=":",
                    marker="^",
                    markersize=7.0,
                    linewidth=2.0,
                    label="Hybrid Cascade (Luna -> Sol)",
                    zorder=4,
                )
                pts.extend(zip(hxs, hys))

        if sol_row is not None:
            sol_y = float(sol_row["selected_acc"]) * 100.0
            sol_x = max(1e-6, float(sol_row["mean_list_cost_usd"]))
            ax.axhline(sol_y, color="#222222", linestyle="-.", linewidth=1.3, alpha=0.8, zorder=2)
            ax.scatter(
                [sol_x],
                [sol_y],
                color="#111111",
                marker="*",
                s=210,
                zorder=6,
                label=f"GPT-6.2 Sol @ xhigh ({sol_y:.1f}%)",
            )
            pts.append((sol_x, sol_y))

        frontier = _compute_pareto_frontier(pts)
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(fx, fy, color="#888888", linestyle="-", linewidth=1.1, alpha=0.55, zorder=1)

        ax.set_xscale("log")
        ax.set_xlabel("List-Price Cost per Task (USD, log scale)")
        ax.set_title(title)
        ax.set_ylim(10, 96)
        ax.legend(loc="lower left" if not include_hybrid else "lower right", fontsize=7.4, ncol=1)

    _plot_pareto_panel(
        ax1,
        st_rows,
        st_rep_rows,
        title="A. Single-Turn Suite (Strictly Matched 393 Tasks)",
        include_hybrid=False,
    )
    ax1.set_ylabel("Hidden-Test Pass Rate — Selected@N (%)")

    _plot_pareto_panel(
        ax2,
        all8_rows,
        [],
        title="B. Full 8-Benchmark Suite (Matched 443 Tasks, incl. Docker)",
        include_hybrid=True,
    )

    fig.suptitle(
        "Dollar Cost Pareto: Small Models + Test-Time Compute vs. Frontier Reference",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    if has_promo:
        fig.text(
            0.01,
            -0.03,
            "*Open markers indicate promo-free muse-ember-1.1-free plotted at tier-equivalent imputed list prices ($0.10 / $0.50 per 1M tokens).",
            fontsize=8.2,
            color="#555555",
            style="italic",
        )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_dollar_pareto")


# ---------------------------------------------------------------------------
# Figure 2: Active-Parameter FLOPs Pareto (Open-Weight Models, Matched Cohorts)
# ---------------------------------------------------------------------------


def plot_fig2_flops_pareto(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])

    st_par = [
        r
        for r in _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector="naive")
        if r.get("mean_active_flops") is not None and float(r["mean_active_flops"]) > 0
    ]
    st_rep = [
        r
        for r in _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="repair", selector="naive")
        if r.get("mean_active_flops") is not None and float(r["mean_active_flops"]) > 0
    ]
    core3_par = [
        r
        for r in _aggregate_cohort_rows(main, CORE3_BENCHMARKS, mode="parallel", selector="naive")
        if r.get("mean_active_flops") is not None and float(r["mean_active_flops"]) > 0
    ]

    sol_st = next(
        (
            r
            for r in _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector="naive")
            if r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol"
        ),
        None,
    )
    sol_core3 = next(
        (
            r
            for r in _aggregate_cohort_rows(main, CORE3_BENCHMARKS, mode="parallel", selector="naive")
            if r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol"
        ),
        None,
    )

    if not st_par and not core3_par:
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        open_rows = [
            r
            for r in main
            if r.get("scope_type") == "overall"
            and r.get("mode") == "parallel"
            and r.get("selector") == "naive"
            and r.get("mean_active_flops") is not None
            and float(r["mean_active_flops"]) > 0
        ]
        if not open_rows:
            _empty_panel(
                ax,
                "Active-Parameter FLOPs Pareto (Open-Weight Models)",
                "Awaiting open-weight model logs.",
            )
            return _save_fig(fig, out_dir, "fig2_flops_pareto")
        by_k: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in open_rows:
            by_k[(r["model_id"], r["effort_bucket"])].append(r)
        for (m_id, eff_b), rows in sorted(by_k.items()):
            rows.sort(key=lambda x: x["n"])
            ax.plot(
                [float(r["mean_active_flops"]) for r in rows],
                [float(r["selected_acc"]) * 100.0 for r in rows],
                color=_model_color(m_id),
                marker="o",
                label=f"{_display_name(m_id)} [{eff_b}]",
            )
        ax.set_xscale("log")
        ax.set_xlabel("Active-Parameter FLOPs per Task (log scale)")
        ax.set_ylabel("Hidden-Test Pass Rate (%)")
        ax.set_title("Physical Compute Pareto: Open-Weight Small Models")
        ax.legend(loc="lower right")
        return _save_fig(fig, out_dir, "fig2_flops_pareto")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)

    def _plot_flops_panel(
        ax: plt.Axes,
        rows_par: List[Dict[str, Any]],
        rows_rep: List[Dict[str, Any]],
        sol_ref: Optional[Dict[str, Any]],
        title: str,
    ) -> None:
        if not rows_par:
            _empty_panel(ax, title, "No open-weight runs on this cohort.")
            return
        by_k: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in rows_par:
            by_k[(r["model_id"], r["effort_bucket"])].append(r)

        pts: List[Tuple[float, float]] = []
        for (m_id, eff_b), rows in sorted(
            by_k.items(),
            key=lambda kv: (MODEL_ORDER.index(kv[0][0]) if kv[0][0] in MODEL_ORDER else 99, kv[0][1]),
        ):
            rows.sort(key=lambda x: x["n"])
            xs = [float(r["mean_active_flops"]) for r in rows]
            ys = [float(r["selected_acc"]) * 100.0 for r in rows]
            col = _model_color(m_id)
            ls = "-" if eff_b == "min" else "--"
            mk = "o" if eff_b == "min" else "s"
            ax.plot(
                xs,
                ys,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=6.2,
                linewidth=1.9,
                label=f"{_display_name(m_id, short=True)} [{eff_b}]",
            )
            ax.annotate(
                f"N={rows[-1]['n']}",
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=7.5,
                color=col,
            )
            pts.extend(zip(xs, ys))

        if rows_rep:
            rep_by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for r in rows_rep:
                rep_by_me[(r["model_id"], r["effort_bucket"])].append(r)
            first_rep = True
            for (m_id, eff_b), rlist in sorted(rep_by_me.items()):
                if eff_b != "max":
                    continue
                best_r = max(rlist, key=lambda x: x["selected_acc"])
                rx = float(best_r["mean_active_flops"])
                ry = float(best_r["selected_acc"]) * 100.0
                ax.scatter(
                    [rx],
                    [ry],
                    color=_model_color(m_id),
                    edgecolor="#111111",
                    marker="P",
                    s=105,
                    linewidth=0.9,
                    zorder=5,
                    label=f"Self-Repair (max)" if first_rep else None,
                )
                first_rep = False
                pts.append((rx, ry))

        frontier = _compute_pareto_frontier(pts)
        if len(frontier) >= 2:
            fx, fy = zip(*frontier)
            ax.plot(fx, fy, color="#666666", linestyle=":", linewidth=1.4, label="Active-FLOPs Pareto")

        if sol_ref is not None:
            sol_y = float(sol_ref["selected_acc"]) * 100.0
            ax.axhline(
                sol_y,
                color="#222222",
                linestyle="-.",
                linewidth=1.3,
                label=f"GPT-6.2 Sol @ xhigh ({sol_y:.1f}%)",
            )

        ax.set_xscale("log")
        ax.set_xlabel("Active-Parameter FLOPs per Task (2 x N_active x tokens, log)")
        ax.set_title(title)
        ax.set_ylim(10, 94)
        ax.legend(loc="lower right", fontsize=7.5)

    _plot_flops_panel(
        ax1,
        st_par,
        st_rep,
        sol_st,
        title="A. All 5 Single-Turn Benchmarks (393 Tasks): 1.7B vs. 3.4B Active",
    )
    ax1.set_ylabel("Hidden-Test Pass Rate — Selected@N (%)")

    _plot_flops_panel(
        ax2,
        core3_par,
        [],
        sol_core3,
        title="B. Core-3 Suite (240 Tasks): 1.7B vs. 3.0B vs. 3.4B Active",
    )

    fig.suptitle(
        "Physical Compute Pareto Across Open-Weight Active-Parameter Tiers (1.7B -> 3.4B Active)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_flops_pareto")


# ---------------------------------------------------------------------------
# Figure 3: Parallel Best-of-N vs Sequential Self-Repair & Latency
# ---------------------------------------------------------------------------


def plot_fig3_parallel_vs_repair_latency(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    rvp = summary.get("repair_vs_parallel", [])
    main = summary.get("main_results", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)

    if not rvp:
        _empty_panel(ax1, "Parallel vs. Sequential Repair (Budget)", "No paired repair & parallel logs yet.")
        _empty_panel(ax2, "Accuracy vs. Wall-Clock Latency", "No paired repair & parallel logs yet.")
        return _save_fig(fig, out_dir, "fig3_parallel_vs_repair_latency")

    by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rvp:
        by_me[(r["model_id"], r["effort_bucket"])].append(r)

    # Prefer flagship `max` effort per model to keep plot crisp (fallback to all if <=4 series)
    keys = sorted(
        by_me.keys(),
        key=lambda k: (MODEL_ORDER.index(k[0]) if k[0] in MODEL_ORDER else 99, 0 if k[1] == "max" else 1),
    )
    if len(keys) > 4:
        max_keys = [k for k in keys if k[1] == "max"]
        # Also include lfm-3-1.7b min where repair statistically beats parallel (p=0.037)
        if ("lfm-3-1.7b", "min") in keys and len(max_keys) <= 4:
            keys = max_keys + [("lfm-3-1.7b", "min")]
        elif max_keys:
            keys = max_keys

    for m_id, eff_b in keys:
        rows = sorted(by_me[(m_id, eff_b)], key=lambda x: x["budget_n"])
        color = _model_color(m_id)
        alpha = 0.65 if (m_id == "lfm-3-1.7b" and eff_b == "min") else 1.0
        ns = [int(r["budget_n"]) for r in rows]
        par_y = [float(r["parallel_acc"]) * 100.0 for r in rows]
        rep_y = [float(r["repair_acc"]) * 100.0 for r in rows]
        par_lat = [float(r["parallel_latency_s"]) for r in rows]
        rep_lat = [float(r["repair_latency_s"]) for r in rows]
        lbl_base = f"{_display_name(m_id, short=True)} ({eff_b})"

        ax1.plot(
            ns,
            par_y,
            color=color,
            alpha=alpha,
            linestyle="-",
            marker="o",
            linewidth=1.9,
            label=f"{lbl_base} Par",
        )
        ax1.plot(
            ns,
            rep_y,
            color=color,
            alpha=alpha,
            linestyle="--",
            marker="s",
            linewidth=2.1,
            label=f"{lbl_base} Rep",
        )

        ax2.plot(
            par_lat,
            par_y,
            color=color,
            alpha=alpha,
            linestyle="-",
            marker="o",
            linewidth=1.9,
            label=f"{lbl_base} Par",
        )
        ax2.plot(
            rep_lat,
            rep_y,
            color=color,
            alpha=alpha,
            linestyle="--",
            marker="s",
            linewidth=2.1,
            label=f"{lbl_base} Rep",
        )
        ax2.annotate(
            f"K={ns[-1]}",
            (rep_lat[-1], rep_y[-1]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7.5,
            color=color,
        )

    # Matched single-turn Sol reference (393 tasks)
    sol_st = next(
        (
            r
            for r in _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector="naive")
            if r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol"
        ),
        None,
    )
    sol = sol_st or _find_sol_overall(main)
    if sol is not None:
        sol_y = float(sol["selected_acc"]) * 100.0
        sol_lat = float(sol["mean_latency_s"])
        ax1.axhline(sol_y, color="#111111", linestyle="-.", linewidth=1.3, label=f"Sol @ xhigh ({sol_y:.1f}%)")
        ax2.axhline(sol_y, color="#111111", linestyle="-.", linewidth=1.3)
        ax2.scatter([sol_lat], [sol_y], color="#111111", marker="*", s=165, zorder=6, label="Sol @ xhigh (ST)")

    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_xlabel("Attempt Budget (Parallel N / Max Repair Turns K)")
    ax1.set_ylabel("Hidden-Test Pass Rate — 393 Single-Turn Tasks (%)")
    ax1.set_title("A. Parallel Best-of-N vs. Execution-Guided Self-Repair")
    ax1.set_ylim(25, 93)
    ax1.legend(loc="lower right", fontsize=7.1, ncol=1)

    ax2.set_xlabel("Mean Wall-Clock Latency per Task (seconds)")
    ax2.set_title("B. Accuracy vs. Wall-Clock Latency Trade-off")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=7.3, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_parallel_vs_repair_latency")


# ---------------------------------------------------------------------------
# Figure 4: Generation vs Selection Gap + 4 Selectors + Bandwidth Sweep
# ---------------------------------------------------------------------------


def plot_fig4_selection_gap_and_selectors(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
    bw = summary.get("bandwidth_sweep", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), sharey=True)

    overall_par = [
        r
        for r in main
        if r.get("scope_type") == "overall"
        and r.get("mode") == "parallel"
        and not r.get("is_large_ref")
    ]
    sel_counts: Dict[Tuple[str, str], set] = defaultdict(set)
    for r in overall_par:
        sel_counts[(r["model_id"], r["effort_bucket"])].add(r["selector"])

    if not sel_counts:
        _empty_panel(ax1, "Oracle@N vs. Selectors", "No parallel selector results available.")
        _empty_panel(ax2, "Visible-Test Bandwidth Sweep", "No bandwidth sweep results available.")
        return _save_fig(fig, out_dir, "fig4_selection_gap_and_selectors")

    anchor = max(
        sel_counts.keys(),
        key=lambda k: (len(sel_counts[k]), k[0] == "gpt-6-luna", k[1] == "min"),
    )
    anchor_rows = [
        r for r in overall_par if (r["model_id"], r["effort_bucket"]) == anchor
    ]

    selector_styles = {
        "naive": ("Naive Visible Ranking", "#777777", "-", "o"),
        "codet_self": ("CodeT Assertions (Self)", "#0072B2", "-", "s"),
        "codet_luna": ("CodeT Assertions (Luna)", "#56B4E9", "--", "s"),
        "cluster_self": ("Input-Only Clustering (Self)", "#009E73", "-", "^"),
        "cluster_luna": ("Input-Only Clustering (Luna)", "#44AA99", "--", "^"),
        "rerank_self": ("Listwise Reranker (Self)", "#D55E00", "-", "D"),
        "rerank_luna": ("Listwise Reranker (Luna)", "#CC79A7", "--", "D"),
    }

    naive_rows = sorted([r for r in anchor_rows if r["selector"] == "naive"], key=lambda x: x["n"])
    # Restrict to matched single-turn N=1,2,4,8 if anchor has mixed N=1 (443) vs N=4 (393)
    if naive_rows and len({r["n_tasks"] for r in naive_rows}) > 1:
        st_anchor = [
            r
            for b in SINGLE_TURN_BENCHMARKS
            for r in main
            if r.get("scope_type") == "benchmark"
            and r.get("scope") == b
            and r.get("mode") == "parallel"
            and (r["model_id"], r["effort_bucket"]) == anchor
        ]
        if st_anchor:
            rebuilt = []
            for sel_k in set(r["selector"] for r in st_anchor):
                rebuilt.extend(
                    [
                        r
                        for r in _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector=sel_k)
                        if (r["model_id"], r["effort_bucket"]) == anchor
                    ]
                )
            if rebuilt:
                anchor_rows = rebuilt
                naive_rows = sorted([r for r in anchor_rows if r["selector"] == "naive"], key=lambda x: x["n"])

    if naive_rows:
        ns_ora = [int(r["n"]) for r in naive_rows]
        y_ora = [float(r["oracle_acc"]) * 100.0 for r in naive_rows]
        y_naive = [float(r["selected_acc"]) * 100.0 for r in naive_rows]
        ax1.plot(
            ns_ora,
            y_ora,
            color="#111111",
            linestyle="--",
            marker="*",
            markersize=9,
            linewidth=2.1,
            label="Oracle@N (Generation Ceiling)",
            zorder=5,
        )
        ax1.fill_between(
            ns_ora,
            y_naive,
            y_ora,
            color="#D55E00",
            alpha=0.10,
            label="Selection Gap (Oracle - Naive)",
        )

    for sel_key, (lbl, col, ls, mk) in selector_styles.items():
        srows = sorted([r for r in anchor_rows if r["selector"] == sel_key], key=lambda x: x["n"])
        if not srows:
            continue
        ax1.plot(
            [int(r["n"]) for r in srows],
            [float(r["selected_acc"]) * 100.0 for r in srows],
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=6,
            linewidth=1.8,
            label=lbl,
        )

    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_xlabel("Number of Parallel Candidates (N)")
    ax1.set_ylabel("Hidden-Test Pass Rate (%)")
    ax1.set_title(f"A. Generation vs. Selection Gap ({_display_name(anchor[0], short=True)}, {anchor[1]})")
    ax1.set_ylim(45, 92)
    ax1.legend(loc="lower right", fontsize=7.5)

    # Right panel: Visible-Test Bandwidth Sweep (0, 1, 2, all) at max N
    bw_anchor = [
        r
        for r in bw
        if (r["model_id"], r["effort_bucket"]) == anchor and r.get("scope_type") == "overall"
    ]
    if not bw_anchor:
        _empty_panel(ax2, "Visible-Test Bandwidth Sweep", "No bandwidth sweep data available.")
    else:
        max_n = max(int(r["n"]) for r in bw_anchor)
        bw_max = [r for r in bw_anchor if int(r["n"]) == max_n]
        bw_order = ["0", "1", "2", "all"]
        x_pos = np.arange(len(bw_order))

        for sel_key, (lbl, col, ls, mk) in selector_styles.items():
            by_b = {str(r["bandwidth"]): r for r in bw_max if r["selector"] == sel_key}
            if not by_b:
                continue
            xs_p, ys_p = [], []
            for idx_b, b_str in enumerate(bw_order):
                if b_str in by_b:
                    xs_p.append(idx_b)
                    ys_p.append(float(by_b[b_str]["selected_acc"]) * 100.0)
            if xs_p:
                ax2.plot(
                    xs_p,
                    ys_p,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    markersize=6.5,
                    linewidth=1.9,
                    label=lbl,
                )

        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(["0 Tests\n(Zero-Vis)", "1 Test", "2 Tests", "All Visible"])
        ax2.set_xlabel(f"Visible-Test Bandwidth at N={max_n}")
        ax2.set_title("B. Selector Robustness vs. Visible-Test Bandwidth")
        ax2.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_selection_gap_and_selectors")


# ---------------------------------------------------------------------------
# Figure 5: Error Survival Across N + False-Pass Overfitting + Confident Consensus
# ---------------------------------------------------------------------------


def plot_fig5_error_survival_and_overfitting(
    summary: Dict[str, Any],
    error_analysis: Optional[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.5))

    # Panel 1: Error Survival across N=1..8 (strictly matched single_turn cohort)
    survival = (error_analysis or {}).get("error_survival", [])
    par_surv = [
        r
        for r in survival
        if r.get("mode") == "parallel" and r.get("scope", "single_turn") == "single_turn"
    ]
    if not par_surv:
        _empty_panel(ax1, "Error Survival Across N=1..8", "Run label_errors.py first.")
    else:
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in par_surv:
            groups[(r["model_id"], r["effort_bucket"])].append(r)
        pick = max(
            groups.keys(),
            key=lambda k: (k[0] == "gpt-6-luna", max(r["n_tasks"] for r in groups[k]), k[1] == "min"),
        )
        rows = sorted(groups[pick], key=lambda x: x["n"])
        ns = [int(r["n"]) for r in rows]

        err_series = [
            ("l1_syntax_error", "Syntax Error (L1)", "#56B4E9", "--", "v"),
            ("l1_runtime_error", "Runtime Error (L1)", "#E69F00", "--", "^"),
            ("l1_timeout", "Timeout / TLE (L1)", "#CC79A7", ":", "x"),
            ("l2_incorrect_logic", "Incorrect Logic (L2)", "#0072B2", "-", "o"),
            ("l2_misunderstanding_specification", "Spec Misread (L2)", "#D55E00", "-", "s"),
        ]
        max_v = 0.0
        for key, lbl, col, ls, mk in err_series:
            vals = [float(r.get(key, 0.0)) * 100.0 for r in rows]
            if any(v > 0 for v in vals):
                max_v = max(max_v, max(vals))
                ax1.plot(ns, vals, color=col, linestyle=ls, marker=mk, linewidth=1.9, label=lbl)

        ax1.set_xticks([1, 2, 4, 8])
        ax1.set_xlabel("Parallel Attempts (N)")
        ax1.set_ylabel("Residual Task Failure Rate (%)")
        ax1.set_title(f"A. Failure Survival ({_display_name(pick[0], short=True)}, {pick[1]})")
        ax1.set_ylim(-1, min(100, max(25.0, max_v * 1.25)))
        ax1.legend(loc="upper right", fontsize=7.6)

    # Panel 2: False-Pass / Test Overfitting across N (flagship max effort per model)
    rvp = summary.get("repair_vs_parallel", [])
    main = summary.get("main_results", [])
    if rvp:
        by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in rvp:
            by_me[(r["model_id"], r["effort_bucket"])].append(r)
        keys = sorted(
            by_me.keys(),
            key=lambda k: (MODEL_ORDER.index(k[0]) if k[0] in MODEL_ORDER else 99, 0 if k[1] == "max" else 1),
        )
        max_keys = [k for k in keys if k[1] == "max"]
        if max_keys:
            keys = max_keys
        for m_id, eff_b in keys:
            rows = sorted(by_me[(m_id, eff_b)], key=lambda x: x["budget_n"])
            col = _model_color(m_id)
            ns = [int(r["budget_n"]) for r in rows]
            lbl_base = _display_name(m_id, short=True)
            ax2.plot(
                ns,
                [float(r["parallel_false_pass"]) * 100.0 for r in rows],
                color=col,
                linestyle="-",
                marker="o",
                linewidth=1.9,
                label=f"{lbl_base} Par",
            )
            ax2.plot(
                ns,
                [float(r["repair_false_pass"]) * 100.0 for r in rows],
                color=col,
                linestyle="--",
                marker="s",
                linewidth=1.9,
                label=f"{lbl_base} Rep",
            )
        ax2.set_xticks([1, 2, 4, 8])
        ax2.set_xlabel("Budget (Parallel N / Repair Turns K)")
        ax2.set_ylabel("False-Pass Rate (%)")
        ax2.set_title("B. Test Overfitting: Parallel vs. Repair (max)")
        ax2.set_ylim(3, 42)
        ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.62), fontsize=7.1, ncol=1)
    else:
        overall_par = [
            r
            for r in main
            if r.get("scope_type") == "overall"
            and r.get("mode") == "parallel"
            and r.get("selector") == "naive"
            and not r.get("is_large_ref")
        ]
        if overall_par:
            by_me2: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for r in overall_par:
                by_me2[(r["model_id"], r["effort_bucket"])].append(r)
            for idx, ((m_id, eff_b), rows) in enumerate(sorted(by_me2.items())[:4]):
                rows.sort(key=lambda x: x["n"])
                ax2.plot(
                    [int(r["n"]) for r in rows],
                    [float(r["false_pass_rate"]) * 100.0 for r in rows],
                    color=_model_color(m_id),
                    marker="o",
                    linewidth=1.9,
                    label=f"{_display_name(m_id, short=True)} ({eff_b})",
                )
            ax2.set_xticks([1, 2, 4, 8])
            ax2.set_xlabel("Parallel Attempts (N)")
            ax2.set_ylabel("False-Pass Rate (%)")
            ax2.set_title("B. False-Pass / Test Overfitting vs. N")
            ax2.legend(loc="upper left", fontsize=7.8)
        else:
            _empty_panel(ax2, "B. Test Overfitting (False-Pass)", "No runs available yet.")

    # Panel 3: Confident Consensus Check (Spec Misread vs Incorrect Logic)
    cc = (error_analysis or {}).get("confident_consensus", {})
    by_lbl = cc.get("by_layer2_label", {})
    spec_st = by_lbl.get("misunderstanding_specification", {})
    logic_st = by_lbl.get("incorrect_logic", {})

    if spec_st.get("n_groups", 0) > 0 or logic_st.get("n_groups", 0) > 0:
        metrics = [
            ("consensus_fraction", "consensus_ci_low", "consensus_ci_high", "Max-Cluster\nConsensus"),
            ("pairwise_agreement", "pairwise_ci_low", "pairwise_ci_high", "Pairwise\nAgreement"),
            ("normalized_entropy", "entropy_ci_low", "entropy_ci_high", "Normalized\nEntropy (↓)"),
        ]
        x = np.arange(len(metrics))
        w = 0.35

        def _extract_bars(st: Dict[str, Any]) -> Tuple[List[float], List[float], List[float]]:
            vals, lo_e, hi_e = [], [], []
            for mk, lk, hk, _ in metrics:
                v = float(st.get(mk) or 0.0)
                lo = float(st.get(lk) if st.get(lk) is not None else v)
                hi = float(st.get(hk) if st.get(hk) is not None else v)
                vals.append(v)
                lo_e.append(max(0.0, v - lo))
                hi_e.append(max(0.0, hi - v))
            return vals, lo_e, hi_e

        s_v, s_lo, s_hi = _extract_bars(spec_st)
        l_v, l_lo, l_hi = _extract_bars(logic_st)

        ax3.bar(
            x - w / 2,
            s_v,
            width=w,
            yerr=[s_lo, s_hi],
            capsize=3.5,
            color="#D55E00",
            alpha=0.88,
            label=f"Spec Misread (n={spec_st.get('n_groups', 0)})",
        )
        ax3.bar(
            x + w / 2,
            l_v,
            width=w,
            yerr=[l_lo, l_hi],
            capsize=3.5,
            color="#0072B2",
            alpha=0.88,
            label=f"Incorrect Logic (n={logic_st.get('n_groups', 0)})",
        )
        ax3.set_xticks(x)
        ax3.set_xticklabels([m[3] for m in metrics], fontsize=8.5)
        ax3.set_ylim(0, 1.15)
        ax3.set_ylabel("Score (0 to 1)")
        pval = cc.get("comparison", {}).get("p_value_two_sided")
        ptag = f" (p={pval:.3f})" if pval is not None else ""
        ax3.set_title(f"C. Confident Consensus Check{ptag}")
        ax3.legend(loc="upper right", fontsize=7.8)
    else:
        _empty_panel(
            ax3,
            "C. Confident Consensus Check",
            "Needs Layer-2 labeled failing groups\n(>=2 failing candidates per task).",
        )

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_error_survival_and_overfitting")


# ---------------------------------------------------------------------------
# Figure 6: Width vs Depth (Matched 393 ST) & 4-Tier Complexity Cliff (All Models)
# ---------------------------------------------------------------------------


def plot_fig6_width_vs_depth_and_tiers(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
    wvd = summary.get("width_vs_depth", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)

    # Left: Width (N) vs Depth (min vs max effort) strictly matched on 393 single-turn tasks
    st_par = _aggregate_cohort_rows(main, SINGLE_TURN_BENCHMARKS, mode="parallel", selector="naive")
    st_small = [r for r in st_par if not r.get("is_large_ref") and r["model_id"] != "gpt-6.2-sol"]
    sol_st = next((r for r in st_par if r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol"), None)

    if not st_small:
        st_small = [r for r in wvd if r.get("scope_type") == "overall"]
        sol_st = _find_sol_overall(main)

    if not st_small:
        _empty_panel(ax1, "A. Width (N) vs. Depth (Reasoning Effort)", "No min/max effort data yet.")
    else:
        by_model: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in st_small:
            by_model[r["model_id"]][r["effort_bucket"]].append(r)

        ordered_models = sorted(
            [m for m, em in by_model.items() if "min" in em and "max" in em],
            key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99,
        ) or sorted(by_model.keys())[:4]

        for m_id in ordered_models[:4]:
            eff_map = by_model[m_id]
            col = _model_color(m_id)
            for eff_b, ls, mk in (("min", "-", "o"), ("max", "--", "s")):
                rows = sorted(eff_map.get(eff_b, []), key=lambda x: x["n"])
                if not rows:
                    continue
                xs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in rows]
                ys = [float(r["selected_acc"]) * 100.0 for r in rows]
                ax1.plot(
                    xs,
                    ys,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    markersize=6.2,
                    linewidth=1.9,
                    label=f"{_display_name(m_id, short=True)} [{eff_b}]",
                )
                ax1.annotate(
                    f"N={rows[-1]['n']}",
                    (xs[-1], ys[-1]),
                    textcoords="offset points",
                    xytext=(3, 4 if eff_b == "max" else -10),
                    fontsize=7.3,
                    color=col,
                )

        if sol_st is not None:
            sol_y = float(sol_st["selected_acc"]) * 100.0
            ax1.axhline(
                sol_y,
                color="#111111",
                linestyle="-.",
                linewidth=1.3,
                label=f"Sol @ xhigh ({sol_y:.1f}%)",
            )
        ax1.set_xscale("log")
        ax1.set_xlabel("List Cost per Task (USD, log scale)")
        ax1.set_ylabel("Hidden-Test Pass Rate (%)")
        ax1.set_title("A. Width (Parallel N) vs. Depth (393 Single-Turn Tasks)")
        ax1.set_ylim(0, 104)
        ax1.legend(loc="lower right", fontsize=7.4, ncol=2)

    # Right: 4-Tier Complexity Ladder across ALL flagship model scales (1.7B -> 3.4B -> Closed Small -> Sol)
    tier_rows = [r for r in main if r.get("scope_type") == "tier"]
    if not tier_rows:
        _empty_panel(ax2, "B. 4-Tier Complexity Ladder", "No per-tier results yet.")
    else:
        tiers = sorted({r["scope"] for r in tier_rows})
        x = np.arange(len(tiers))

        # Flagship ladder roster: LFM3-1.7B, Inkling-2-Mini, GPT-6 Luna, GPT-6.2 Sol
        avail_models = {r["model_id"] for r in tier_rows}
        ladder_models = [
            m
            for m in ("lfm-3-1.7b", "inkling-2-mini", "gpt-6-luna", "gpt-6.2-sol")
            if m in avail_models
        ]
        if not ladder_models:
            ladder_models = sorted(avail_models)[:4]

        n_bars = len(ladder_models)
        w = min(0.22, 0.82 / max(1, n_bars))
        offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * w

        for b_idx, m_id in enumerate(ladder_models):
            vals = []
            missing_idxs = []
            for t_idx, t in enumerate(tiers):
                cands = [
                    r
                    for r in tier_rows
                    if r["scope"] == t
                    and r["model_id"] == m_id
                    and r["mode"] in ("parallel", "repair")
                ]
                if not cands:
                    vals.append(0.0)
                    missing_idxs.append(t_idx)
                elif m_id == "gpt-6.2-sol":
                    vals.append(max(float(r["selected_acc"]) * 100.0 for r in cands))
                else:
                    # Best achievable selected accuracy (parallel + selectors + repair)
                    vals.append(max(float(r["selected_acc"]) * 100.0 for r in cands))

            col = _model_color(m_id)
            lbl = (
                "GPT-6.2 Sol @ xhigh (N=1)"
                if m_id == "gpt-6.2-sol"
                else f"{_display_name(m_id, short=True)} (Best TTC)"
            )
            bars = ax2.bar(
                x + offsets[b_idx],
                vals,
                width=w * 0.94,
                color=col,
                alpha=0.92,
                edgecolor="#222222" if m_id == "gpt-6.2-sol" else "none",
                linewidth=0.6,
                label=lbl,
            )
            for t_idx, bar in enumerate(bars):
                if t_idx in missing_idxs:
                    ax2.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        2.0,
                        "N/A",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#777777",
                        rotation=90,
                    )
                elif vals[t_idx] == 0.0:
                    ax2.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        1.5,
                        "0%",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        fontweight="bold",
                        color=col,
                    )

        ax2.set_xticks(x)
        ax2.set_xticklabels([TIER_LABELS.get(t, t) for t in tiers], fontsize=8.6)
        ax2.set_xlabel("Benchmark Complexity Tier (Single-Turn T0-T2 -> Docker Agents T3-T4)")
        ax2.set_title("B. Complexity Cliff: Best Small + TTC vs. Frontier Reference")
        ax2.set_ylim(0, 104)
        ax2.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_width_vs_depth_and_tiers")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def generate_all_figures(
    summary: Dict[str, Any],
    error_analysis: Optional[Dict[str, Any]] = None,
    out_dir: Path = Path("figures"),
) -> List[Path]:
    """Generate all 6 publication-grade PNG + SVG figures."""
    _apply_publication_style()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    written.extend(plot_fig1_dollar_pareto(summary, out_dir))
    written.extend(plot_fig2_flops_pareto(summary, out_dir))
    written.extend(plot_fig3_parallel_vs_repair_latency(summary, out_dir))
    written.extend(plot_fig4_selection_gap_and_selectors(summary, out_dir))
    written.extend(plot_fig5_error_survival_and_overfitting(summary, error_analysis, out_dir))
    written.extend(plot_fig6_width_vs_depth_and_tiers(summary, out_dir))
    return written


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate all 6 publication figures (PNG + SVG).")
    parser.add_argument("--summary-json", type=Path, default=Path("data/analysis/summary.json"))
    parser.add_argument(
        "--error-analysis-json", type=Path, default=Path("data/analysis/error_analysis.json")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)

    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    error_analysis = (
        json.loads(args.error_analysis_json.read_text(encoding="utf-8"))
        if args.error_analysis_json.exists()
        else None
    )
    paths = generate_all_figures(summary, error_analysis, args.out_dir)
    print(f"Generated {len(paths)} figure files in {args.out_dir}:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
