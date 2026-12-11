"""Publication-grade figure generator (PNG 300 DPI + SVG) for all 6 study charts."""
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
    "hy4-flash",
    "deepseek-v4.1-flash",
    "flint-v1.1",
    "lfm-3-1.7b",
    "qwen4-35b-a3b",
    "inkling-2-mini",
    "gpt-6.2-sol",
]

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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _model_color(model_id: str) -> str:
    if model_id == "gpt-6.2-sol":
        return "#111111"
    if model_id in MODEL_ORDER:
        return PALETTE[MODEL_ORDER.index(model_id) % len(PALETTE)]
    return PALETTE[abs(hash(model_id)) % len(PALETTE)]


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
# Figure 1: Dollar Pareto Across All Models + Hybrid Escalation + Multi-Model
# ---------------------------------------------------------------------------


def plot_fig1_dollar_pareto(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
    hybrid = summary.get("hybrid_escalation", [])
    ensemble = summary.get("multimodel_ensemble", [])

    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    overall_par = [
        r
        for r in main
        if r.get("scope_type") == "overall"
        and r.get("mode") == "parallel"
        and r.get("selector") == "naive"
        and not r.get("is_large_ref")
    ]

    # Pick each model's best effort bucket (or plot min solid, max dotted)
    by_model_eff: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in overall_par:
        by_model_eff[(r["model_id"], r["effort_bucket"])].append(r)

    all_points: List[Tuple[float, float]] = []
    has_promo = False

    for (model_id, eff_bucket), rows in sorted(by_model_eff.items()):
        rows.sort(key=lambda x: x["n"])
        xs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in rows]
        ys = [float(r["selected_acc"]) * 100.0 for r in rows]
        promo = bool(rows[0].get("promo_free", False))
        if promo:
            has_promo = True
        color = _model_color(model_id)
        ls = "-" if eff_bucket == "min" else "--"
        marker = "o" if eff_bucket == "min" else "s"
        mfc = "white" if promo else color
        label = f"{model_id} ({eff_bucket}){'*' if promo else ''}"

        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=6.5,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.6,
            linewidth=1.8,
            label=label,
            zorder=3,
        )
        # Annotate N=1 and max N lightly
        if len(rows) >= 2:
            ax.annotate(
                f"N={rows[0]['n']}",
                (xs[0], ys[0]),
                textcoords="offset points",
                xytext=(-4, -11),
                fontsize=7.5,
                color=color,
                alpha=0.85,
            )
            ax.annotate(
                f"N={rows[-1]['n']}",
                (xs[-1], ys[-1]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.5,
                color=color,
                alpha=0.85,
            )
        all_points.extend(zip(xs, ys))

    # Hybrid Escalation curve (take primary small model gpt-6-luna if present, else first)
    if hybrid:
        by_hm: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for h in hybrid:
            by_hm[(h["model_id"], h["effort_bucket"])].append(h)
        preferred = [k for k in by_hm if k[0] == "gpt-6-luna"] or sorted(by_hm.keys())[:1]
        for hk in preferred[:1]:
            hrows = sorted(by_hm[hk], key=lambda x: x["k_small"])
            hxs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in hrows]
            hys = [float(r["accuracy"]) * 100.0 for r in hrows]
            ax.plot(
                hxs,
                hys,
                color="#111111",
                linestyle=":",
                marker="^",
                markersize=7.5,
                linewidth=2.0,
                label=f"Hybrid Escalation ({hk[0]} {hk[1]} -> Sol)",
                zorder=4,
            )
            all_points.extend(zip(hxs, hys))

    # Heterogeneous Multi-Model Best-of-8 markers
    if ensemble:
        exs = [max(1e-6, float(r["mean_list_cost_usd"])) for r in ensemble]
        eys = [float(r["selected_acc"]) * 100.0 for r in ensemble]
        ax.scatter(
            exs,
            eys,
            color="#E69F00",
            edgecolor="#111111",
            marker="D",
            s=75,
            linewidth=1.2,
            zorder=5,
            label="Multi-Model Ensemble (2x4 families)",
        )
        all_points.extend(zip(exs, eys))

    # Large Reference (gpt-6.2-sol @ xhigh, N=1)
    sol = _find_sol_overall(main)
    if sol is not None:
        sol_y = float(sol["selected_acc"]) * 100.0
        sol_lo = float(sol["selected_ci_low"]) * 100.0
        sol_hi = float(sol["selected_ci_high"]) * 100.0
        sol_x = max(1e-6, float(sol["mean_list_cost_usd"]))
        ax.axhline(sol_y, color="#222222", linestyle="-.", linewidth=1.4, alpha=0.8, zorder=2)
        ax.axhspan(sol_lo, sol_hi, color="#222222", alpha=0.07, zorder=1)
        ax.scatter(
            [sol_x],
            [sol_y],
            color="#111111",
            marker="*",
            s=180,
            zorder=6,
            label=f"gpt-6.2-sol @ xhigh N=1 ({sol_y:.1f}%)",
        )
        all_points.append((sol_x, sol_y))

    # Draw subtle Pareto frontier
    frontier = _compute_pareto_frontier(all_points)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, color="#999999", linestyle="-", linewidth=1.0, alpha=0.55, zorder=1)

    if not all_points:
        _empty_panel(ax, "Dollar Cost Pareto Frontier", "No overall evaluation runs available yet.")
    else:
        ax.set_xscale("log")
        ax.set_xlabel("List-Price Cost per Task (USD, log scale; includes cache & verifier tokens)")
        ax.set_ylabel("Hidden-Test Pass Rate — Selected@N (%)")
        ax.set_title("Dollar Cost Pareto: Small Models x N vs. Large Reference (gpt-6.2-sol)")
        ax.set_ylim(-2, 105)
        ax.legend(loc="lower right", ncol=2 if len(by_model_eff) > 4 else 1)

    if has_promo:
        fig.text(
            0.01,
            -0.04,
            "*Open markers indicate promo-free models plotted at tier-equivalent imputed list prices "
            "(meta/muse-ember paid tier for muse-ember-1.1-free; 3B-active MoE tier for flint-v1.1).",
            fontsize=8,
            color="#555555",
            style="italic",
        )

    return _save_fig(fig, out_dir, "fig1_dollar_pareto")


# ---------------------------------------------------------------------------
# Figure 2: Active-Parameter FLOPs Pareto (Open-Weight Models)
# ---------------------------------------------------------------------------


def plot_fig2_flops_pareto(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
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
            "Awaiting Stage 2/3 open-weight model logs (1.7B -> 16B active params).",
        )
        return _save_fig(fig, out_dir, "fig2_flops_pareto")

    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in open_rows:
        by_key[(r["model_id"], r["effort_bucket"])].append(r)

    pts: List[Tuple[float, float]] = []
    for (model_id, eff_bucket), rows in sorted(by_key.items()):
        rows.sort(key=lambda x: x["n"])
        xs = [float(r["mean_active_flops"]) for r in rows]
        ys = [float(r["selected_acc"]) * 100.0 for r in rows]
        active_b = rows[0].get("active_params_b")
        b_tag = f" ({active_b:g}B act)" if active_b is not None else ""
        color = _model_color(model_id)
        ls = "-" if eff_bucket == "min" else "--"
        marker = "o" if eff_bucket == "min" else "s"
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=6.5,
            linewidth=1.8,
            label=f"{model_id}{b_tag} [{eff_bucket}]",
        )
        ax.annotate(
            f"N={rows[-1]['n']}",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
            color=color,
        )
        pts.extend(zip(xs, ys))

    frontier = _compute_pareto_frontier(pts)
    if len(frontier) >= 2:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, color="#555555", linestyle=":", linewidth=1.4, label="Active-FLOPs Pareto")

    sol = _find_sol_overall(main)
    if sol is not None:
        sol_y = float(sol["selected_acc"]) * 100.0
        ax.axhline(
            sol_y,
            color="#222222",
            linestyle="-.",
            linewidth=1.3,
            label=f"gpt-6.2-sol @ xhigh ({sol_y:.1f}%)",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Active-Parameter FLOPs per Task (2 x N_active x tokens, log scale)")
    ax.set_ylabel("Hidden-Test Pass Rate — Selected@N (%)")
    ax.set_title("Physical Compute Pareto: Open-Weight Small Models (1.7B -> 16B Active)")
    ax.set_ylim(-2, 105)
    ax.legend(loc="lower right")
    return _save_fig(fig, out_dir, "fig2_flops_pareto")


# ---------------------------------------------------------------------------
# Figure 3: Parallel Best-of-N vs Sequential Self-Repair & Latency
# ---------------------------------------------------------------------------


def plot_fig3_parallel_vs_repair_latency(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    rvp = summary.get("repair_vs_parallel", [])
    main = summary.get("main_results", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)

    if not rvp:
        _empty_panel(ax1, "Parallel vs. Sequential Repair (Budget)", "No paired repair & parallel logs yet.")
        _empty_panel(ax2, "Accuracy vs. Wall-Clock Latency", "No paired repair & parallel logs yet.")
        return _save_fig(fig, out_dir, "fig3_parallel_vs_repair_latency")

    by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rvp:
        by_me[(r["model_id"], r["effort_bucket"])].append(r)

    for idx, ((model_id, eff_bucket), rows) in enumerate(sorted(by_me.items())):
        rows.sort(key=lambda x: x["budget_n"])
        color = PALETTE[idx % len(PALETTE)]
        ns = [int(r["budget_n"]) for r in rows]
        par_y = [float(r["parallel_acc"]) * 100.0 for r in rows]
        rep_y = [float(r["repair_acc"]) * 100.0 for r in rows]
        par_lat = [float(r["parallel_latency_s"]) for r in rows]
        rep_lat = [float(r["repair_latency_s"]) for r in rows]

        ax1.plot(
            ns,
            par_y,
            color=color,
            linestyle="-",
            marker="o",
            linewidth=2.0,
            label=f"{model_id} ({eff_bucket}) Parallel",
        )
        ax1.plot(
            ns,
            rep_y,
            color=color,
            linestyle="--",
            marker="s",
            linewidth=2.0,
            label=f"{model_id} ({eff_bucket}) Repair",
        )

        ax2.plot(
            par_lat,
            par_y,
            color=color,
            linestyle="-",
            marker="o",
            linewidth=2.0,
            label=f"{model_id} ({eff_bucket}) Parallel",
        )
        ax2.plot(
            rep_lat,
            rep_y,
            color=color,
            linestyle="--",
            marker="s",
            linewidth=2.0,
            label=f"{model_id} ({eff_bucket}) Repair",
        )
        for n_val, lx, ly in zip(ns, rep_lat, rep_y):
            if n_val in (1, ns[-1]):
                ax2.annotate(
                    f"K={n_val}",
                    (lx, ly),
                    textcoords="offset points",
                    xytext=(4, -10),
                    fontsize=7.5,
                    color=color,
                )

    sol = _find_sol_overall(main)
    if sol is not None:
        sol_y = float(sol["selected_acc"]) * 100.0
        sol_lat = float(sol["mean_latency_s"])
        ax1.axhline(sol_y, color="#111111", linestyle="-.", linewidth=1.3, label="gpt-6.2-sol @ xhigh")
        ax2.axhline(sol_y, color="#111111", linestyle="-.", linewidth=1.3)
        ax2.scatter([sol_lat], [sol_y], color="#111111", marker="*", s=150, zorder=6, label="Sol @ xhigh")

    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_xlabel("Compute Budget (Parallel Attempts N / Max Repair Turns K)")
    ax1.set_ylabel("Hidden-Test Pass Rate (%)")
    ax1.set_title("Parallel Best-of-N vs. Sequential Self-Repair")
    ax1.set_ylim(-2, 105)
    ax1.legend(loc="lower right", fontsize=8)

    ax2.set_xlabel("Mean Wall-Clock Latency per Task (seconds)")
    ax2.set_title("Accuracy vs. Wall-Clock Latency Trade-off")
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_parallel_vs_repair_latency")


# ---------------------------------------------------------------------------
# Figure 4: Generation vs Selection Gap + 4 Selectors + Bandwidth Sweep
# ---------------------------------------------------------------------------


def plot_fig4_selection_gap_and_selectors(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    main = summary.get("main_results", [])
    bw = summary.get("bandwidth_sweep", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)

    # Pick anchor model/effort for selector comparison (prefer gpt-6-luna with most selectors)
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

    # Plot Oracle@N from naive rows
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
    ax1.set_title(f"Generation vs. Selection Gap ({anchor[0]}, {anchor[1]})")
    ax1.set_ylim(-2, 105)
    ax1.legend(loc="lower right", fontsize=7.8)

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
        ax2.set_title("Selector Robustness vs. Visible-Test Bandwidth")
        ax2.legend(loc="lower right", fontsize=7.8)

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
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel 1: Error Survival across N=1..8 (strictly matched single_turn cohort)
    survival = (error_analysis or {}).get("error_survival", [])
    par_surv = [
        r for r in survival
        if r.get("mode") == "parallel" and r.get("scope", "single_turn") == "single_turn"
    ]
    if not par_surv:
        _empty_panel(ax1, "Error Survival Across N=1..8", "Run label_errors.py first.")
    else:
        # Pick primary model (gpt-6-luna min or largest n_tasks)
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
        for key, lbl, col, ls, mk in err_series:
            vals = [float(r.get(key, 0.0)) * 100.0 for r in rows]
            if any(v > 0 for v in vals):
                ax1.plot(ns, vals, color=col, linestyle=ls, marker=mk, linewidth=1.9, label=lbl)

        ax1.set_xticks([1, 2, 4, 8])
        ax1.set_xlabel("Parallel Attempts (N)")
        ax1.set_ylabel("Residual Task Failure Rate (%)")
        ax1.set_title(f"Failure Survival ({pick[0]}, {pick[1]})")
        ax1.set_ylim(-2, 100)
        ax1.legend(loc="upper right", fontsize=7.8)

    # Panel 2: False-Pass / Test Overfitting across N (Parallel vs Repair)
    rvp = summary.get("repair_vs_parallel", [])
    main = summary.get("main_results", [])
    if rvp:
        by_me: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for r in rvp:
            by_me[(r["model_id"], r["effort_bucket"])].append(r)
        for idx, ((m_id, eff_b), rows) in enumerate(sorted(by_me.items())):
            rows.sort(key=lambda x: x["budget_n"])
            col = PALETTE[idx % len(PALETTE)]
            ns = [int(r["budget_n"]) for r in rows]
            ax2.plot(
                ns,
                [float(r["parallel_false_pass"]) * 100.0 for r in rows],
                color=col,
                linestyle="-",
                marker="o",
                linewidth=1.9,
                label=f"{m_id} ({eff_b}) Parallel",
            )
            ax2.plot(
                ns,
                [float(r["repair_false_pass"]) * 100.0 for r in rows],
                color=col,
                linestyle="--",
                marker="s",
                linewidth=1.9,
                label=f"{m_id} ({eff_b}) Repair",
            )
        ax2.set_xticks([1, 2, 4, 8])
        ax2.set_xlabel("Budget (N Attempts / K Turns)")
        ax2.set_ylabel("False-Pass Rate (%)")
        ax2.set_title("Test Overfitting: Parallel vs. Repair")
        ax2.legend(loc="upper left", fontsize=7.8)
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
                    color=PALETTE[idx % len(PALETTE)],
                    marker="o",
                    linewidth=1.9,
                    label=f"{m_id} ({eff_b})",
                )
            ax2.set_xticks([1, 2, 4, 8])
            ax2.set_xlabel("Parallel Attempts (N)")
            ax2.set_ylabel("False-Pass Rate (%)")
            ax2.set_title("False-Pass / Test Overfitting vs. N")
            ax2.legend(loc="upper left", fontsize=7.8)
        else:
            _empty_panel(ax2, "Test Overfitting (False-Pass)", "No runs available yet.")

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
        ax3.set_ylim(0, 1.12)
        ax3.set_ylabel("Score (0 to 1)")
        pval = cc.get("comparison", {}).get("p_value_two_sided")
        ptag = f" (p={pval:.3f})" if pval is not None else ""
        ax3.set_title(f"Confident Consensus Check{ptag}")
        ax3.legend(loc="upper right", fontsize=8)
    else:
        _empty_panel(
            ax3,
            "Confident Consensus Check",
            "Needs Layer-2 labeled failing groups\n(>=2 failing candidates per task).",
        )

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_error_survival_and_overfitting")


# ---------------------------------------------------------------------------
# Figure 6: Width vs Depth (Min vs Max Reasoning) & 4-Tier Complexity Ladder
# ---------------------------------------------------------------------------


def plot_fig6_width_vs_depth_and_tiers(summary: Dict[str, Any], out_dir: Path) -> List[Path]:
    wvd = summary.get("width_vs_depth", [])
    main = summary.get("main_results", [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)

    # Left: Width (N) vs Depth (min vs max effort) on Cost vs Accuracy
    overall_wvd = [r for r in wvd if r.get("scope_type") == "overall"]
    if not overall_wvd:
        _empty_panel(ax1, "Width (N) vs. Depth (Reasoning Effort)", "No min/max effort data yet.")
    else:
        by_model: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in overall_wvd:
            by_model[r["model_id"]][r["effort_bucket"]].append(r)

        for m_idx, (m_id, eff_map) in enumerate(sorted(by_model.items())[:4]):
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
                    markersize=6.5,
                    linewidth=1.9,
                    label=f"{m_id} ({eff_b})",
                )
                for r, x_v, y_v in zip(rows, xs, ys):
                    if r["n"] in (1, rows[-1]["n"]):
                        ax1.annotate(
                            f"N={r['n']}",
                            (x_v, y_v),
                            textcoords="offset points",
                            xytext=(3, 4 if eff_b == "max" else -11),
                            fontsize=7.5,
                            color=col,
                        )

        sol = _find_sol_overall(main)
        if sol is not None:
            ax1.axhline(
                float(sol["selected_acc"]) * 100.0,
                color="#111111",
                linestyle="-.",
                linewidth=1.3,
                label="gpt-6.2-sol @ xhigh",
            )
        ax1.set_xscale("log")
        ax1.set_xlabel("List Cost per Task (USD, log scale)")
        ax1.set_ylabel("Hidden-Test Pass Rate (%)")
        ax1.set_title("Width (Parallel N) vs. Depth (Min vs. Max Reasoning)")
        ax1.set_ylim(-2, 105)
        ax1.legend(loc="lower right", fontsize=8)

    # Right: 4-Tier Complexity Ladder (Small x 1 vs Small x Max-N vs Sol @ xhigh)
    tier_rows = [r for r in main if r.get("scope_type") == "tier"]
    if not tier_rows:
        _empty_panel(ax2, "4-Tier Complexity Ladder", "No per-tier results yet.")
    else:
        tiers = sorted({r["scope"] for r in tier_rows})
        x = np.arange(len(tiers))
        w = 0.25

        # Pick anchor small model (gpt-6-luna if present, else first non-ref)
        small_models = sorted({r["model_id"] for r in tier_rows if not r.get("is_large_ref")})
        anchor_m = "gpt-6-luna" if "gpt-6-luna" in small_models else (small_models[0] if small_models else None)

        small_1, small_max, sol_vals = [], [], []
        for t in tiers:
            t_small = [
                r
                for r in tier_rows
                if r["scope"] == t and r["model_id"] == anchor_m and r["mode"] == "parallel"
            ]
            # Best N=1 naive
            n1_cands = [r for r in t_small if int(r["n"]) == 1 and r["selector"] == "naive"]
            v1 = max((float(r["selected_acc"]) * 100.0 for r in n1_cands), default=0.0)
            # Best max-N across all selectors
            vmax = max((float(r["selected_acc"]) * 100.0 for r in t_small), default=0.0)
            # Sol @ xhigh
            t_sol = [
                r
                for r in tier_rows
                if r["scope"] == t and (r.get("is_large_ref") or r["model_id"] == "gpt-6.2-sol")
            ]
            vsol = max((float(r["selected_acc"]) * 100.0 for r in t_sol), default=0.0)

            small_1.append(v1)
            small_max.append(vmax)
            sol_vals.append(vsol)

        ax2.bar(x - w, small_1, width=w, color="#56B4E9", label=f"{anchor_m} x 1")
        ax2.bar(x, small_max, width=w, color="#0072B2", label=f"{anchor_m} x Max-N (Best Sel)")
        ax2.bar(x + w, sol_vals, width=w, color="#222222", label="gpt-6.2-sol @ xhigh")

        ax2.set_xticks(x)
        ax2.set_xticklabels([TIER_LABELS.get(t, t) for t in tiers], fontsize=8.8)
        ax2.set_xlabel("Benchmark Complexity Tier")
        ax2.set_title("4-Tier Complexity Ladder: Small Catch-Up vs. Large")
        ax2.legend(loc="upper right", fontsize=8.2)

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
