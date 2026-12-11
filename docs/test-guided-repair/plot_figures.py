"""Render the eight report figures from the accompanying aggregate data."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#226f9f", "#ac5319"
NAMES = {
    "bigcodebench_hard": "BigCodeBench-Hard",
    "contestforge_2026": "ContestForge",
    "evalplus": "EvalPlus",
    "livecodebench": "LiveCodeBench",
    "scicode_verified": "SciCode-Verified",
}


def save(fig, path):
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def benchmark_comparison(data, out):
    rows = sorted(data["benchmarks"], key=lambda r: r["diff_vs_sol"])
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    labels = []
    for y, row in enumerate(rows):
        value, lo, hi = [
            100 * row[k]
            for k in ("diff_vs_sol", "diff_vs_sol_ci_low", "diff_vs_sol_ci_high")
        ]
        ax.errorbar(
            value, y, xerr=[[value - lo], [hi - value]], fmt="o", color=BLUE, capsize=4
        )
        ax.annotate(
            f"{value:+.1f}",
            (hi, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
        labels.append(f"{NAMES[row['scope']]} (n={row['n_tasks']})")
    ax.axvline(0, color=".45", linestyle="--", linewidth=1)
    ax.set(
        yticks=range(len(rows)),
        yticklabels=labels,
        xlim=(-22, 38),
        ylim=(-0.6, len(rows) - 0.4),
        xlabel="Luna repair (up to 8 attempts) minus Sol (1 attempt), percentage points",
        title="Hidden-test accuracy by benchmark",
    )
    ax.grid(axis="x", alpha=0.2)
    fig.text(
        0.01,
        -0.05,
        "Points are paired differences. Bars are 95% paired bootstrap intervals.",
        fontsize=8,
    )
    save(fig, out / "benchmark-differences.png")


def reference_curves(data, luna, out):
    repair = sorted(data["repair"], key=lambda r: r["n"])
    benchmarks = data["benchmarks"]
    total = sum(r["n_tasks"] for r in benchmarks)
    assert total == 393 and all(r["n_tasks"] == total for r in repair)
    matched = [r for r in luna if r["n_tasks"] == total]
    for metric in ("accuracy", "cost"):
        quality = metric == "accuracy"
        ref_key = "sol_acc" if quality else "sol_cost_usd"
        ref = 100 * sum(r[ref_key] * r["n_tasks"] for r in benchmarks) / total
        fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
        for rows, xkey, ykey, label, color, marker in [
            (
                repair,
                "n",
                "selected_acc" if quality else "mean_list_cost_usd",
                "Luna, repair",
                BLUE,
                "o",
            ),
            (
                matched,
                "budget_n",
                "parallel_acc" if quality else "parallel_cost_usd",
                "Luna, independent",
                ORANGE,
                "s",
            ),
        ]:
            xs = [r[xkey] for r in rows]
            ys = [100 * r[ykey] for r in rows]
            ax.plot(xs, ys, marker=marker, color=color, label=label)
        suffix = "%" if quality else "¢"
        ax.axhline(
            ref,
            ls="--",
            lw=1.3,
            color=".4",
            label=f"Sol, one attempt ({ref:.2f}{suffix})",
        )
        ax.set(
            xticks=[1, 2, 4, 8],
            xlabel="Maximum attempts for Luna",
            ylabel="Selected answers passing hidden tests (%)"
            if quality
            else "Mean list-price cost (US cents per task)",
            title="Hidden-test accuracy on 393 tasks"
            if quality
            else "Inference cost on the same 393 tasks",
            ylim=(74, 86) if quality else (0, 2.7),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="lower right" if quality else "center right", fontsize=9)
        fig.text(
            0.01,
            -0.055,
            "Luna (max) and Sol (xhigh). At N = 8, only 390 tasks have complete independent pools.",
            fontsize=8,
        )
        save(fig, out / f"rq1-{metric}.png")


def strategy_comparisons(data, luna, out):
    rows = [r for r in data["paired"] if r["budget_n"] > 1]
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    labels = []
    for y, r in enumerate(rows):
        name = "Luna" if r["model_id"] == "gpt-6-luna" else "Ember"
        value, lo, hi = [
            100 * r[k]
            for k in ("diff_repair_minus_parallel", "diff_ci_low", "diff_ci_high")
        ]
        ax.errorbar(
            value,
            y,
            xerr=[[value - lo], [hi - value]],
            fmt="o",
            color=BLUE if name == "Luna" else ORANGE,
            capsize=4,
        )
        ax.annotate(
            f"{value:+.2f}",
            (hi, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
        labels.append(f"{name}, N={r['budget_n']} (n={r['n_tasks']})")
    ax.axvline(0, color=".4", ls="--", lw=1)
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
        xlim=(-2, 8.5),
        title="Repair versus independent sampling",
        xlabel="Paired accuracy difference (percentage points), 95% bootstrap intervals",
    )
    save(fig, out / "rq2-accuracy-gap.png")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, field, scale, title, ylabel in [
        (axes[0], "cost_usd", 100, "List-price cost", "US cents per task"),
        (axes[1], "latency_s", 1, "Model-call latency", "Seconds per task"),
    ]:
        for key, name, marker, color in [
            ("repair", "Repair", "o", BLUE),
            ("parallel", "Independent", "s", ORANGE),
        ]:
            ax.plot(
                [r["budget_n"] for r in luna],
                [scale * r[f"{key}_{field}"] for r in luna],
                label=name,
                marker=marker,
                color=color,
            )
        ax.set(
            xlabel="Maximum attempts",
            xticks=[1, 2, 4, 8],
            ylabel=ylabel,
            title=title,
            ylim=(0, 2.6 if field == "cost_usd" else 140),
        )
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=9)
    fig.text(
        0.01,
        -0.055,
        "Luna (max). Matched tasks: 393 at N = 1, 2 and 4, and 390 at N = 8.",
        fontsize=8,
    )
    save(fig, out / "rq2-cost-time.png")


def error_rates(data, out):
    labels = [
        "Runtime exception",
        "Logic / algorithm error",
        "Specification misunderstanding",
    ]
    keys = [
        "l1_runtime_error",
        "l2_incorrect_logic",
        "l2_misunderstanding_specification",
    ]
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for r in data["error_rates"]:
        if r["n"] not in (1, 8):
            continue
        first = r["n"] == 1
        bars = ax.barh(
            [i + (-0.17 if first else 0.17) for i in range(3)],
            [100 * r[k] for k in keys],
            height=0.32,
            label="First attempt" if first else "Up to 8 attempts",
            color=".6" if first else BLUE,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set(
        yticks=range(3),
        yticklabels=labels,
        xlim=(0, 18),
        ylim=(2.65, -0.65),
        xlabel="Share of 393 tasks (%)",
        title="Error rates for Luna before and after repair",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.text(
        0.01,
        -0.055,
        "Runtime exceptions are observed. Sol assigned semantic labels. The two levels can overlap.",
        fontsize=8,
    )
    save(fig, out / "rq2-errors.png")


def test_figures(data, out):
    rows = sorted(data["repair"], key=lambda r: r["n"])
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for k, label, color, marker, dy in [
        ("vis_pass_rate", "Visible", ORANGE, "s", 7),
        ("selected_acc", "Hidden", BLUE, "o", -14),
    ]:
        xs = [r["n"] for r in rows]
        counts = [round(r[k] * r["n_tasks"]) for r in rows]
        ax.plot(xs, counts, marker=marker, color=color, label=label)
        for x, y in zip(xs, counts):
            ax.annotate(
                str(y),
                (x, y),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                color=color,
            )
    ax.set(
        xticks=xs,
        xlabel="Maximum attempts",
        ylabel="Tasks passing all checks",
        ylim=(279, 407),
        title="Visible and hidden outcomes on 393 Luna repair tasks",
    )
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    save(fig, out / "q3-test-outcomes.png")
    sweep = {r["bandwidth"]: r for r in data["bandwidth"]}
    rows = [sweep[b] for b in ("0", "1", "2", "all")]
    assert all(
        r["n_tasks"] == 89 and r["oracle_acc"] == rows[0]["oracle_acc"] for r in rows
    )
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    bars = ax.bar(
        range(4), [100 * r["selected_acc"] for r in rows], width=0.48, color=BLUE
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    oracle = 100 * rows[0]["oracle_acc"]
    ax.axhline(
        oracle,
        color=".4",
        ls="--",
        label=f"At least one candidate passes ({oracle:.1f}%)",
    )
    ax.set(
        xticks=range(4),
        xticklabels=["0", "1", "2", "All"],
        ylim=(0, 104),
        xlabel="Visible tests used for selection",
        ylabel="Hidden-test accuracy (%)",
        title="Selecting from eight Luna candidates on 89 ContestForge tasks",
    )
    ax.legend(loc="upper left", fontsize=9)
    fig.text(
        0.01,
        -0.055,
        "Same stored pools throughout. Luna used reasoning effort none.",
        fontsize=8,
    )
    save(fig, out / "q3-test-bandwidth.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "results.json")
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text(encoding="utf-8"))
    luna = sorted(
        (r for r in data["paired"] if r["model_id"] == "gpt-6-luna"),
        key=lambda r: r["budget_n"],
    )
    reference_curves(data, luna, args.out)
    strategy_comparisons(data, luna, args.out)
    error_rates(data, args.out)
    test_figures(data, args.out)
    benchmark_comparison(data, args.out)


if __name__ == "__main__":
    main()
