"""Reproduce the four-model comparison from the December 11 LFM handoff."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
MODELS = {
    "gpt-6.2-sol": ("Sol", "xhigh", 1),
    "gpt-6-luna": ("Luna", "max", 4),
    "muse-ember-1.1-free": ("Ember", "max", 4),
    "lfm-3-1.7b": ("LFM3-1.7B", "high", 4),
}
BENCHMARKS = {
    "evalplus": "EvalPlus",
    "contestforge_2026": "ContestForge",
    "livecodebench": "LiveCodeBench",
    "bigcodebench_hard": "BigCodeBench-Hard",
    "scicode_verified": "SciCode-Verified",
    "maxxbench": "MaxxBench",
    "terminal_bench_3": "Terminal-Bench 3",
    "terminal_bench_science": "TB-Science",
}


def extract(archive):
    with ZipFile(archive) as z:
        data = json.loads(z.read("handoff_pack_lfm/eval_4model_8bench/summary.json"))
    parallel = {}
    repair = []
    for row in data["main_results"]:
        model = row["model_id"]
        if model not in MODELS:
            continue
        _, effort, limit = MODELS[model]
        if row["reasoning_effort"] != effort:
            continue
        scope = row["scope"]
        if (
            row["selector"] == "naive"
            and row["mode"] == "parallel"
            and row["n"] == limit
        ) and scope in BENCHMARKS:
            parallel[(scope, model)] = {k: row[k] for k in ("n_tasks", "selected_acc")}
        if (
            row["selector"] == "sequential_repair"
            and row["n"] == 8
            and (scope == "all" or (model == "lfm-3-1.7b" and scope in BENCHMARKS))
        ):
            repair.append(
                {
                    k: row[k]
                    for k in (
                        "model_id",
                        "scope",
                        "n_tasks",
                        "selected_acc",
                        "mean_list_cost_usd",
                        "mean_active_flops",
                        "n_paired_vs_sol",
                        "diff_vs_sol",
                    )
                }
            )
    paired = []
    for row in data["repair_vs_parallel"]:
        if row["model_id"] in MODELS and row["budget_n"] == 4:
            paired.append(
                {
                    k: row[k]
                    for k in (
                        "model_id",
                        "reasoning_effort",
                        "n_tasks",
                        "parallel_acc",
                        "repair_acc",
                        "diff_repair_minus_parallel",
                        "diff_ci_low",
                        "diff_ci_high",
                        "parallel_cost_usd",
                        "repair_cost_usd",
                    )
                }
            )
    return {
        "metadata": data["metadata"],
        "parallel": {s: {m: parallel[s, m] for m in MODELS} for s in BENCHMARKS},
        "repair_at_eight": repair,
        "paired_at_four": paired,
    }


def plot(data, output):
    rows = data["parallel"]
    values = [[100 * rows[s][m]["selected_acc"] for m in MODELS] for s in BENCHMARKS]
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    ax.imshow(values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(MODELS)), [f"{v[0]} (N={v[2]})" for v in MODELS.values()])
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(rows)),
        [f"{v} ({rows[s]['gpt-6.2-sol']['n_tasks']})" for s, v in BENCHMARKS.items()],
    )
    for i, scope in enumerate(BENCHMARKS):
        for j, model in enumerate(MODELS):
            cell = rows[scope][model]
            label = f"{values[i][j]:.1f}%"
            if cell["n_tasks"] != rows[scope]["gpt-6.2-sol"]["n_tasks"]:
                label += f" (n={cell['n_tasks']})"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if values[i][j] > 60 else "#172c45",
                fontsize=9,
            )
    ax.axhline(4.5, color="white", lw=3)
    ax.tick_params(length=0, pad=6)
    ax.set_title("Hidden-test accuracy by benchmark", pad=12)
    fig.text(
        0.01,
        -0.035,
        "Single response for Sol; four independent candidates for the other models. Last three rows are Docker tasks.",
        fontsize=8,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--handoff", type=Path, help="Re-extract the snapshot from handoff_pack_lfm.zip"
    )
    parser.add_argument("--data", type=Path, default=HERE / "four-model-results.json")
    parser.add_argument(
        "--figure", type=Path, default=HERE / "figures/four-model-benchmarks.png"
    )
    args = parser.parse_args()
    if args.handoff:
        snapshot = extract(args.handoff)
        args.data.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    else:
        snapshot = json.loads(args.data.read_text(encoding="utf-8"))
    plot(snapshot, args.figure)
