"""Part 2 analysis: re-checks and extra insights from handoff pack v1.1 aggregates.

Usage:  python3 insights.py [pack folder, default data/pack_v1] [output folder, default figures]
Writes: insights.json (all numbers quoted in the report) and fig_*.png.
Only aggregate tables are used; per-attempt JSONL logs are not in the pack.
"""
import csv, json, random, sys, collections
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "pack_v1"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SINGLE = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
DOCKER = ["maxxbench", "terminal_bench_3", "terminal_bench_science"]
NAMES = {"evalplus": "EvalPlus", "contestforge_2026": "Contest-\nForge", "livecodebench": "LiveCode-\nBench",
         "bigcodebench_hard": "BigCodeBench-\nHard", "scicode_verified": "SciCode-\nVerified",
         "maxxbench": "MaxxBench", "terminal_bench_3": "Terminal-\nBench 3", "terminal_bench_science": "TB-\nScience"}
INK, MUTED, GRID = "#1B1F24", "#5B6570", "#E3E7EA"
TEAL, AMBER, RED, BLUE = "#0F8F7E", "#C9761A", "#C8414B", "#2F6DB5"

main = list(csv.DictReader(open(PACK / "closed_models_eval/main_results.csv")))
band = list(csv.DictReader(open(PACK / "closed_models_eval/bandwidth_sweep.csv")))
groups = json.load(open(PACK / "error_taxonomy/error_analysis.json"))["confident_consensus"]["per_group"]
f = lambda v: float(v) if v not in ("", None) else None


def row(scope, model, effort, mode="parallel", selector="naive", n="1"):
    hits = [x for x in main if x["scope"] == scope and x["model_id"] == model and x["reasoning_effort"] == effort
            and x["mode"] == mode and x["selector"] == selector and x["n"] == n]
    assert len(hits) == 1, (scope, model, effort, mode, selector, n, len(hits))
    return hits[0]


res = {}

# 1. Confident consensus: pooled vs. stratified by benchmark (Simpson check)
L = ("misunderstanding_specification", "incorrect_logic")
by = collections.defaultdict(lambda: {l: [] for l in L})
for g in groups:
    if g["dominant_layer2"] in L:
        by[g["benchmark"]][g["dominant_layer2"]].append(g["consensus_fraction"])
mean = lambda v: sum(v) / len(v)


def stratified(d):  # inverse-variance-free weighting: w = n_a*n_b/(n_a+n_b), as in Mantel-Haenszel
    num = den = 0.0
    for b in d.values():
        a, c = b[L[0]], b[L[1]]
        if a and c:
            w = len(a) * len(c) / (len(a) + len(c))
            num, den = num + w * (mean(a) - mean(c)), den + w
    return num / den


random.seed(0)
boot = sorted(stratified({k: {l: random.choices(v[l], k=len(v[l])) for l in L} for k, v in by.items()})
              for _ in range(2000))
pooled = {l: mean([x for b in by.values() for x in b[l]]) for l in L}
res["consensus"] = {
    "pooled_spec": pooled[L[0]], "pooled_logic": pooled[L[1]],
    "stratified_diff": stratified(by), "stratified_ci": [boot[50], boot[1949]],
    "share_boot_above_0": sum(x > 0 for x in boot) / len(boot),
    "by_benchmark": {k: {"spec_n": len(v[L[0]]), "spec": mean(v[L[0]]) if v[L[0]] else None,
                         "logic_n": len(v[L[1]]), "logic": mean(v[L[1]]) if v[L[1]] else None}
                     for k, v in by.items()},
}

# 2. Selection gap: oracle (a correct candidate exists) vs. selected (naive visible-test pick), N = 8
res["selection_gap"] = {}
for scope in ["all", "contestforge_2026"]:
    for m, e in [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low")]:
        x = row(scope, m, e, n="8")
        res["selection_gap"][f"{scope}|{m}@{e}"] = {"selected": f(x["selected_acc"]), "oracle": f(x["oracle_acc"]),
                                                     "gap": f(x["selection_gap"]), "n_tasks": int(x["n_tasks"])}

# 3. Smarter selectors vs. naive (N = 8, single-turn overall), self-verification
res["selectors"] = {}
for m, e in [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low")]:
    for scope in ["all", "contestforge_2026"]:
        base = f(row(scope, m, e, n="8")["selected_acc"])
        res["selectors"][f"{scope}|{m}@{e}"] = {
            s: {"acc": f(row(scope, m, e, selector=s, n="8")["selected_acc"]),
                "gain_vs_naive": f(row(scope, m, e, selector=s, n="8")["selected_acc"]) - base,
                "cost": f(row(scope, m, e, selector=s, n="8")["mean_list_cost_usd"])}
            for s in ["naive", "codet_self", "cluster_self", "rerank_self"]}

# 4. Visible-test bandwidth (naive selector, N = 8, single-turn overall)
res["bandwidth"] = {}
for m, e in [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low")]:
    res["bandwidth"][f"{m}@{e}"] = {
        x["bandwidth"]: {"selected": f(x["selected_acc"]), "false_pass": f(x["false_pass_rate"])}
        for x in band if x["scope"] == "all" and x["model_id"] == m and x["reasoning_effort"] == e
        and x["selector"] == "naive" and x["n"] == "8"}

# 5. Benchmark saturation: spread across 5 configurations at N = 1
CONFIGS = [("gpt-6.2-sol", "xhigh"), ("gpt-6-luna", "max"), ("gpt-6-luna", "none"),
           ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]
res["spread_n1"] = {}
for b in SINGLE:
    accs = {f"{m}@{e}": f(row(b, m, e)["selected_acc"]) for m, e in CONFIGS}
    res["spread_n1"][b] = {"accs": accs, "spread": max(accs.values()) - min(accs.values())}

# 6. Width vs. depth on identical tasks: Luna none x8 (parallel / repair) vs Luna max x1 vs Sol x1
def pooled_acc_cost(model, effort, mode, selector, n):
    rows = [row(b, model, effort, mode, selector, n) for b in SINGLE]
    t = sum(int(x["n_tasks"]) for x in rows)
    return {"n_tasks": t, "acc": sum(f(x["selected_acc"]) * int(x["n_tasks"]) for x in rows) / t,
            "cost": sum(f(x["mean_list_cost_usd"]) * int(x["n_tasks"]) for x in rows) / t}

res["width_depth"] = {
    "luna_none_parallel_x8": pooled_acc_cost("gpt-6-luna", "none", "parallel", "naive", "8"),
    "luna_none_repair_x8": pooled_acc_cost("gpt-6-luna", "none", "repair", "sequential_repair", "8"),
    "luna_max_x1": pooled_acc_cost("gpt-6-luna", "max", "parallel", "naive", "1"),
    "luna_max_repair_x8": pooled_acc_cost("gpt-6-luna", "max", "repair", "sequential_repair", "8"),
    "sol_x1": pooled_acc_cost("gpt-6.2-sol", "xhigh", "parallel", "naive", "1"),
}
for v in res["width_depth"].values():
    v["cost_per_solved"] = v["cost"] / v["acc"]

json.dump(res, open(OUT / "insights.json", "w"), indent=1)

# ---------- figures ----------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def finish(ax, title, ylabel, path):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    plt.tight_layout()
    plt.savefig(OUT / path, dpi=200)
    plt.close()


def grouped(ax, cats, series, colors, width=0.38):
    for i, ((name, vals), c) in enumerate(zip(series, colors)):
        xs = [k + (i - (len(series) - 1) / 2) * width for k in range(len(cats))]
        bars = ax.bar(xs, vals, width, color=c, edgecolor="white", linewidth=2, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(cats)), cats)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=len(series), fontsize=9)


# Fig 1: where test-time compute wins and loses (per benchmark)
cats = [NAMES[b] for b in ["bigcodebench_hard", "scicode_verified", "evalplus", "contestforge_2026", "livecodebench"]]
order = ["bigcodebench_hard", "scicode_verified", "evalplus", "contestforge_2026", "livecodebench"]
luna = [100 * f(row(b, "gpt-6-luna", "max", "repair", "sequential_repair", "8")["selected_acc"]) for b in order]
sol = [100 * f(row(b, "gpt-6.2-sol", "xhigh")["selected_acc"]) for b in order]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
grouped(ax, cats, [("Luna@max + self-repair (N=8)", luna), ("Sol, 1 attempt", sol)], [TEAL, AMBER])
ax.set_ylim(0, 112)
finish(ax, "Hidden-test pass rate by benchmark", "% of tasks solved", "fig_rq1_by_benchmark.png")

# Fig 2: consensus, pooled vs. within each benchmark
bs = [b for b in SINGLE + DOCKER if by[b][L[0]] and by[b][L[1]]]
cats = ["Pooled"] + [NAMES[b] for b in bs]
spec = [100 * pooled[L[0]]] + [100 * mean(by[b][L[0]]) for b in bs]
logic = [100 * pooled[L[1]]] + [100 * mean(by[b][L[1]]) for b in bs]
fig, ax = plt.subplots(figsize=(9.5, 4.0))
grouped(ax, cats, [("Misread specification", spec), ("Incorrect logic", logic)], [RED, BLUE])
ax.axvline(0.5, color=GRID, linewidth=1.2)
ax.set_ylim(0, 112)
finish(ax, "Consensus among failing samples: pooled vs. within benchmark", "% of failing samples on one output",
       "fig_consensus_simpson.png")

# Fig 3: benchmark saturation (spread between best and worst configuration, N = 1)
order = sorted(SINGLE, key=lambda b: res["spread_n1"][b]["spread"])
vals = [100 * res["spread_n1"][b]["spread"] for b in order]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
bars = ax.bar(range(len(order)), vals, 0.55, color=TEAL, edgecolor="white", linewidth=2)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(range(len(order)), [NAMES[b] for b in order])
ax.set_ylim(0, 62)
finish(ax, "Gap between best and worst of 5 model configurations (1 attempt)", "percentage points",
       "fig_benchmark_spread.png")
print("wrote", OUT)
