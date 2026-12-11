"""Round 15 (Part B b): cost per solved task and the accuracy-vs-$ Pareto front per benchmark.
Only rows on the full task set of each benchmark (n_tasks == max for that benchmark) are compared, so no task-set mixing.
Pareto-best = no other config is at least as accurate AND at least as cheap (one strictly)."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified", "maxxbench", "terminal_bench_3", "terminal_bench_science", "all"]
summary = []
for b in B:
    d = m[(m.scope == b) & (m["mode"] != "prompt_div")].copy()
    full = d.n_tasks.max()
    d = d[d.n_tasks == full]
    d["cfg"] = d.model_id.str[:10] + "@" + d.reasoning_effort + " " + d["mode"].str[:3] + "/" + d.selector.str.replace("sequential_repair", "rep") + " N" + d.n.astype(str)
    d["usd_per_solved"] = d.mean_list_cost_usd / d.selected_acc.where(d.selected_acc > 0)
    acc, c = d.selected_acc.values, d.mean_list_cost_usd.values
    d["pareto"] = [not any((acc[j] >= acc[i]) and (c[j] <= c[i]) and ((acc[j] > acc[i]) or (c[j] < c[i])) for j in range(len(d))) for i in range(len(d))]
    f = d[d.pareto].sort_values("mean_list_cost_usd")
    sol = d[d.model_id == "gpt-6.2-sol"]
    print(f"\n== {b} ({full} tasks, {len(d)} configs) — Pareto front, cheap -> accurate ==")
    for _, r in f.iterrows():
        print(f"  {r.cfg:40s} acc {r.selected_acc*100:5.1f}  ${r.mean_list_cost_usd:.5f}/task  ${r.usd_per_solved:.5f}/solved")
    if len(sol):
        s = sol.iloc[0]
        print(f"  [Sol] acc {s.selected_acc*100:.1f} ${s.mean_list_cost_usd:.5f}/task ${s.usd_per_solved:.5f}/solved  on front: {bool(s.pareto)}")
        cheaper_as_good = d[(d.selected_acc >= s.selected_acc) & (d.model_id != "gpt-6.2-sol")]
        if len(cheaper_as_good):
            x = cheaper_as_good.sort_values("mean_list_cost_usd").iloc[0]
            print(f"  cheapest small config >= Sol accuracy: {x.cfg} acc {x.selected_acc*100:.1f} ${x.mean_list_cost_usd:.5f} -> {s.mean_list_cost_usd/x.mean_list_cost_usd:.0f}x cheaper")
        else:
            print("  no small config reaches Sol's accuracy (point estimate)")
    best = d.dropna(subset=["usd_per_solved"]).sort_values("usd_per_solved").iloc[0]
    summary.append((b, full, len(f), d[d.pareto]["mode"].value_counts().to_dict(), best.cfg, best.usd_per_solved))
print("\n== Summary: front size, modes on front, cheapest $/solved config ==")
for row in summary:
    print(row)
