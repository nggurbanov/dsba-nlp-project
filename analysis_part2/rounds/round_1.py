"""Round 1: self-repair turn-by-turn curve. Where does each extra turn help, and what does it buy?
Like-with-like: every row for one (model, effort, scope) has the same n_tasks across N (checked by assert)."""
from common import load, pick
import pandas as pd

m = load("main_results.csv")
rep = pick(m, mode="repair", selector="sequential_repair")
cfgs = [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]
scopes = ["all", "tier_0", "tier_1", "tier_2", "evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
cols = ["n", "n_tasks", "selected_acc", "vis_pass_rate", "false_pass_rate", "mean_turns_used", "mean_list_cost_usd"]

print("== Turn curve (acc %, vis-pass %, false-pass %, mean turns) ==")
for mo, ef in cfgs:
    for sc in scopes:
        d = pick(rep, model_id=mo, reasoning_effort=ef, scope=sc).sort_values("n")[cols]
        if d.empty:
            continue
        assert d.n_tasks.nunique() == 1, (mo, ef, sc, d.n_tasks.tolist())
        acc = (d.selected_acc * 100).round(1).tolist()
        gains = [round(b - a, 1) for a, b in zip(acc, acc[1:])]
        # "stop precision": of tasks newly passing visible tests at this step, share that are really correct
        dv = d.vis_pass_rate.diff().iloc[1:]
        da = d.selected_acc.diff().iloc[1:]
        prec = [round(a / v * 100) if v > 0.004 else None for a, v in zip(da, dv)]
        print(f"{mo:20s} {ef:4s} {sc:18s} n={d.n_tasks.iloc[0]:3d} acc={acc} gain/step={gains} "
              f"fp={(d.false_pass_rate*100).round(1).tolist()} turns={d.mean_turns_used.round(2).tolist()} stop_precision%={prec}")

print("\n== Share of total repair gain (turn1 -> turn8) earned by turn 2, by scope='all' ==")
for mo, ef in cfgs:
    d = pick(rep, model_id=mo, reasoning_effort=ef, scope="all").set_index("n").selected_acc
    tot = d[8] - d[1]
    print(f"{mo} {ef}: total +{tot*100:.1f} pp; by T=2 {100*(d[2]-d[1])/tot:.0f}%, by T=4 {100*(d[4]-d[1])/tot:.0f}%")

print("\n== Tier-2 share of all late gain (T=2 -> T=8), task-weighted ==")
for mo, ef in cfgs:
    g = {}
    for sc in ["tier_0", "tier_1", "tier_2"]:
        d = pick(rep, model_id=mo, reasoning_effort=ef, scope=sc).set_index("n")
        g[sc] = (d.selected_acc[8] - d.selected_acc[2]) * d.n_tasks.iloc[0]  # extra solved tasks
    tot = sum(g.values())
    print(f"{mo} {ef}: extra solved tasks T2->T8 = {tot:.1f}; tier_2 share = {100*g['tier_2']/tot:.0f}%" if tot > 0 else f"{mo} {ef}: no late gain")

print("\n== Noise floor: repair N=1 vs parallel N=1 are the same recipe (1 try, no feedback) ==")
rvp = load("repair_vs_parallel.csv")
for _, r in rvp[rvp.budget_n == 1].iterrows():
    print(f"{r.model_id} {r.reasoning_effort}: parallel {r.parallel_acc*100:.1f} vs repair {r.repair_acc*100:.1f} "
          f"diff {r.diff_repair_minus_parallel*100:+.1f} pp, CI [{r.diff_ci_low*100:.1f}, {r.diff_ci_high*100:.1f}], p={r.p_value:.2f}")
