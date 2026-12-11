"""Round 5: who should judge? Smart selectors by benchmark (incl. Docker), self-verifier vs fixed Luna verifier.
Gain = selector - naive on the SAME row key (model, effort, scope, N); rows with differing n_tasks are skipped."""
from common import load, pick
import pandas as pd

m = load("main_results.csv")
p = pick(m, mode="parallel")
key = ["model_id", "reasoning_effort", "scope", "n"]
naive = pick(p, selector="naive").set_index(key)
sm = p[p.selector.isin(["codet_self", "codet_luna", "cluster_self", "cluster_luna", "rerank_self", "rerank_luna"])].copy()
sm = sm.join(naive[["selected_acc", "oracle_acc", "n_tasks", "mean_list_cost_usd"]], on=key, rsuffix="_naive")
sm = sm[sm.n_tasks == sm.n_tasks_naive]
sm["gain_pp"] = (sm.selected_acc - sm.selected_acc_naive) * 100
sm["gap_closed_pct"] = 100 * (sm.selected_acc - sm.selected_acc_naive) / (sm.oracle_acc_naive - sm.selected_acc_naive)
sm["family"] = sm.selector.str.split("_").str[0]
sm["judge"] = sm.selector.str.split("_").str[1]

top = sm[sm.n == sm.groupby(["model_id", "reasoning_effort", "scope"]).n.transform("max")]
print("== Best smart selector per (model, effort, benchmark) at the largest N; gain over naive and share of Oracle gap closed ==")
b = top[top.scope_type == "benchmark"]
best = b.loc[b.groupby(["model_id", "reasoning_effort", "scope"]).gain_pp.idxmax()]
print(best[["model_id", "reasoning_effort", "scope", "n", "n_tasks", "selector", "gain_pp", "gap_closed_pct"]].round(1).to_string(index=False))

print("\n== Mean gain by family x judge at largest N, single-turn benchmarks vs docker benchmarks ==")
b = b.assign(kind=b.scope.isin(["maxxbench", "terminal_bench_3", "terminal_bench_science"]).map({True: "docker", False: "single"}))
print(b.groupby(["kind", "family", "judge"]).gain_pp.agg(["mean", "min", "max", "count"]).round(1).to_string())

print("\n== Self vs Luna judge, paired by (model, effort, scope, N, family), overall scope ==")
o = sm[sm.scope == "all"].pivot_table(index=["model_id", "reasoning_effort", "n", "family"], columns="judge", values="gain_pp")
o["luna_minus_self"] = o.luna - o.self
print(o.round(2).to_string())

print("\n== Selector cost: extra $ per task vs naive, overall scope, largest N ==")
t = top[top.scope == "all"].assign(extra=lambda d: d.mean_list_cost_usd - d.mean_list_cost_usd_naive)
print(t[["model_id", "reasoning_effort", "n", "selector", "gain_pp", "mean_list_cost_usd_naive", "extra", "mean_verifier_cost_usd"]].round(4).to_string(index=False))
