"""Round 9 (red-team Finding 3): were smart selectors really run on Docker? And does the MaxxBench Oracle-vs-Selected gap hold?
Compare every smart-selector row with its naive twin (same model, effort, scope, N) column by column."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
DOCK = ["maxxbench", "terminal_bench_3", "terminal_bench_science", "tier_3", "tier_4"]
key = ["model_id", "reasoning_effort", "scope", "n"]
cols = ["selected_acc", "false_pass_rate", "vis_pass_rate", "mean_list_cost_usd", "mean_verifier_cost_usd", "mean_latency_s", "mean_completion_tokens", "n_tasks"]
p = m[m["mode"] == "parallel"]
naive = p[p.selector == "naive"].set_index(key)[cols]
smart = p[p.selector != "naive"].join(naive, on=key, rsuffix="_nv")


def summary(df, label):
    same = {c: int(((df[c] - df[c + "_nv"]).abs() < 1e-9).sum()) for c in cols}
    print(f"{label}: rows={len(df)}  identical-to-naive counts: " + ", ".join(f"{c}={v}" for c, v in same.items()))
    print(f"   verifier cost: mean {df.mean_verifier_cost_usd.mean():.5f}, share of rows with verifier cost 0: {(df.mean_verifier_cost_usd == 0).mean()*100:.0f}%")


summary(smart[smart.scope.isin(DOCK)], "DOCKER smart rows")
summary(smart[~smart.scope.isin(DOCK) & (smart.n > 1)], "SINGLE-TURN smart rows (N>1)")
summary(smart[~smart.scope.isin(DOCK) & (smart.n == 1)], "SINGLE-TURN smart rows (N=1)")

d = smart[smart.scope.isin(DOCK)]
print("\nDocker smart rows, sample (selector, scope, N, acc vs naive, verifier $):")
print(d[["model_id", "reasoning_effort", "selector", "scope", "n", "selected_acc", "selected_acc_nv", "mean_verifier_cost_usd", "mean_list_cost_usd", "mean_list_cost_usd_nv"]].head(12).to_string(index=False))

print("\nNaive Docker rows at N>1: is the naive pick ever better than N=1 (selection doing anything)?")
nd = p[(p.selector == "naive") & p.scope.isin(["maxxbench", "terminal_bench_3", "terminal_bench_science"])]
for (mo, ef, sc), g in nd.groupby(["model_id", "reasoning_effort", "scope"]):
    g = g.sort_values("n")
    print(f"{mo[:10]}@{ef:4s} {sc:22s} N={g.n.tolist()} tasks={g.n_tasks.tolist()} oracle={(g.oracle_acc*100).round(1).tolist()} "
          f"selected={(g.selected_acc*100).round(1).tolist()} expected-random-pick-proxy(mean vis-pass)={(g.vis_pass_rate*100).round(1).tolist()}")
