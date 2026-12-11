"""Round 11 (red-team Finding 4): hybrid escalation. (1) k-trend only within one task set; (2) hybrid vs self-repair
for the SAME model on the SAME task count; (3) decompose hybrid lift = escalation rate x net Sol rescue."""
import pandas as pd
from common import EVAL

h = pd.read_csv(EVAL / "hybrid_escalation.csv")
rvp = pd.read_csv(EVAL / "repair_vs_parallel.csv")
m = pd.read_csv(EVAL / "main_results.csv")

print("== k-trend inside one task set ==")
for (mo, ef, mode, nt), g in h.groupby(["model_id", "reasoning_effort", "mode", "n_tasks"]):
    if len(g) < 2:
        continue
    g = g.sort_values("k_small")
    print(f"{mo[:10]}@{ef:4s} {mode:10s} tasks={nt}: k={g.k_small.tolist()} acc={(g.accuracy*100).round(1).tolist()} "
          f"esc={(g.escalation_rate*100).round(1).tolist()} cost$={g.mean_list_cost_usd.round(4).tolist()}")

print("\n== Same model, same task count: hybrid (any k) vs self-repair N=8 (or largest) ==")
for _, x in h.iterrows():
    r = rvp[(rvp.model_id == x.model_id) & (rvp.reasoning_effort == x.reasoning_effort) & (rvp.n_tasks == x.n_tasks)]
    if r.empty:
        continue
    r = r.sort_values("budget_n").iloc[-1]
    print(f"{x.model_id[:10]}@{x.reasoning_effort:4s} {x['mode']:10s} k={x.k_small} tasks={x.n_tasks}: hybrid {x.accuracy*100:.1f} @ ${x.mean_list_cost_usd:.4f} "
          f"| repair N={r.budget_n} {r.repair_acc*100:.1f} @ ${r.repair_cost_usd:.4f} | Sol on same tasks {x.sol_matched_acc*100:.1f} @ ${x.sol_matched_cost_usd:.4f}")

print("\n== Is the 'cost of Sol' in hybrid consistent? hybrid cost - small-only cost vs escalation x Sol cost ==")
for _, x in h.iterrows():
    s = m[(m.scope == "all") & (m.model_id == x.model_id) & (m.reasoning_effort == x.reasoning_effort) & (m["mode"] == x["mode"])
          & (m.selector == "naive") & (m.n == x.k_small) & (m.n_tasks == x.n_tasks)]
    if s.empty:
        continue
    s = s.iloc[0]
    print(f"{x.model_id[:10]}@{x.reasoning_effort:4s} {x['mode']:10s} k={x.k_small}: hybrid-small ${x.mean_list_cost_usd - s.mean_list_cost_usd:.4f} "
          f"vs esc*Sol ${x.escalation_rate * x.sol_matched_cost_usd:.4f}")
