"""Round 5 (Q6): cascade small@k -> Sol, per model. Compare only within one task set. Lift = hybrid - small-only (same k, same tasks)."""
from common import load, pick, SHORT
h, m = load("hybrid_escalation.csv"), load("main_results.csv")
for _, x in h.sort_values(["model_id", "reasoning_effort", "mode", "k_small"]).iterrows():
    s = pick(m, scope="all", model_id=x.model_id, reasoning_effort=x.reasoning_effort, mode=x["mode"], selector="naive", n=x.k_small)
    s = s[s.n_tasks == x.n_tasks]
    so = s.selected_acc.iloc[0] if len(s) else float("nan")
    fp = s.false_pass_rate.iloc[0] if len(s) else float("nan")
    print(f"{SHORT[x.model_id]:5s} {x.reasoning_effort:4s} {x['mode']:9s} k={x.k_small} t{x.n_tasks}: hybrid {x.accuracy*100:5.1f} small {so*100:5.1f} lift {(x.accuracy-so)*100:+5.1f} "
          f"esc {x.escalation_rate*100:4.1f}% fp(small) {fp*100:4.1f} %SolAcc {x.pct_of_sol_accuracy:.1f} %SolCost {x.pct_of_sol_cost:.0f} diff {x.diff_vs_sol*100:+.1f} p={x.p_value_vs_sol}")
