"""Round 4 (Q3): repair vs parallel at equal N, all three models (repair_vs_parallel.csv, paired, 379-393 tasks)."""
from common import load, SHORT
r = load("repair_vs_parallel.csv")
for _, x in r.iterrows():
    print(f"{SHORT[x.model_id]:5s} {x.reasoning_effort:4s} N={x.budget_n} t{x.n_tasks}: par {x.parallel_acc*100:5.1f} rep {x.repair_acc*100:5.1f} "
          f"diff {x.diff_repair_minus_parallel*100:+5.2f} [{x.diff_ci_low*100:+.2f},{x.diff_ci_high*100:+.2f}] p={x.p_value:.3f} "
          f"cost par/rep x{x.parallel_cost_usd/x.repair_cost_usd:.1f} turns {x.repair_mean_turns} fp par {x.parallel_false_pass*100:.1f} rep {x.repair_false_pass*100:.1f}")
