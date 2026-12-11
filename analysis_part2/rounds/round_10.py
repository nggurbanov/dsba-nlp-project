"""Round 10 (red-team Finding 6): run-to-run noise. Repair turn 1 and parallel N=1 are the same recipe
(one try, no feedback) from two separate runs. Their difference on every scope estimates run noise by task-set size."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
key = ["model_id", "reasoning_effort", "scope"]
p = m[(m["mode"] == "parallel") & (m.selector == "naive") & (m.n == 1)].set_index(key)
r = m[(m["mode"] == "repair") & (m.n == 1)].set_index(key)
j = r[["selected_acc", "n_tasks", "scope_type"]].join(p[["selected_acc", "n_tasks"]], rsuffix="_p", how="inner")
j = j[j.n_tasks == j.n_tasks_p]
j["diff_pp"] = (j.selected_acc - j.selected_acc_p) * 100
# binomial SD of one run's accuracy, and of a difference of two independent runs, as a yardstick
j["sd_diff_indep"] = (2 * j.selected_acc_p * (1 - j.selected_acc_p) / j.n_tasks) ** 0.5 * 100
print(j.reset_index()[["model_id", "reasoning_effort", "scope", "n_tasks", "selected_acc_p", "selected_acc", "diff_pp", "sd_diff_indep"]]
      .assign(selected_acc_p=lambda d: (d.selected_acc_p * 100).round(1), selected_acc=lambda d: (d.selected_acc * 100).round(1))
      .round(1).to_string(index=False))
print("\nSummary |diff| by scope type:")
print(j.groupby("scope_type").diff_pp.apply(lambda s: pd.Series({"mean_abs": s.abs().mean(), "max_abs": s.abs().max(), "mean_signed": s.mean(), "n": len(s)})).unstack().round(2))
print("\nShare of pairs with |diff| larger than 2 x independent-run SD:", round(((j.diff_pp.abs() > 2 * j.sd_diff_indep)).mean() * 100), "%")
print("Signed mean over 4 pooled ('all') pairs:", round(j.xs("all", level="scope").diff_pp.mean(), 2))
