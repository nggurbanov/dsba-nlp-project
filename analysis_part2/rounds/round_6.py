"""Round 6: does mixing two small models (4 tries each) beat the better model alone at the same budget (8 tries)?
Like-with-like: the ensemble row is compared only with single-model rows on the same n_tasks."""
from common import load, pick

m = load("main_results.csv")
e = load("multimodel_ensemble.csv")
par = pick(m, mode="parallel", scope="all")
for _, r in e.iterrows():
    print(f"\n== Ensemble {r.ensemble_id} @ {r.effort_bucket}, {r.tries_per_model}+{r.tries_per_model}={r.total_n} tries, {r.selector}, {r.n_tasks} tasks ==")
    print(f"ENSEMBLE: selected {r.selected_acc*100:.1f} [{r.selected_ci_low*100:.1f}, {r.selected_ci_high*100:.1f}] oracle {r.oracle_acc*100:.1f} gap {r.selection_gap*100:.1f} "
          f"fp {r.false_pass_rate*100:.1f} cost ${r.mean_list_cost_usd:.4f} vs Sol {r.diff_vs_sol*100:+.1f} p={r.p_value_vs_sol}")
    singles = par[(par.effort_bucket == r.effort_bucket) & (par.selector == r.selector) & (par.n_tasks == r.n_tasks)]
    for _, s in singles.sort_values(["model_id", "n"]).iterrows():
        print(f"  single {s.model_id:20s} @{s.reasoning_effort:4s} N={s.n}: selected {s.selected_acc*100:.1f} oracle {s.oracle_acc*100:.1f} "
              f"gap {s.selection_gap*100:.1f} fp {s.false_pass_rate*100:.1f} cost ${s.mean_list_cost_usd:.4f}")
    if singles.empty:
        print("  no single-model row on the same task count -> no like-with-like comparison")
