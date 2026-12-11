"""Round 2: hybrid escalation (small model k tries; if zero pass visible tests, call Sol once).
Does trying the small model more times make the hybrid better or worse? Like-with-like: compare k only within equal n_tasks."""
from common import load, pick

h = load("hybrid_escalation.csv")
m = load("main_results.csv")
for (mo, ef, mode), g in h.groupby(["model_id", "reasoning_effort", "mode"]):
    print(f"\n== {mo} @ {ef} ({mode}) ==")
    for _, r in g.sort_values("k_small").iterrows():
        small = pick(m, scope="all", model_id=mo, reasoning_effort=ef, mode=mode, selector="naive", n=r.k_small)
        small = small[small.n_tasks == r.n_tasks]
        s = small.selected_acc.iloc[0] if len(small) else float("nan")
        lift = r.accuracy - s
        rescue = lift / r.escalation_rate if r.escalation_rate else float("nan")  # net share of escalated tasks Sol fixes
        print(f"k={r.k_small} n_tasks={r.n_tasks} hybrid={r.accuracy*100:.1f} small_only={s*100:.1f} lift={lift*100:+.1f}pp "
              f"escalated={r.escalation_rate*100:.1f}% rescue/escalation={rescue*100:.0f}% "
              f"cost={r.mean_list_cost_usd:.4f} ({r.pct_of_sol_cost:.0f}% of Sol) acc={r.pct_of_sol_accuracy:.1f}% of Sol "
              f"diff_vs_sol={r.diff_vs_sol*100:+.1f} p={r.p_value_vs_sol}")

print("\n== Like-with-like k trend (only rows sharing n_tasks with k=1) ==")
for (mo, ef, mode), g in h.groupby(["model_id", "reasoning_effort", "mode"]):
    g = g.sort_values("k_small")
    base = g.iloc[0]
    same = g[g.n_tasks == base.n_tasks]
    if len(same) < 2:
        continue
    last = same.iloc[-1]
    print(f"{mo}@{ef} {mode} [{base.n_tasks} tasks] k=1->{last.k_small}: acc {base.accuracy*100:.1f}->{last.accuracy*100:.1f} "
          f"({(last.accuracy-base.accuracy)*100:+.1f}), escalation {base.escalation_rate*100:.1f}->{last.escalation_rate*100:.1f}, "
          f"cost ${base.mean_list_cost_usd:.4f}->${last.mean_list_cost_usd:.4f}")

# Zero-visible-pass vs false pass: does more width turn 'honest zero' into 'fake pass'?
print("\n== Small-only, same 393 tasks: zero-visible-pass rate vs false pass across N ==")
for mo, ef in [("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low")]:
    d = pick(m, scope="all", model_id=mo, reasoning_effort=ef, mode="parallel", selector="naive")
    d = d[d.n_tasks == 393].sort_values("n")
    for _, r in d.iterrows():
        print(f"{mo}@{ef} N={r.n}: zero_vis_pass={r.zero_vis_pass_rate*100:.1f} false_pass={r.false_pass_rate*100:.1f} acc={r.selected_acc*100:.1f}")
