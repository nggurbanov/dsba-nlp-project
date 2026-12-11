"""Round 4: parallel width N = 1 -> 2 -> 4 -> 8 per tier (oracle, selected, false pass, cost, latency),
and wall-clock latency of parallel vs repair. Like-with-like: a series is printed only if n_tasks is constant across N."""
from common import load, pick

m = load("main_results.csv")
par = pick(m, mode="parallel", selector="naive")
cfgs = [("gpt-6-luna", "none"), ("gpt-6-luna", "max"), ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]
scopes = ["tier_0", "tier_1", "tier_2", "tier_3", "tier_4", "contestforge_2026", "bigcodebench_hard"]
for mo, ef in cfgs:
    print(f"\n== {mo} @ {ef}, parallel naive ==")
    for sc in scopes:
        d = pick(par, model_id=mo, reasoning_effort=ef, scope=sc).sort_values("n")
        if d.empty:
            continue
        if d.n_tasks.nunique() != 1:
            print(f"{sc:18s} SKIP mixed task sets {d.n_tasks.tolist()} N={d.n.tolist()}")
            continue
        f = lambda c: (d[c] * 100).round(1).tolist()
        print(f"{sc:18s} n={d.n_tasks.iloc[0]:3d} N={d.n.tolist()} oracle={f('oracle_acc')} selected={f('selected_acc')} "
              f"gap={f('selection_gap')} fp={f('false_pass_rate')} cost$={d.mean_list_cost_usd.round(4).tolist()} lat_s={d.mean_latency_s.round(0).tolist()}")

print("\n== Wall-clock: repair vs parallel at equal N (repair_vs_parallel.csv) ==")
r = load("repair_vs_parallel.csv")
for _, x in r.iterrows():
    print(f"{x.model_id:20s} {x.reasoning_effort:4s} N={x.budget_n}: latency parallel {x.parallel_latency_s:6.1f}s repair {x.repair_latency_s:6.1f}s "
          f"(x{x.repair_latency_s/x.parallel_latency_s:.2f}) | cost x{x.parallel_cost_usd/x.repair_cost_usd:.1f} cheaper repair | turns {x.repair_mean_turns}")
