"""Round 19 (Part B f): Simpson check on 'repair beats parallel at equal N' (report §4.2). Per benchmark, repair N vs parallel N
(naive) for the same model/effort, only where n_tasks match. Does repair win on most benchmarks, or only on one?"""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
wins = []
for mo, ef in [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]:
    print(f"\n== {mo} @ {ef}: repair - parallel (pp) at N=2/4/8, per benchmark; cost ratio parallel/repair at largest N ==")
    for b in B:
        out = []
        for n in [2, 4, 8]:
            r = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == "repair") & (m.n == n) & (m.scope == b)]
            p = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == "parallel") & (m.selector == "naive") & (m.n == n) & (m.scope == b)]
            if len(r) and len(p) and r.n_tasks.iloc[0] == p.n_tasks.iloc[0]:
                d = (r.selected_acc.iloc[0] - p.selected_acc.iloc[0]) * 100
                out.append(f"N{n} {d:+5.1f}")
                wins.append((mo, ef, b, n, d, p.mean_list_cost_usd.iloc[0] / r.mean_list_cost_usd.iloc[0]))
            else:
                out.append(f"N{n}   n/a")
        print(f"  {b:20s} " + "  ".join(out))
w = pd.DataFrame(wins, columns=["model", "effort", "bench", "n", "diff", "cost_ratio"])
print("\n== At the largest available N per (model, effort, bench) ==")
top = w.loc[w.groupby(["model", "effort", "bench"]).n.idxmax()]
print(top.pivot_table(index="bench", columns=["model", "effort"], values="diff").round(1).to_string())
print("\nrepair > parallel by > +2 pp:", (top["diff"] > 2).sum(), "| within ±2:", (top["diff"].abs() <= 2).sum(), "| parallel better by >2:", (top["diff"] < -2).sum(), "of", len(top))
print("repair cheaper in", (top.cost_ratio > 1).sum(), "of", len(top), "; cost ratio range", round(top.cost_ratio.min(), 1), "-", round(top.cost_ratio.max(), 1))
