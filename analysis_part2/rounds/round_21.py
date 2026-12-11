"""Round 21 (Part B f): does the headline parity rest on one benchmark? Per-benchmark paired diffs of Luna@max repair N=8 vs Sol,
task-weighted with and without each benchmark (leave-one-benchmark-out). No CI is available for subsets; the point estimate only."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
for mo, ef, n in [("gpt-6-luna", "max", 8), ("muse-ember-1.1-free", "max", 4), ("muse-ember-1.1-free", "max", 8)]:
    d = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == "repair") & (m.n == n) & (m.scope.isin(B))].set_index("scope")
    d = d.loc[B]
    w = d.n_paired_vs_sol
    full = (d.diff_vs_sol * w).sum() / w.sum() * 100
    print(f"\n== {mo} @ {ef} repair N={n}: per-benchmark diff vs Sol (pp) ==")
    for b in B:
        r = d.loc[b]
        print(f"  {b:20s} tasks {r.n_paired_vs_sol:3d}  diff {r.diff_vs_sol*100:+6.1f} [{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] p={r.p_value_vs_sol:.3f}")
    print(f"  task-weighted all 5: {full:+.1f}")
    for b in B:
        k = [x for x in B if x != b]
        print(f"  without {b:20s}: {(d.loc[k].diff_vs_sol * w.loc[k]).sum() / w.loc[k].sum() * 100:+.1f}")
sol = m[(m.model_id == "gpt-6.2-sol") & (m.scope.isin(B))].set_index("scope").selected_acc * 100
print("\nSol accuracy per benchmark:", sol.round(1).to_dict())
