"""Round 14 (Part B a): per tier, which small-model configs are at parity with Sol (paired diff CI includes 0),
which beat it, which lose? Uses main_results' paired columns (diff_vs_sol, CI, p) computed on n_paired_vs_sol tasks."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
m = m[m.model_id != "gpt-6.2-sol"]
naive_or_rep = m[m.selector.isin(["naive", "sequential_repair"])]
for tier in ["tier_0", "tier_1", "tier_2", "tier_3", "tier_4", "all"]:
    d = naive_or_rep[naive_or_rep.scope == tier].copy()
    d["verdict"] = d.apply(lambda r: "BEATS" if r.diff_vs_sol_ci_low > 0 else ("LOSES" if r.diff_vs_sol_ci_high < 0 else "parity"), axis=1)
    print(f"\n== {tier}: counts {d.verdict.value_counts().to_dict()} ==")
    best = d.sort_values("diff_vs_sol", ascending=False).head(4)
    for _, r in best.iterrows():
        print(f"  top: {r.model_id[:10]}@{r.reasoning_effort:4s} {r['mode']:8s} N={r.n} tasks={r.n_tasks} paired={r.n_paired_vs_sol} acc {r.selected_acc*100:.1f} "
              f"diff {r.diff_vs_sol*100:+.1f} [{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] p={r.p_value_vs_sol:.3f} {r.verdict} ${r.mean_list_cost_usd:.4f}")
    # cheapest config at parity or better
    ok = d[d.verdict != "LOSES"].sort_values("mean_list_cost_usd")
    if len(ok):
        r = ok.iloc[0]
        print(f"  cheapest non-losing: {r.model_id[:10]}@{r.reasoning_effort} {r['mode']} N={r.n} acc {r.selected_acc*100:.1f} diff {r.diff_vs_sol*100:+.1f} "
              f"[{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] ${r.mean_list_cost_usd:.4f}")
    else:
        print("  no config reaches parity")

print("\n== Benchmark level, best config vs Sol ==")
for b in ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified", "maxxbench", "terminal_bench_3", "terminal_bench_science"]:
    d = naive_or_rep[naive_or_rep.scope == b]
    r = d.sort_values("diff_vs_sol", ascending=False).iloc[0]
    nonlose = (d.diff_vs_sol_ci_high >= 0).sum()
    print(f"{b:22s} best {r.model_id[:10]}@{r.reasoning_effort} {r['mode']} N={r.n}: diff {r.diff_vs_sol*100:+.1f} [{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] p={r.p_value_vs_sol:.3f} | non-losing configs {nonlose}/{len(d)}")
