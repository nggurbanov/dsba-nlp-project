"""Round 17 (Part B d): visible-test bandwidth (0, 1, 2, all visible tests) per benchmark, naive selector, largest N.
Where do 0 visible tests already suffice? Where do false passes explode with few tests? Same task set across bandwidths asserted."""
import pandas as pd
from common import EVAL

b = pd.read_csv(EVAL / "bandwidth_sweep.csv")
b = b[b.selector == "naive"]
order = ["0", "1", "2", "all"]
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified", "maxxbench", "terminal_bench_3", "terminal_bench_science"]
rows = []
for (mo, ef), g0 in b.groupby(["model_id", "reasoning_effort"]):
    print(f"\n== {mo} @ {ef} (naive, largest N per benchmark) ==")
    for sc in B:
        g = g0[g0.scope == sc]
        if g.empty:
            continue
        n = g.n.max()
        g = g[g.n == n].set_index("bandwidth").loc[order]
        assert g.n_tasks.nunique() == 1, (mo, ef, sc, g.n_tasks.tolist())
        acc, fpv, orc = (g.selected_acc * 100).round(1), (g.false_pass_given_vis_pass * 100).round(1), g.oracle_acc.iloc[0] * 100
        share0 = (acc["0"] - acc["0"]) if False else None
        # share of the 'all-tests' gain over 0 tests already captured with 1 test
        tot = acc["all"] - acc["0"]
        cap1 = 100 * (acc["1"] - acc["0"]) / tot if tot > 0.5 else float("nan")
        print(f"  {sc:22s} N={n} tasks={g.n_tasks.iloc[0]:3d} acc0/1/2/all={acc.tolist()}  fake|vis 0/1/2/all={fpv.tolist()}  oracle={orc:.1f}  "
              f"gain0->all={tot:+.1f}  captured_by_1_test={cap1:.0f}%")
        rows.append((mo, ef, sc, n, tot, cap1, fpv["1"], fpv["all"], acc["0"], acc["all"]))
r = pd.DataFrame(rows, columns=["model", "effort", "bench", "N", "gain_0_to_all", "pct_by_1_test", "fake_vis_1", "fake_vis_all", "acc0", "accall"])
print("\n== Per benchmark, mean over configs ==")
print(r.groupby("bench")[["gain_0_to_all", "pct_by_1_test", "fake_vis_1", "fake_vis_all", "acc0", "accall"]].mean().round(1).to_string())
