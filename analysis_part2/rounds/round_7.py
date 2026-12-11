"""Round 7 (red-team Finding 1): thinking vs repair per benchmark, with BOTH baselines shown explicitly.
Thinking gain: parallel N=1, effort min -> max (parallel run). Repair gain: repair turn 1 -> 8 (repair run).
Also: cross-baseline view (repair@max turn 8 vs parallel@none N=1), Ember replication, N=8 check, and CI overlap."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]


def get(model, effort, mode, sel, n, scope):
    d = m[(m.model_id == model) & (m.reasoning_effort == effort) & (m["mode"] == mode) & (m.selector == sel) & (m.n == n) & (m.scope == scope)]
    assert len(d) == 1, (model, effort, mode, sel, n, scope, len(d))
    return d.iloc[0]


for model, lo, hi in [("gpt-6-luna", "none", "max"), ("muse-ember-1.1-free", "low", "max")]:
    print(f"\n== {model} ==")
    print(f"{'bench':18s} | par@{lo} N1 | par@{hi} N1 | THINK | rep@{lo} T1 -> T8 (REPAIR@{lo}) | rep@{hi} T1 -> T8 (REPAIR@{hi}) | n_tasks par/rep")
    for b in B:
        p0, p1 = get(model, lo, "parallel", "naive", 1, b), get(model, hi, "parallel", "naive", 1, b)
        r01, r08 = get(model, lo, "repair", "sequential_repair", 1, b), get(model, lo, "repair", "sequential_repair", 8, b)
        r11, r18 = get(model, hi, "repair", "sequential_repair", 1, b), get(model, hi, "repair", "sequential_repair", 8, b)
        think = (p1.selected_acc - p0.selected_acc) * 100
        # CI overlap test for think: are max-effort CI and min-effort CI disjoint?
        disjoint = p1.selected_ci_low > p0.selected_ci_high or p1.selected_ci_high < p0.selected_ci_low
        print(f"{b:18s} | {p0.selected_acc*100:5.1f} [{p0.selected_ci_low*100:4.1f},{p0.selected_ci_high*100:4.1f}] | {p1.selected_acc*100:5.1f} [{p1.selected_ci_low*100:4.1f},{p1.selected_ci_high*100:4.1f}] "
              f"| {think:+5.1f}{' CI-disjoint' if disjoint else ''} | {r01.selected_acc*100:5.1f} -> {r08.selected_acc*100:5.1f} ({(r08.selected_acc-r01.selected_acc)*100:+5.1f}) "
              f"| {r11.selected_acc*100:5.1f} -> {r18.selected_acc*100:5.1f} ({(r18.selected_acc-r11.selected_acc)*100:+5.1f}) "
              f"| {p0.n_tasks}/{p1.n_tasks} {r01.n_tasks}/{r11.n_tasks}")
    print("cross-baseline (all from parallel@min N=1): think-only, repair@min T8, repair@max T8")
    for b in B:
        p0 = get(model, lo, "parallel", "naive", 1, b)
        p1 = get(model, hi, "parallel", "naive", 1, b)
        r08 = get(model, lo, "repair", "sequential_repair", 8, b)
        r18 = get(model, hi, "repair", "sequential_repair", 8, b)
        print(f"  {b:18s} think {(p1.selected_acc-p0.selected_acc)*100:+5.1f}  repair@{lo} {(r08.selected_acc-p0.selected_acc)*100:+5.1f}  think+repair {(r18.selected_acc-p0.selected_acc)*100:+5.1f}")

print("\n== Does thinking help BigCodeBench at N=8 (parallel, naive)? ==")
for model, lo, hi in [("gpt-6-luna", "none", "max"), ("muse-ember-1.1-free", "low", "max")]:
    for n in [8, 4]:
        try:
            a, c = get(model, lo, "parallel", "naive", n, "bigcodebench_hard"), get(model, hi, "parallel", "naive", n, "bigcodebench_hard")
            print(f"{model} N={n}: {lo} sel {a.selected_acc*100:.1f}/oracle {a.oracle_acc*100:.1f}  {hi} sel {c.selected_acc*100:.1f}/oracle {c.oracle_acc*100:.1f}  tasks {a.n_tasks}/{c.n_tasks}")
            break
        except AssertionError:
            continue
