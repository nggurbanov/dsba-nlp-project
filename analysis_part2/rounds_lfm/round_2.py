"""Round 2 (Q4): false-pass ladder Sol -> Luna -> Ember -> LFM. Comparable configs: N=1 parallel at max effort
(one try, no selection), and repair N=8 at max effort. Per benchmark; false_pass_rate = visible pass & hidden fail (% tasks);
fp|vis = share of visible-passing picks that fail hidden."""
from common import load, one, SMALL, SHORT, SOL, SINGLE, DOCKER
m = load("main_results.csv")
for label, kw in [("N=1 parallel, max effort", dict(mode="parallel", selector="naive", n=1)),
                  ("repair N=8, max effort", dict(mode="repair", n=8))]:
    print(f"\n== {label}: false pass % of tasks / fp|vis % / acc % ==")
    for sc in SINGLE + DOCKER + ["all"]:
        s = one(m, model_id=SOL, scope=sc)
        out = [f"Sol {s.false_pass_rate*100:4.1f}/{s.false_pass_given_vis_pass*100:4.1f}/{s.selected_acc*100:4.1f}"]
        for mo, lo, hi in SMALL:
            r = one(m, model_id=mo, reasoning_effort=hi, scope=sc, **kw)
            out.append(f"{SHORT[mo]} " + (f"{r.false_pass_rate*100:4.1f}/{r.false_pass_given_vis_pass*100:4.1f}/{r.selected_acc*100:4.1f} t{r.n_tasks}" if r is not None else "n/a"))
        print(f"{sc:22s} " + " | ".join(out))
print("\n== LFM none vs high, N=1, fp|vis ==")
for sc in SINGLE + ["all"]:
    a, b = one(m, model_id="lfm-3-1.7b", reasoning_effort="none", mode="parallel", selector="naive", n=1, scope=sc), one(m, model_id="lfm-3-1.7b", reasoning_effort="high", mode="parallel", selector="naive", n=1, scope=sc)
    print(f"{sc:20s} none {a.false_pass_given_vis_pass*100:4.1f} (acc {a.selected_acc*100:4.1f}, t{a.n_tasks}) high {b.false_pass_given_vis_pass*100:4.1f} (acc {b.selected_acc*100:4.1f}, t{b.n_tasks})")
