"""Round 3 (Q2): think vs repair per benchmark per model. Think = parallel N=1, min -> max effort (two runs; no paired test in data).
Repair = repair turn 1 -> 8 inside one run, at min and at max effort. Task counts checked."""
from common import load, one, SMALL, SHORT, SINGLE
m = load("main_results.csv")
print(f"{'bench':18s} " + " | ".join(f"{SHORT[mo]}: think / rep@min / rep@max" for mo, _, _ in SMALL))
for sc in SINGLE + ["all"]:
    out = []
    for mo, lo, hi in SMALL:
        p0 = one(m, model_id=mo, reasoning_effort=lo, mode="parallel", selector="naive", n=1, scope=sc)
        p1 = one(m, model_id=mo, reasoning_effort=hi, mode="parallel", selector="naive", n=1, scope=sc)
        g = []
        g.append(f"{(p1.selected_acc-p0.selected_acc)*100:+5.1f}" + ("" if p0.n_tasks == p1.n_tasks else f"(t{p0.n_tasks}/{p1.n_tasks}!)"))
        for ef in (lo, hi):
            r1, r8 = one(m, model_id=mo, reasoning_effort=ef, mode="repair", n=1, scope=sc), one(m, model_id=mo, reasoning_effort=ef, mode="repair", n=8, scope=sc)
            g.append(f"{(r8.selected_acc-r1.selected_acc)*100:+5.1f}")
        out.append(f"{SHORT[mo]}: " + " / ".join(g))
    print(f"{sc:18s} " + " | ".join(out))
print("\nLFM levels (acc %): par1 none, par1 high, rep8 none, rep8 high; reasoning tokens par1 none/high")
for sc in SINGLE + ["all"]:
    a = [one(m, model_id="lfm-3-1.7b", reasoning_effort=e, mode=md, n=n, scope=sc, **({"selector": "naive"} if md == "parallel" else {})) for e, md, n in [("none", "parallel", 1), ("high", "parallel", 1), ("none", "repair", 8), ("high", "repair", 8)]]
    print(f"{sc:18s} " + "  ".join(f"{x.selected_acc*100:5.1f}(t{x.n_tasks})" for x in a) + f"  tok {a[0].mean_reasoning_tokens:.0f}/{a[1].mean_reasoning_tokens:.0f}  turns rep8 {a[2].mean_turns_used}/{a[3].mean_turns_used}")
