"""Round 8 (red-team Finding 2): repair turn-2 share and 'stop precision'.
Checks: (1) identity vis_pass = selected + false_pass, so precision is well defined; (2) per-benchmark turn-2 share (Simpson);
(3) compare first-step stop precision with the parallel N 1->2 step (is 'half fake' special to repair?)."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
CF = [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]

st = m[m.scope_type != "overall"].copy()
err = (st.vis_pass_rate - st.selected_acc - st.false_pass_rate).abs()
print(f"identity vis_pass = acc + false_pass: max abs error {err.max():.4f} over {len(st)} rows; rows with err>0.005: {(err>0.005).sum()}")
bad = st[err > 0.005][["scope", "model_id", "reasoning_effort", "mode", "selector", "n", "vis_pass_rate", "selected_acc", "false_pass_rate"]]
print(bad.groupby(["mode", "selector"]).size())


def series(mo, ef, mode, sel, sc):
    d = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == mode) & (m.selector == sel) & (m.scope == sc)].sort_values("n").set_index("n")
    return d


print("\n== Turn-2 share of total repair gain (T1->T8), per benchmark ==")
for mo, ef in CF:
    out = []
    for b in B + ["all"]:
        d = series(mo, ef, "repair", "sequential_repair", b)
        assert d.n_tasks.nunique() == 1
        tot = d.selected_acc[8] - d.selected_acc[1]
        out.append(f"{b[:10]}:{'n/a' if tot <= 0.005 else f'{100*(d.selected_acc[2]-d.selected_acc[1])/tot:.0f}%'}(+{tot*100:.1f})")
    print(f"{mo[:10]}@{ef}: " + "  ".join(out))

print("\n== Net precision of NEW visible passes at step 1->2: repair vs parallel (same model/effort) ==")
for mo, ef in CF:
    for b in ["all", "bigcodebench_hard", "contestforge_2026", "scicode_verified", "livecodebench"]:
        r = series(mo, ef, "repair", "sequential_repair", b)
        p = series(mo, ef, "parallel", "naive", b)
        res = []
        for name, d in [("repair", r), ("parallel", p)]:
            if 1 in d.index and 2 in d.index and d.n_tasks[1] == d.n_tasks[2]:
                dv, da = d.vis_pass_rate[2] - d.vis_pass_rate[1], d.selected_acc[2] - d.selected_acc[1]
                res.append(f"{name}: dVis {dv*100:+5.1f} dAcc {da*100:+5.1f} prec {100*da/dv:4.0f}%" if dv > 0.004 else f"{name}: dVis~0")
            else:
                res.append(f"{name}: mixed tasks")
        print(f"{mo[:10]}@{ef:4s} {b:18s} " + " | ".join(res))

# ---- Correction: acc + false_pass > vis_pass in many rows -> some selected solutions pass HIDDEN but FAIL visible tests.
m["hid_ok_vis_fail"] = m.selected_acc - (m.vis_pass_rate - m.false_pass_rate)   # hidden pass & visible fail
print("\n== check: false_pass_rate == false_pass_given_vis_pass * vis_pass_rate ? max err",
      (m.false_pass_rate - m.false_pass_given_vis_pass * m.vis_pass_rate).abs().max())
w = m.loc[m.hid_ok_vis_fail.idxmax()]
print(f"largest 'hidden OK but visible FAIL' share: {w.hid_ok_vis_fail*100:.1f}% at {w.scope} {w.model_id} {w.reasoning_effort} {w['mode']} {w.selector} N={w.n} n_tasks={w.n_tasks}")
p1 = m[(m["mode"] == "parallel") & (m.selector == "naive") & (m.n == 1) & (m.scope_type == "benchmark")]
print("hidden-OK-but-visible-FAIL share at N=1, mean over configs, by benchmark (%):")
print((p1.groupby("scope").hid_ok_vis_fail.agg(["mean", "min", "max"]) * 100).round(1).to_string())

print("\n== CORRECTED fake share of NEW visible passes, step 1->2 = d(false_pass)/d(vis_pass) ==")
for mo, ef in CF:
    for b in ["all", "bigcodebench_hard", "contestforge_2026", "scicode_verified", "livecodebench"]:
        res = []
        for name, mode, sel in [("repair", "repair", "sequential_repair"), ("parallel", "parallel", "naive")]:
            d = series(mo, ef, mode, sel, b)
            if 1 in d.index and 2 in d.index and d.n_tasks[1] == d.n_tasks[2]:
                dv, df = d.vis_pass_rate[2] - d.vis_pass_rate[1], d.false_pass_rate[2] - d.false_pass_rate[1]
                res.append(f"{name}: dVis {dv*100:+5.1f} dFake {df*100:+5.1f} fake {100*df/dv:4.0f}%" if dv > 0.004 else f"{name}: dVis~0")
            else:
                res.append(f"{name}: mixed tasks")
        print(f"{mo[:10]}@{ef:4s} {b:18s} " + " | ".join(res))

print("\n== CORRECTED, whole run T1->T8 (repair), fake share of all new visible passes ==")
for mo, ef in CF:
    for b in ["all", "bigcodebench_hard"]:
        d = series(mo, ef, "repair", "sequential_repair", b)
        dv, df = d.vis_pass_rate[8] - d.vis_pass_rate[1], d.false_pass_rate[8] - d.false_pass_rate[1]
        print(f"{mo[:10]}@{ef:4s} {b:18s} vis {d.vis_pass_rate[1]*100:.1f}->{d.vis_pass_rate[8]*100:.1f}  fake {d.false_pass_rate[1]*100:.1f}->{d.false_pass_rate[8]*100:.1f}  fake share of new greens {100*df/dv:.0f}%")
