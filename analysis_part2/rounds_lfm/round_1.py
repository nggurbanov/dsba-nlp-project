"""Round 1 (Q1): gap to Sol per benchmark and tier, Luna / Ember / LFM side by side.
For each model: best naive-or-repair config by diff_vs_sol on that scope (paired diff, CI, p from main_results).
Also the fixed 'headline' config per model: repair N=8 at max effort (Luna max, Ember max, LFM high).
Caveat: 'best of ~20-35 configs' is optimistically biased (winner's curse); the fixed config is not."""
import pandas as pd
from common import load, pick, one, SMALL, SHORT, SOL, SINGLE, DOCKER

m = load("main_results.csv")
# sanity: old-model rows identical to pack v1
from common import PACK_V1
old = pd.read_csv(PACK_V1 / "closed_models_eval/main_results.csv")
new_old = m[m.model_id != "lfm-3-1.7b"].reset_index(drop=True)
print("pack v1 rows identical to Pack 1.5 non-LFM rows:", old.shape == new_old[old.columns].shape and old.equals(new_old[old.columns]))

nr = m[m.selector.isin(["naive", "sequential_repair"]) & (m.model_id != SOL)]
scopes = ["tier_0", "tier_1", "tier_2", "tier_3", "tier_4"] + SINGLE + DOCKER + ["all"]
fmt = lambda r: f"{r.selected_acc*100:5.1f} ({r.diff_vs_sol*100:+5.1f} [{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] p={r.p_value_vs_sol:.3f}) {r['mode'][:3]}@{r.reasoning_effort} N{r.n} t{r.n_tasks}"
print("\n== BEST config per model (by diff vs Sol) ==")
for sc in scopes:
    sol = one(m, model_id=SOL, scope=sc)
    line = [f"{sc:22s} Sol {sol.selected_acc*100:5.1f} |"]
    for mo, lo, hi in SMALL:
        d = nr[(nr.model_id == mo) & (nr.scope == sc)]
        line.append(f"{SHORT[mo]}: " + (fmt(d.sort_values('diff_vs_sol').iloc[-1]) if len(d) else "n/a"))
    print(" ".join(line))

print("\n== FIXED headline config: repair N=8 at max effort (verdict: BEATS/parity/LOSES by CI) ==")
for sc in ["tier_0", "tier_1", "tier_2"] + SINGLE + ["all"]:
    out = []
    for mo, lo, hi in SMALL:
        r = one(m, model_id=mo, reasoning_effort=hi, mode="repair", n=8, scope=sc)
        v = "BEATS" if r.diff_vs_sol_ci_low > 0 else ("LOSES" if r.diff_vs_sol_ci_high < 0 else "n.s.")
        out.append(f"{SHORT[mo]} {r.selected_acc*100:5.1f} {r.diff_vs_sol*100:+6.1f} [{r.diff_vs_sol_ci_low*100:+.1f},{r.diff_vs_sol_ci_high*100:+.1f}] p={r.p_value_vs_sol:.3f} {v:5s} t{r.n_tasks}")
    print(f"{sc:18s} " + " | ".join(out))

print("\n== How many configs per model are not significantly worse than Sol (CI high >= 0), per tier ==")
for sc in ["tier_0", "tier_1", "tier_2", "tier_3", "tier_4"]:
    out = []
    for mo, lo, hi in SMALL:
        d = nr[(nr.model_id == mo) & (nr.scope == sc)]
        out.append(f"{SHORT[mo]} {(d.diff_vs_sol_ci_high >= 0).sum()}/{len(d)}")
    print(f"{sc}: " + "  ".join(out))
