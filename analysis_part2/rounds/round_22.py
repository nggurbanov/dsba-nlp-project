"""Round 22 (red-team of Round 18): is Sol's lower false-pass rate uniform across benchmarks, or driven by one?
fake|vis (share of visible-passing picks that fail hidden) at N=1 per benchmark; parity config = Luna@max repair N=8."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]
cfgs = [("gpt-6.2-sol", "xhigh", "parallel", "naive", 1), ("gpt-6-luna", "max", "parallel", "naive", 1),
        ("gpt-6-luna", "max", "repair", "sequential_repair", 8), ("gpt-6-luna", "none", "parallel", "naive", 1), ("muse-ember-1.1-free", "max", "parallel", "naive", 1)]
rows = []
for mo, ef, mode, sel, n in cfgs:
    for b in B:
        r = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == mode) & (m.selector == sel) & (m.n == n) & (m.scope == b)].iloc[0]
        rows.append((f"{mo[:10]}@{ef} {mode[:3]}{n}", b, r.false_pass_rate * 100, r.false_pass_given_vis_pass * 100, r.n_tasks))
t = pd.DataFrame(rows, columns=["cfg", "bench", "fp", "fp_given_vis", "tasks"])
print("false pass (% of tasks):")
print(t.pivot(index="bench", columns="cfg", values="fp").round(1).to_string())
print("\nfake share among visible passes (%):")
print(t.pivot(index="bench", columns="cfg", values="fp_given_vis").round(1).to_string())
