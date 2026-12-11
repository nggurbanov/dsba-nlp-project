"""Round 13 (Part B e): is the benefit of thinking model-specific? Luna none->max vs Ember low->max, per benchmark,
at N=1 parallel. Puts every config on one 'reasoning tokens vs accuracy' table per benchmark (incl. Sol) to see
whether accuracy follows tokens or follows the model. Also re-checks Finding 7 (small models think longer than Sol)."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
one = m[(m["mode"] == "parallel") & (m.selector == "naive") & (m.n == 1) & (m.scope_type == "benchmark")]
CF = [("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low"), ("gpt-6-luna", "max"), ("muse-ember-1.1-free", "max"), ("gpt-6.2-sol", "xhigh")]
for b in ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified", "maxxbench", "terminal_bench_3", "terminal_bench_science"]:
    print(f"\n== {b} ==")
    rows = []
    for mo, ef in CF:
        d = one[(one.model_id == mo) & (one.reasoning_effort == ef) & (one.scope == b)]
        if d.empty:
            continue
        r = d.iloc[0]
        rows.append((r.mean_reasoning_tokens, mo, ef, r.selected_acc, r.n_tasks, r.mean_list_cost_usd))
    for tok, mo, ef, acc, nt, c in sorted(rows):
        print(f"  {mo[:10]:10s}@{ef:5s} reasoning_tok {tok:7.0f}  acc {acc*100:5.1f}  tasks {nt}  ${c:.4f}")
    # monotone in tokens among small-model configs?
    small = sorted([x for x in rows if x[1] != "gpt-6.2-sol"])
    accs = [x[3] for x in small]
    mono = all(b2 >= a2 - 0.02 for a2, b2 in zip(accs, accs[1:]))
    print(f"  small-model accuracy rises with reasoning tokens (2pp tolerance): {mono}")

print("\n== Effort gain per model (single-turn, N=1) ==")
for b in ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]:
    g = {}
    for mo, lo in [("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low")]:
        a = one[(one.model_id == mo) & (one.reasoning_effort == lo) & (one.scope == b)].iloc[0]
        c = one[(one.model_id == mo) & (one.reasoning_effort == "max") & (one.scope == b)].iloc[0]
        g[mo] = (c.selected_acc - a.selected_acc) * 100, a.mean_reasoning_tokens, c.mean_reasoning_tokens, c.selected_acc * 100
    (lg, l0, l1, lmax), (eg, e0, e1, emax) = g["gpt-6-luna"], g["muse-ember-1.1-free"]
    print(f"{b:20s} Luna {lg:+5.1f} (tok {l0:.0f}->{l1:.0f}, max={lmax:.1f}) | Ember {eg:+5.1f} (tok {e0:.0f}->{e1:.0f}, max={emax:.1f}) | max-vs-max gap {lmax-emax:+.1f}")
