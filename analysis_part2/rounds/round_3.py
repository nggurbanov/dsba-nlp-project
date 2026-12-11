"""Round 3: reasoning effort (min -> max) at one attempt. Where does thinking longer pay, per benchmark?
Like-with-like: compare min vs max only when n_tasks match for that benchmark."""
from common import load, pick, SINGLE, DOCKER

m = load("main_results.csv")
one = pick(m, mode="parallel", selector="naive", n=1, scope_type="benchmark")
pairs = [("gpt-6-luna", "none", "max"), ("muse-ember-1.1-free", "low", "max")]
cols = ["selected_acc", "false_pass_rate", "mean_reasoning_tokens", "mean_completion_tokens", "mean_list_cost_usd", "mean_latency_s", "n_tasks"]
sol = pick(m, model_id="gpt-6.2-sol", scope_type="benchmark").set_index("scope")

rows = []
for mo, lo, hi in pairs:
    print(f"\n== {mo}: {lo} -> {hi}, N=1 ==")
    for b in SINGLE + DOCKER:
        a = pick(one, model_id=mo, reasoning_effort=lo, scope=b)
        c = pick(one, model_id=mo, reasoning_effort=hi, scope=b)
        if a.empty or c.empty:
            continue
        a, c = a.iloc[0], c.iloc[0]
        same = a.n_tasks == c.n_tasks
        dacc = (c.selected_acc - a.selected_acc) * 100
        dtok = (c.mean_reasoning_tokens - a.mean_reasoning_tokens) / 1000
        s = sol.loc[b] if b in sol.index else None
        print(f"{b:24s} tasks {a.n_tasks}/{c.n_tasks}{'' if same else ' MISMATCH'} acc {a.selected_acc*100:5.1f}->{c.selected_acc*100:5.1f} ({dacc:+5.1f}) "
              f"reason_tok {a.mean_reasoning_tokens:7.0f}->{c.mean_reasoning_tokens:7.0f} (x{c.mean_reasoning_tokens/max(a.mean_reasoning_tokens,1):.1f}) "
              f"pp_per_1k_tok {dacc/dtok if dtok>0 else float('nan'):5.2f} fp {a.false_pass_rate*100:4.1f}->{c.false_pass_rate*100:4.1f} "
              f"cost x{c.mean_list_cost_usd/a.mean_list_cost_usd:.1f} lat {a.mean_latency_s:.0f}->{c.mean_latency_s:.0f}s"
              + (f" | Sol {s.selected_acc*100:.1f} tok {s.mean_reasoning_tokens:.0f}" if s is not None else ""))
        rows.append((mo, b, same, dacc, dtok))

print("\n== Gap to Sol closed by thinking (N=1, single-turn), share of the min->Sol gap ==")
for mo, lo, hi in pairs:
    for b in SINGLE:
        a = pick(one, model_id=mo, reasoning_effort=lo, scope=b).iloc[0]
        c = pick(one, model_id=mo, reasoning_effort=hi, scope=b).iloc[0]
        s = sol.loc[b]
        gap = s.selected_acc - a.selected_acc
        print(f"{mo:20s} {b:20s} min {a.selected_acc*100:5.1f} max {c.selected_acc*100:5.1f} Sol {s.selected_acc*100:5.1f} "
              + (f"closed {100*(c.selected_acc-a.selected_acc)/gap:4.0f}% of gap" if gap > 0.02 else "no gap (min>=Sol-2pp)"))

print("\n== Tokens vs Sol: who thinks more? (single-turn benchmarks, N=1) ==")
for b in SINGLE:
    l = pick(one, model_id="gpt-6-luna", reasoning_effort="max", scope=b).iloc[0]
    e = pick(one, model_id="muse-ember-1.1-free", reasoning_effort="max", scope=b).iloc[0]
    s = sol.loc[b]
    print(f"{b:20s} reasoning tokens: Luna@max {l.mean_reasoning_tokens:6.0f}  Ember@max {e.mean_reasoning_tokens:6.0f}  Sol@xhigh {s.mean_reasoning_tokens:6.0f}")

print("\n== Think vs repair, Luna, per benchmark (each delta inside one run, same tasks) ==")
rep = pick(m, mode="repair", model_id="gpt-6-luna")
for b in SINGLE:
    think = (pick(one, model_id="gpt-6-luna", reasoning_effort="max", scope=b).selected_acc.iloc[0]
             - pick(one, model_id="gpt-6-luna", reasoning_effort="none", scope=b).selected_acc.iloc[0]) * 100
    r = {}
    for ef in ["none", "max"]:
        d = pick(rep, reasoning_effort=ef, scope=b).set_index("n").selected_acc
        r[ef] = (d[8] - d[1]) * 100
    print(f"{b:20s} think(none->max, N=1) {think:+5.1f} | repair 1->8 @none {r['none']:+5.1f} | repair 1->8 @max {r['max']:+5.1f}")
