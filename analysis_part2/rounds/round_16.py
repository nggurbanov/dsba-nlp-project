"""Round 16 (Part B c): wall-clock seconds per task, per benchmark: parallel N=1/8 vs repair N=8 vs Sol x1.
Same n_tasks required within each comparison (rows on other task counts are flagged)."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
B = ["evalplus", "contestforge_2026", "livecodebench", "bigcodebench_hard", "scicode_verified", "maxxbench", "terminal_bench_3", "terminal_bench_science"]


def row(mo, ef, mode, sel, n, b):
    d = m[(m.model_id == mo) & (m.reasoning_effort == ef) & (m["mode"] == mode) & (m.selector == sel) & (m.n == n) & (m.scope == b)]
    return d.iloc[0] if len(d) else None


for mo, ef in [("gpt-6-luna", "max"), ("gpt-6-luna", "none"), ("muse-ember-1.1-free", "low"), ("muse-ember-1.1-free", "max")]:
    print(f"\n== {mo} @ {ef} ==  (latency s/task; acc %)")
    for b in B:
        sol = row("gpt-6.2-sol", "xhigh", "parallel", "naive", 1, b)
        p1 = row(mo, ef, "parallel", "naive", 1, b)
        nmax = 8 if b not in ("maxxbench", "terminal_bench_3", "terminal_bench_science") else 4
        pN = row(mo, ef, "parallel", "naive", nmax, b)
        if pN is None:
            nmax, pN = 4, row(mo, ef, "parallel", "naive", 4, b)
        r8 = row(mo, ef, "repair", "sequential_repair", 8, b)
        parts = [f"Sol {sol.mean_latency_s:6.1f}s ({sol.selected_acc*100:4.1f})"]
        for name, r in [("par1", p1), (f"par{nmax}", pN), ("rep8", r8)]:
            if r is not None:
                flag = "" if r.n_tasks == sol.n_tasks else f" [tasks {r.n_tasks}≠{sol.n_tasks}]"
                parts.append(f"{name} {r.mean_latency_s:6.1f}s ({r.selected_acc*100:4.1f}){flag}")
        if p1 is not None:
            parts.append(f"| par1/Sol x{p1.mean_latency_s/sol.mean_latency_s:.2f}")
        if r8 is not None:
            parts.append(f"rep8/Sol x{r8.mean_latency_s/sol.mean_latency_s:.2f}")
        print(f"  {b:22s} " + "  ".join(parts))
