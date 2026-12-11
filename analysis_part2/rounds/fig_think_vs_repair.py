"""Figure for Round 3: from the same start (Luna, no reasoning, 1 try), what does each lever buy per benchmark?
Lever A: think harder (effort none -> max, still 1 try). Lever B: repair with visible-test feedback (1 -> 8 turns, no reasoning)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load, pick

m = load("main_results.csv")
one = pick(m, mode="parallel", selector="naive", n=1, model_id="gpt-6-luna")
rep = pick(m, mode="repair", model_id="gpt-6-luna", reasoning_effort="none")
benches = [("contestforge_2026", "ContestForge"), ("livecodebench", "LiveCodeBench"), ("scicode_verified", "SciCode-Verified"),
           ("bigcodebench_hard", "BigCodeBench-Hard"), ("evalplus", "EvalPlus")]
think, repair = [], []
for b, _ in benches:
    think.append((pick(one, reasoning_effort="max", scope=b).selected_acc.iloc[0] - pick(one, reasoning_effort="none", scope=b).selected_acc.iloc[0]) * 100)
    d = pick(rep, scope=b).set_index("n").selected_acc
    repair.append((d[8] - d[1]) * 100)

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
y = range(len(benches))
h = 0.36
for off, vals, col, name in [(-h / 2 - 0.01, think, BLUE, "Think harder (reasoning none → max, 1 try)"),
                             (h / 2 + 0.01, repair, ORANGE, "Repair with test feedback (1 → 8 turns, no reasoning)")]:
    ys = [i + off for i in y]
    ax.barh(ys, vals, height=h, color=col, label=name, zorder=2)
    for yy, v in zip(ys, vals):
        ax.text(v + (0.8 if v >= 0 else -0.8), yy, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
ax.set_yticks(list(y), [n for _, n in benches], fontsize=9, color=INK)
ax.invert_yaxis()
ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
ax.set_xlim(-5, 52)
ax.set_xlabel("Gain, pp (gpt-6-luna, same tasks). Think: from parallel 1-try @none. Repair: from repair turn 1 @none.", fontsize=8, color=MUTED)
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="x", colors=MUTED, labelsize=8)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
ax.set_title("Algorithm-hard tasks need thinking; library-hard tasks need running the code", fontsize=10, color=INK, loc="left")
fig.tight_layout()
out = Path(__file__).resolve().parent.parent / "figures" / "fig_think_vs_repair.png"
fig.savefig(out)
print("saved", out, [round(v, 1) for v in think], [round(v, 1) for v in repair])
