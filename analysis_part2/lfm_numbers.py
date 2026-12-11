"""Numbers for the open 1.7B model (lfm-3-1.7b) quoted in Part 2.

Usage:  python3 lfm_numbers.py [pack folder, default data/pack_lfm]
"""
import sys
from pathlib import Path
import pandas as pd

PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "pack_lfm"
EVAL = PACK / "eval_4model_8bench"
m = pd.read_csv(EVAL / "main_results.csv")
COLS = ["scope", "n_tasks", "selected_acc", "false_pass_rate", "diff_vs_sol", "p_value_vs_sol"]


def rows(**kw):
    df = m
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


print("Table 1 column: LFM high, repair x8 (single-turn); best of 4 (Docker)")
print(rows(model_id="lfm-3-1.7b", reasoning_effort="high", mode="repair", n=8)[COLS].round(4).to_string(index=False))
print(rows(model_id="lfm-3-1.7b", reasoning_effort="high", mode="parallel", selector="naive", n=4)
      .query("scope in ['maxxbench', 'terminal_bench_3', 'terminal_bench_science']")[COLS].round(4).to_string(index=False))

print("\nStart point: LFM none, 1 attempt, all single-turn")
print(rows(model_id="lfm-3-1.7b", reasoning_effort="none", mode="parallel", selector="naive", n=1, scope="all")[COLS].round(4).to_string(index=False))

print("\nFalse passes at N=4 (all tasks)")
fp = m[(m.scope == "all") & (m.n == 4) & m.selector.isin(["naive", "sequential_repair"])
       & m.model_id.isin(["gpt-6-luna", "lfm-3-1.7b"]) & m["mode"].isin(["parallel", "repair"])]
print(fp[["model_id", "reasoning_effort", "mode", "n_tasks", "selected_acc", "false_pass_rate"]].round(4).to_string(index=False))

print("\nEnsemble Luna@4 + LFM@4 vs Luna@4 alone (max effort, 443 tasks)")
e = pd.read_csv(EVAL / "multimodel_ensemble.csv")
print(e[["ensemble_id", "effort_bucket", "n_tasks", "selected_acc", "oracle_acc", "false_pass_rate"]].round(4).to_string(index=False))
print("Luna max @4 alone:", round(rows(model_id="gpt-6-luna", reasoning_effort="max", mode="parallel",
                                       selector="naive", n=4, scope="all").selected_acc.iloc[0], 4))
