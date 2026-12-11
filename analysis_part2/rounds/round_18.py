"""Round 18 (Part B f): which error types does each lever remove? Thinking (none -> max), width (N 1 -> 8), repair (T 1 -> 8),
and Sol, all on the SAME 393 single-turn tasks. Luna@max one try = repair turn 1 (393 tasks); the parallel@max row has 390 tasks, so it is not used."""
import pandas as pd
from common import TAX

e = pd.read_csv(TAX / "error_survival_closed.csv")
e = e[(e.scope == "single_turn") & (e.n_tasks == 393)]
C = ["l1_runtime_error", "l1_timeout", "l1_syntax_error", "l2_incorrect_logic", "l2_misunderstanding_specification", "false_pass_rate", "l2_ok"]


def get(mo, ef, mode, n):
    d = e[(e.model_id == mo) & (e.reasoning_effort == ef) & (e["mode"] == mode) & (e.n == n)]
    assert len(d) == 1, (mo, ef, mode, n)
    return d.iloc[0][C] * 100


cfg = {
    "Luna none x1": get("gpt-6-luna", "none", "parallel", 1),
    "Luna none best-of-8": get("gpt-6-luna", "none", "parallel", 8),
    "Luna none repair T8": get("gpt-6-luna", "none", "repair", 8),
    "Luna MAX x1 (rep T1)": get("gpt-6-luna", "max", "repair", 1),
    "Luna MAX repair T8": get("gpt-6-luna", "max", "repair", 8),
    "Ember low x1": get("muse-ember-1.1-free", "low", "parallel", 1),
    "Ember low repair T8": get("muse-ember-1.1-free", "low", "repair", 8),
    "Sol x1": get("gpt-6.2-sol", "xhigh", "parallel", 1),
}
t = pd.DataFrame(cfg).T.round(1)
t.columns = ["runtime", "timeout", "syntax", "logic", "MISREAD spec", "false pass", "ok"]
print(t.to_string())
base = cfg["Luna none x1"]
print("\nChange vs Luna none x1 (pp) — which lever removes which error:")
for k in ["Luna none best-of-8", "Luna none repair T8", "Luna MAX x1 (rep T1)", "Luna MAX repair T8", "Sol x1"]:
    d = (cfg[k] - base).round(1)
    print(f"  {k:22s} runtime {d.l1_runtime_error:+5.1f}  logic {d.l2_incorrect_logic:+5.1f}  MISREAD {d.l2_misunderstanding_specification:+5.1f}  false-pass {d.false_pass_rate:+5.1f}")
print("\nMisread share of all remaining errors:")
for k, v in cfg.items():
    err = 100 - v.l2_ok
    print(f"  {k:22s} misread {v.l2_misunderstanding_specification:4.1f} of {err:4.1f} failing = {100*v.l2_misunderstanding_specification/err:3.0f}%")
