"""Round 20 (Part B f): Docker error 'personality'. How do Luna, Ember and Sol fail on the 50 Docker tasks?
error_survival_closed.csv scope=docker; Luna@none has 49 tasks, so it is compared with others only qualitatively."""
import pandas as pd
from common import TAX

e = pd.read_csv(TAX / "error_survival_closed.csv")
e = e[e.scope == "docker"]
C = ["n_tasks", "l1_ok", "l1_tool_format_error", "l1_timeout", "l1_runtime_error", "l1_wrong_output", "l2_syntax_or_format", "l2_incorrect_logic", "l2_misunderstanding_specification", "false_pass_rate"]
t = e.set_index(["model_id", "reasoning_effort", "n"])[C].copy()
t[C[1:]] = (t[C[1:]] * 100).round(1)
print(t.to_string())
print("\nFailures only (share of failing tasks), N=1:")
for (mo, ef), g in e[e.n == 1].groupby(["model_id", "reasoning_effort"]):
    r = g.iloc[0]
    fail = 1 - r.l2_ok
    print(f"  {mo[:10]}@{ef:5s} tasks={r.n_tasks} fail={fail*100:.0f}%: format {r.l2_syntax_or_format/fail*100:3.0f}%  logic {r.l2_incorrect_logic/fail*100:3.0f}%  "
          f"misread {r.l2_misunderstanding_specification/fail*100:3.0f}%  timeout(L1) {r.l1_timeout/fail*100:3.0f}%")
