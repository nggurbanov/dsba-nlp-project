"""Round 12 (red-team Finding 5): diversity -> Oracle, not score. The mix pool is built offline from the saved Luna@none and
Ember@low pools (spec Lever 6), so 'Ember x4' vs 'Ember x4 + Luna x4' is the same Ember candidates plus 4 Luna ones."""
import pandas as pd
from common import EVAL

m = pd.read_csv(EVAL / "main_results.csv")
e = pd.read_csv(EVAL / "multimodel_ensemble.csv")
pdv = pd.read_csv(EVAL / "prompt_diversity.csv")
for _, x in e.iterrows():
    sub = m[(m.scope == "all") & (m["mode"] == "parallel") & (m.selector == "naive") & (m.effort_bucket == x.effort_bucket) & (m.n_tasks == x.n_tasks)]
    print(f"\nMIX {x.effort_bucket} ({x.n_tasks} tasks): oracle {x.oracle_acc*100:.1f} selected {x.selected_acc*100:.1f} fp {x.false_pass_rate*100:.1f} "
          f"vis {x.vis_pass_rate*100:.1f} zero-vis {x.zero_vis_pass_rate*100:.1f} cost {x.mean_list_cost_usd:.4f}")
    for _, s in sub.iterrows():
        print(f"   {s.model_id[:10]}@{s.reasoning_effort} N={s.n}: oracle {s.oracle_acc*100:.1f} selected {s.selected_acc*100:.1f} fp {s.false_pass_rate*100:.1f} "
              f"vis {s.vis_pass_rate*100:.1f} fp|vis {s.false_pass_given_vis_pass*100:.1f} cost {s.mean_list_cost_usd:.4f}")
    print(f"   MIX fp|vis {x.false_pass_given_vis_pass*100:.1f}")
print("\nPrompt diversity: oracle gain vs selected gain per N")
for _, r in pdv.iterrows():
    print(f"N={r.n}: oracle {r.parallel_oracle_acc*100:.1f}->{r.prompt_div_oracle_acc*100:.1f} ({(r.prompt_div_oracle_acc-r.parallel_oracle_acc)*100:+.1f}) "
          f"selected {(r.diff_div_minus_base)*100:+.1f} CI [{r.diff_ci_low*100:.1f},{r.diff_ci_high*100:.1f}] p={r.p_value:.2f}")
