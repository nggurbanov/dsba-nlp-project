# Part 2 — results and error analysis

Analysis code behind the Results, Discussion and Limitations sections of the report.
It works only on aggregated results (one row per model × benchmark × method × budget); raw per-attempt logs are not included.

## What is here

| Path | What it is |
|---|---|
| `data/pack_v1/` | Aggregated results for `gpt-6.2-sol`, `gpt-6-luna`, `muse-ember-1.1-free` on 8 benchmarks (443 tasks), error taxonomy, benchmark and model configs. |
| `data/pack_lfm/` | Same tables with the open 1.7B model `lfm-3-1.7b` added. Rows for the other three models are identical to `pack_v1`. |
| `insights.py` | Re-checks the headline numbers and draws Figures 1 and 3 (`fig_rq1_by_benchmark.png`, `fig_consensus_simpson.png`) plus `fig_benchmark_spread.png`; writes `figures/insights.json`. |
| `rounds/round_1.py` … `round_22.py` | One script per analysis round (each prints its own numbers). `common.py` is the shared loader. |
| `rounds/fig_think_vs_repair.py` | Figure 2: reasoning vs. self-repair gain per benchmark. |
| `rounds_lfm/round_1.py` … `round_5.py` | Rounds on `data/pack_lfm` comparing Luna, Ember and LFM side by side: gap to Sol, false passes, think vs. repair, repair vs. parallel, cascades. Shared loader in `rounds_lfm/common.py` (override data with `PACK_LFM` / `PACK_V1`). |
| `FINDINGS_LFM.md` | Ranked findings from those rounds, with the script behind each number. |
| `lfm_numbers.py` | Numbers for the 1.7B model used in Table 1 and Section 4.3. |
| `FINDINGS.md` | Ranked findings with the script behind each number, plus dropped claims and open questions. |
| `figures/` | Output figures. |

## Run

```bash
pip install pandas matplotlib
cd analysis_part2
python3 insights.py
python3 lfm_numbers.py
cd rounds && python3 round_14.py   # any round
cd ../rounds_lfm && python3 round_1.py
```

All scripts read `data/` by default. To point the rounds at another copy of the data, set `PACK=/path/to/pack_v1`.

## Notes

- Single-turn results use 393 tasks; "all" (443) also includes 50 Docker tasks. Repair exists only for single-turn tasks, so do not compare a repair number with a 443-task number.
- Tiers in the data: `tier_0` = EvalPlus, `tier_1` = ContestForge + LiveCodeBench (169), `tier_2` = BigCodeBench-Hard + SciCode (144), `tier_3` = Terminal-Bench 3 + TB-Science, `tier_4` = MaxxBench.
- p-values are paired bootstrap (2,000 resamples) against Sol with one attempt.
