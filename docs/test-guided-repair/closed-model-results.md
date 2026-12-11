# Closed-model results on single-turn tasks

These comparisons use the December 11 closed-model snapshot. The [four-model study](README.md) includes LFM and the Docker tasks.

## How close did Luna get to Sol?

| Strategy | Maximum attempts | Tasks solved | Hidden accuracy | Mean USD per task |
|---|---:|---:|---:|---:|
| Sol, one attempt | 1 | 329 / 393 | 83.7% | $0.02401 |
| Luna, first answer in repair runs | 1 | 298 / 393 | 75.8% | $0.00302 |
| Luna, repair | 2 | 323 / 393 | 82.2% | $0.00345 |
| Luna, repair | 4 | 329 / 393 | 83.7% | $0.00372 |
| Luna, repair | 8 | 332 / 393 | 84.5% | $0.00393 |

The first opportunity to revise added 25 solved tasks. Raising the cap from two to eight added another nine. At four attempts, Sol cost about 6.4 times as much per task for the same observed count. The paired interval for the accuracy difference at that cap spans −3.05 to +3.05 percentage points. The experiment leaves room for a difference in either direction on other tasks. [Accuracy by attempt budget](figures/rq1-accuracy.png) · [Cost by attempt budget](figures/rq1-cost.png)

The aggregate also hides a reversal. At an eight-attempt cap, Luna repair solved **53/80** BigCodeBench-Hard tasks to Sol’s **37/80**. On LiveCodeBench, Sol solved **77/80** to Luna’s **68/80**. SciCode-Verified gave each model **55/64**. These benchmark intervals describe individual comparisons and have no correction for multiple comparisons.

![Luna repair minus one-shot Sol on each of the five benchmarks, with paired 95% intervals](figures/benchmark-differences.png)

## Was feedback more useful than another independent answer?

| Model and cap | Matched tasks | Independent | Repair | Difference in percentage points (95% CI) |
|---|---:|---:|---:|---:|
| Luna, 2 | 393 | 78.9% | 82.2% | +3.28 (+0.98 to +5.51) |
| Luna, 4 | 393 | 79.7% | 83.7% | +4.03 (+1.43 to +6.53) |
| Luna, 8 | 390 | 80.0% | 84.4% | +4.32 (+1.82 to +6.84) |
| Ember, 4 | 379 | 81.0% | 83.1% | +2.15 (−0.09 to +4.35) |

At a cap of eight, Luna repair used **1.31 attempts per task** on average. It cost **$0.00385** per task versus **$0.02276** for independent sampling, about a 5.9-fold difference. The estimated model-call latencies were **119.5 and 123.9 seconds** respectively. The evaluator sums call times for sequential repair and uses the longest call for a parallel pool. The comparison covers the 390 tasks with both results, which accounts for the small difference from the 393-task repair accuracy above. Ember cost less under repair as well, but its accuracy interval at four attempts includes zero. [Paired accuracy differences](figures/rq2-accuracy-gap.png) · [Cost and model-call latency](figures/rq2-cost-time.png)

A run on BigCodeBench/1012 illustrates what the feedback contained. The task involved downloading and unpacking an archive. Luna’s first program mishandled a mocked response. A visible assertion expected the message `Download failed` but received a Python type error instead. After seeing that diagnostic, Luna revised the program and passed both suites. Across the 393 repair tasks, runtime exceptions fell from 6.4% on the first attempt to 2.5% at the eight-attempt cap. The share labeled as logic errors fell from 14.5% to 8.9%, and specification misunderstandings from 9.2% to 6.6%. Sol assigned the semantic labels after execution, without a manual audit. A runtime exception and a semantic label can describe the same failure. [Task notes](../case_studies.md) · [Error frequencies](figures/rq2-errors.png)

## Why keep a separate hidden suite?

At a cap of eight, 388 of Luna’s 393 selected programs passed all visible tests. **58 of those 388 (14.9%) still failed the hidden suite.** Two programs passed the hidden suite despite failing a visible test. Counting visible passes would therefore put accuracy at 98.7%, compared with 84.5% on hidden tests. In these experiments, “hidden” refers to the information available to the solver and selector. Public benchmark tasks may still have appeared in model training. [Visible and hidden outcomes by attempt budget](figures/q3-test-outcomes.png)

We can measure what the tests contributed to selection by holding the programs fixed. On 89 ContestForge tasks, Luna generated eight independent candidates per task. With no visible tests to distinguish them, the expected accuracy of a random choice was **45.5%**. One visible test raised selected accuracy to **60.5%**. Two tests gave **64.9%**, the same aggregate score as using all available tests. At least one candidate passed the hidden suite on **75/89 tasks (84.3%)**. The resulting **19.3-point gap** measures how much hidden-test accuracy a perfect choice could have recovered from those same pools.

![Expected hidden accuracy of the selected candidate as more visible tests become available on ContestForge](figures/q3-test-bandwidth.png)

ContestForge/g02009 illustrates the other limit. Seven of the eight candidates passed every visible test, yet every candidate failed hidden testing. A better selector could have recovered some answers across the 89 tasks. On this particular task it needed a different program to choose from. [Task notes](../case_studies.md)

The [short defense notes](defense-notes.md) include a spoken summary of the contribution and answers about model context, stopping and the scope of the comparison.

## Reproducing the figures

The checked-in [aggregate rows](results.json) are a fixed extract from the team's closed-model handoff dated 11 December 2026. They cover the comparisons above. The open-weight and Docker results belong to the broader project. Parameter counts are undisclosed for the closed models, and the reported prices estimate API cost. Estimating physical compute requires separate architecture information. The handoff records zero out-of-pocket spend for these runs.

From the repository root, with the project requirements installed:

```bash
python docs/test-guided-repair/plot_figures.py
```

With the original team archive, the following commands also verify the numeric extract against its source. The extractor reads the `main_results`, `repair_vs_parallel` and `bandwidth_sweep` rows in `closed_models_eval/summary.json` and the single-turn rows in `error_taxonomy/error_survival_closed.csv`.

```bash
python docs/test-guided-repair/extract_results.py path/to/handoff.zip --out /tmp/closed-model-results.json
diff docs/test-guided-repair/results.json /tmp/closed-model-results.json
```
