# Can repeated attempts close the gap between coding models?

## 1. Introduction

A model submits a Python program that passes the examples in the prompt. Hidden tests may still catch an indexing error or a missed edge case. If we can afford another call, should we ask the model for a fresh solution, give it a failed test and ask it to revise its code, or spend the budget on one answer from a more expensive model?

We studied these choices with four coding models. GPT-6.2 Sol supplies the one-attempt reference. GPT-6 Luna and Muse Ember are cheaper closed models whose parameter counts are undisclosed. LFM3-1.7B is a dense open-weight model with 1.7 billion parameters. Including LFM lets us ask whether a result for a low-priced API model also holds for a model of known size.

Our first question is how often each strategy produces a submitted solution that passes the hidden tests, and at what cost. Our second is how the model uses another attempt. We compare independent sampling with repair on the same tasks and inspect which failures survive. We report the eight benchmarks separately because a short Python function and a sequence of edits in a terminal make different demands on a model.

## 2. Related work

Brown et al. found that sampling more answers can raise the chance that at least one is correct. A user still needs a way to pick that answer. CodeT addressed selection for code by generating tests and running candidate programs against them. We measure both outcomes on the same candidate pool. One score asks whether any candidate passes the hidden suite. The other scores the candidate selected using visible evidence. [Large Language Monkeys](https://arxiv.org/abs/2407.21787) · [CodeT](https://arxiv.org/abs/2207.10397)

Snell et al. found that the return on extra inference depends on the difficulty of the problem for the starting model. In code generation, Olausson et al. compared repair with fresh samples and found that repair gains often shrank after accounting for cost. S* combined both strategies with tests designed to distinguish candidates. We compare the two strategies separately, at the same maximum number of calls, and record how many calls repair actually uses. [Scaling LLM Test-Time Compute](https://arxiv.org/abs/2408.03314) · [Is Self-Repair a Silver Bullet for Code Generation?](https://arxiv.org/abs/2306.09896) · [S*](https://aclanthology.org/2025.findings-emnlp.865/)

Liu et al. showed that expanding the tests for a programming benchmark can change its model rankings. He et al. found that a verifier can share a generator’s mistaken assumption about a task. Both findings motivate a separate hidden evaluation. Terminal-Bench also illustrates why we report terminal tasks separately. A terminal agent must leave an environment in the required state after a sequence of actions. [EvalPlus](https://arxiv.org/abs/2305.01210) · [Verification Trap](https://aclanthology.org/2026.emnlp-main.157/) · [Terminal-Bench](https://arxiv.org/abs/2601.11868)

## 3. Experimental design

**Tasks and models.** The December 11 four-model evaluation covers 443 tasks. Five benchmarks contribute 393 single-turn programming tasks. The other 50 require an agent to act in a Docker environment. In the figure, Sol uses its xhigh reasoning setting, Luna and Ember use max, and LFM uses high. These names denote settings within each model. Some Ember pools contain fewer than four attempts, so the eligible sample size is printed in each affected cell.

![Hidden-test accuracy of Sol, Luna, Ember and LFM3-1.7B across eight benchmarks.](figures/four-model-benchmarks.png)

**Independent sampling.** Each candidate starts from the original task. The selector ranks candidates by the fraction of visible tests they pass. The evaluator averages uniformly over ties and, for budgets below the saved pool size, over candidate subsets. A percentage can therefore represent an expected selection outcome. The single-turn budget counts generated programs. On Docker, one attempt is a complete agent run that can include multiple model calls.

**Sequential repair.** On a single-turn task, a failed visible check triggers another call to the same model. It receives the conversation so far, its last program and the failure diagnostics. The sequence stops at the first visible pass or at the attempt limit. If every version fails visible tests, the evaluator takes the one with the highest visible score, breaking ties in favour of the latest version. Hidden outcomes determine the final score. [Repair runner](../../ttc_study/runners/run_repair.py) · [Offline evaluator](../../ttc_study/analysis/evaluate_offline.py)

**Paired analysis.** We compare repair and independent sampling only where both strategies have results for the same model and task. The table uses an attempt cap of four throughout. Intervals are 95% paired bootstrap intervals over tasks (2,000 resamples). The evaluator obtains two-sided p-values by a paired sign-flip test. A confidence interval that crosses zero leaves the direction of the accuracy difference uncertain.

| Model, reasoning | Matched tasks | Independent | Repair | Repair gain, pp (95% CI) | Mean USD/task, independent → repair |
|---|---:|---:|---:|---:|---:|
| Luna, max | 393 | 79.7% | 83.7% | +4.03 (1.43 to 6.59) | 0.01165 → 0.00372 |
| Ember, max | 379 | 81.0% | 83.1% | +2.15 (−0.09 to 4.35) | 0.01603 → 0.00519 |
| LFM3-1.7B, high | 393 | 47.1% | 48.9% | +1.78 (−0.95 to 4.62) | 0.01466 → 0.00632 |
| LFM3-1.7B, none | 393 | 39.7% | 42.7% | +3.07 (0.30 to 5.85) | 0.00980 → 0.00507 |

**Cost and errors.** Mean cost includes all calls made by the strategy, including failed attempts. We use token-based list prices, including an imputed price for Ember and a token-price estimate for the locally served LFM. For LFM we also estimate forward-pass FLOPs as twice the active parameter count times the number of input and output tokens. The closed models lack published parameter counts. Runtime errors come from execution. The team's closed-model error analysis uses Sol to label logic and specification errors. The LFM release contains no equivalent semantic error labels. [Cost model](../../ttc_study/schemas.py) · [Closed-model error analysis](closed-model-results.md)

**What the comparison shows.** At four attempts, Luna repair solved 329 of 393 single-turn tasks, the same count as Sol in one attempt. Ember had the highest four-sample accuracy among the three lower-cost models on MaxxBench (25.8%) and Terminal-Bench 3 (13.3%). With eight repair attempts, LFM matched Sol on EvalPlus (72/80 each) but solved 196/393 single-turn tasks overall, against Sol’s 329/393. Its estimated compute at that cap was 1.60 × 10¹⁴ FLOPs per task. On the 50 Docker tasks, none of LFM’s four-attempt pools contained a successful run. Thus both the choice of model and the type of task matter when deciding whether to pay for another attempt.

### Data and reproduction

The four-model figure and table use the [four-model aggregate rows](four-model-results.json). The [closed-model appendix](closed-model-results.md) uses the earlier snapshot, which also includes error labels. Its bootstrap interval endpoints can differ slightly from the four-model release. The released four-model results cover Sol, Luna, Ember and LFM.

From this directory, run `python four_models.py` to redraw the four-model figure and `python plot_figures.py` for the eight appendix figures. To extract the four-model snapshot again, run `python four_models.py --handoff /path/to/handoff_pack_lfm.zip`. All three commands run offline with the project requirements installed.
