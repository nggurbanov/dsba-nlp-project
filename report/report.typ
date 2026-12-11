#set page(
  paper: "a4",
  margin: (top: 1.35cm, bottom: 1.4cm, left: 1.35cm, right: 1.35cm),
  columns: 2,
  numbering: "1",
  footer: context [
    #set text(size: 7.5pt, fill: luma(110))
    #h(1fr) HSE DSBA Applied NLP (2026) — Test-Time Compute vs. Scale in Code Generation #h(1fr) #counter(page).display()
  ],
)
#set text(font: ("Times New Roman", "Georgia"), size: 8.6pt, lang: "en")
#set par(justify: true, leading: 0.52em, spacing: 0.58em)
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => block(above: 0.9em, below: 0.45em)[
  #set text(size: 10pt, weight: "bold", fill: rgb("#112244"))
  #it
]
#show heading.where(level: 2): it => block(above: 0.65em, below: 0.35em)[
  #set text(size: 9pt, weight: "bold", fill: rgb("#1f3a60"))
  #it
]
#show figure.caption: it => block(above: 0.25em)[
  #set text(size: 7.6pt, style: "italic", fill: luma(55))
  #it
]

// Full-width Title & Abstract
#place(
  top + center,
  scope: "parent",
  float: true,
  block(width: 100%, below: 0.7em)[
    #align(center)[
      #text(size: 13.5pt, weight: "bold", fill: rgb("#0f1e36"))[
        When Does Test-Time Compute Beat Scale in Code Generation?
      ]
      #v(0.25em)
      #text(size: 9pt)[
        *Nihad Gurbanov*, *Amir Hamidullin*, *Pavel Popov* #h(1.2em) | #h(1.2em) HSE DSBA — Applied NLP Project (Dec 2026)
      ]
      #v(0.12em)
      #text(size: 7.8pt, fill: rgb("#0055aa"))[
        Code, tables, and reproduction scripts: `https://github.com/nggurbanov/dsba-nlp-project`
      ]
    ]
    #v(0.35em)
    #rect(width: 100%, fill: rgb("#f5f7fa"), stroke: 0.5pt + rgb("#cbd5e1"), inset: 6.5pt, radius: 2pt)[
      #set text(size: 8.1pt)
      #set par(leading: 0.48em)
      *Abstract.* Can extra inference compute allow small coding models to match a single high-effort frontier call? We evaluate *28,270* generated solutions across *8 execution-based benchmarks* (*443 tasks*: 393 single-turn and 50 multi-file Docker agent tasks) comparing a frontier reference (`gpt-6.2-sol @ xhigh`, $N=1$) against small commercial anchors (`gpt-6-luna`, `muse-ember-1.1-free`) and three open-weight models spanning *1.7B–3.4B active parameters* (`lfm-3-1.7b`, `qwen4-35b-a3b`, `inkling-2-mini`), backed by *28,800* execution- and LLM-judged error labels and paired bootstrap testing ($B=2000$). On single-turn tasks, execution-guided self-repair lets small commercial models tie `Sol` (`84.5%` / `82.3%` vs. `83.7%`) at *4–6× lower cost*, while `1.7B–3.4B` open models reach parity with `Sol` on `EvalPlus` (`90.0%–93.8%`) and `BigCodeBench-Hard` (`41.2%–50.0%` vs. `46.2%`). However, aggregate parity conceals two sharp boundaries: (1) *task-type specialization*—reasoning fixes algorithms (`+44.7 pp`), whereas execution feedback fixes library code (`+13.7 pp`, reasoning `−0.2 pp`)—and (2) a *Tier-4 complexity cliff*, where all small models collapse on multi-file Docker agents (`0%` for `1.7B` and `3.4B` open models vs. `65.0%` for `Sol`). Finally, weak visible tests induce *false-pass overfitting* (up to `68.5%` on `ContestForge` for `1.7B`), which degrades cascades and ensembles, while an initially apparent "confident consensus" effect in specification errors proves to be a *Simpson's paradox* ($p=0.926$ on full labels).
    ]
  ]
)

= Introduction
A coding model submits a Python program that passes the example tests in the prompt, yet hidden tests still catch an indexing bug or missed edge case. When we can afford extra test-time compute (TTC), should we sample fresh independent solutions (Best-of-$N$), feed execution errors back into sequential self-repair, increase internal reasoning depth, or spend the budget on a single call to a frontier model?

We investigate two core research questions across an 8-benchmark, 4-tier complexity ladder:
+ *RQ1 (Small + TTC vs. Frontier & Complexity Boundaries):* At matched dollar and active-FLOPs budgets, when do small models (1.7B–3.4B active open-weight models and low-cost commercial anchors) match or beat a single high-effort frontier attempt (`gpt-6.2-sol`), and where does TTC hit a capability cliff?
+ *RQ2 (How Extra Attempts Work & Fail):* At matched attempt budget ($N in {4, 8}$), does execution-guided sequential self-repair beat parallel Best-of-$N$, how much value do verification selectors add, and which failure modes survive TTC?

= Related Work
Brown et al. (2024) showed that repeated sampling steadily raises pass\@$k$, leaving candidate selection as the bottleneck. CodeT (Chen et al., 2022) mitigated selection via model-generated unit tests. Snell et al. (2024) showed that optimal TTC allocation depends on problem difficulty relative to base model capability. In code generation, Olausson et al. (2024) found that self-repair gains often shrink once token cost is accounted for, whereas S\* (Li et al., 2025) showed execution-guided debugging can let a 7B model beat a 32B model. Liu et al. (2023) demonstrated that weak test suites distort rankings (EvalPlus), Jain et al. (2024) highlighted contamination in older benchmarks (LiveCodeBench), and Terminal-Bench showed that multi-step terminal agents require end-to-end environment verification. Our study unifies these threads on one paired, execution-verified harness spanning single-function code through multi-file Docker repositories.

= Experimental Design
*Benchmarks (443 tasks).* We curate 8 execution-based suites grouped by `configs/benchmarks.yaml` into 5 tiers: *Tier 0* `EvalPlus` (80 tasks, HumanEval+/MBPP+); *Tier 1 Algorithmic* `LiveCodeBench` (80) and `ContestForge-2026` (89); *Tier 2 Library & Scientific* `BigCodeBench-Hard` (80) and `SciCode-Verified` (64); *Tier 3 Terminal Agents* `Terminal-Bench 3` (15) and `TB-Science` (15); and *Tier 4 Multi-File Repo Agent* `MaxxBench` (20). Single-turn tasks (393) run in isolated Python sandboxes with visible prompt tests and separate hidden test suites; Docker tasks (50) run a multi-turn tool-using agent inside network-isolated containers.

*Models.* We compare one frontier reference (`gpt-6.2-sol @ xhigh`, $N=1$, `$2/$10` per 1M in/out tokens) against two low-cost closed small anchors—`gpt-6-luna` (`$0.10/$0.50`) and `muse-ember-1.1-free` (promo-free, imputed at `$0.10/$0.50`)—and three open-weight models with known active parameter counts: `lfm-3-1.7b` (1.7B dense FP8 served on Modal H100 vLLM, `$0.08/$0.20`), `inkling-2-mini` (3.4B active / 26.4B looped MoE, `$0.024/$0.097`), and `qwen4-35b-a3b` (3.0B active / 35B MoE, `$0.024/$0.144`). The four core models (`Sol`, `Luna`, `Ember`, `LFM3-1.7B`) cover all 8/8 benchmarks with full parallel, repair, and selector suites; `Inkling-2-Mini` covers all 5/5 single-turn suites (`low`/`high` parallel + `high` repair) plus `MaxxBench` Docker (80 rollouts); `Qwen4-35B-A3B` provides an additional 3.0B-active FLOPs-Pareto point on Core-3 (`EvalPlus`, `BigCodeBench-Hard`, `LiveCodeBench`, 240 tasks). No artificial `max_tokens` caps are applied.

*Strategies, Metrics & Statistics.* *Independent sampling* generates $N in {1,2,4,8}$ fresh attempts and selects by visible-test pass rate (averaging uniformly over ties and subsets) or via verification selectors (`CodeT` synthetic assertions, input-only output clustering, and listwise LLM reranking using `self` or `gpt-6-luna`). *Sequential self-repair* feeds visible execution diagnostics back to the same model for up to $K in {4,8}$ turns, stopping immediately upon the first visible pass. All comparisons are strictly cohort-matched (`393` single-turn, `240` Core-3, `443` all-8) using paired task-level bootstrap ($B=2000$, seed 42) and two-sided paired sign-flip $p$-values. Active compute is estimated as $2 times N_"active" times ("input" + "output tokens")$.

#place(
  top + center,
  scope: "parent",
  float: true,
  figure(
    table(
      columns: (auto, auto, auto, auto, auto, auto),
      inset: 3.3pt,
      align: (left, right, right, right, right, right),
      stroke: (x, y) => if y == 0 { (top: 1pt, bottom: 0.7pt) } else if y in (5, 6, 9) { (bottom: 0.7pt) } else { none },
      [*Benchmark (tasks)*], [*Sol* (1 try)], [*Luna* (max)], [*Ember\** (max)], [*LFM 1.7B* (high)], [*Inkling 3.4B* (best)],
      [EvalPlus (80)], [90.0], [91.2], [91.2], [90.0], [*93.8*],
      [LiveCodeBench (80)], [96.2], [85.0\*], [92.5], [65.0\*], [83.9\*],
      [ContestForge-2026 (89)], [98.9], [93.3], [88.5\*], [25.8\*], [45.9\*],
      [BigCodeBench-Hard (80)], [46.2], [*66.2\**], [55.0], [41.2], [*50.0*],
      [SciCode-Verified (64)], [85.9], [85.9], [84.1], [25.0\* (none: 34.4)], [59.4\*],
      [*All Single-Turn (393)*], [*83.7*], [*84.5*], [*82.3*], [*49.9\**], [*64.8\** (`low@4`)],
      [Terminal-Bench 3, Docker (15)], [26.7], [2.2], [13.3], [0.0], [N/A],
      [TB-Science, Docker (15)], [53.3], [0.0\*], [0.0\*], [0.0\*], [N/A],
      [MaxxBench, Docker (20)], [65.0], [20.4\*], [25.8\*], [0.0\*], [0.0\*],
    ),
    caption: [Hidden-test accuracy (%) across all 8 benchmarks. Single-turn: 8-turn repair for Luna/Ember/LFM (`Ember` covers 390/393); best single-turn TTC (`low@4` or `high` `repair@4`) for `Inkling-2`. Docker: Best-of-4 parallel. \* = significantly different from `Sol` (paired bootstrap, $p<0.05$); *bold* = numerically above `Sol`.]
  )
)

= Results

== Can Small Models + TTC Catch Up? (RQ1)
*Aggregate single-turn parity hides a sharp task-type reversal.* On the 393 single-turn tasks (Table 1), `Luna` (`84.5%`, $p=0.76$) and `Ember` (`82.3%`, $p=0.58$) with max reasoning and 8-turn self-repair statistically tie one-shot `Sol` (`83.7%`) at *4–6× lower cost* (`$0.0039` and `$0.0058` vs. `$0.0240`/task). Yet disaggregating by tier exposes two opposing regimes:
- *Tier 1 Algorithmic (`ContestForge` + `LiveCodeBench`, 169 tasks):* Every small-model configuration loses significantly (`Luna −8.3 pp`, 95% CI `[−13.0, −4.1]`, $p=0.001$; `Ember −7.2 pp`; `LFM −53.3 pp`).
- *Tier 2 Library & Scientific (`BigCodeBench-Hard` + `SciCode`, 144 tasks):* `Luna` *beats `Sol` by `+11.1 pp`* (`[+4.2, +18.1]`, $p=0.005$), driven by `BigCodeBench-Hard` (`66.2%` vs. `46.2%`). Removing `BigCodeBench-Hard` leaves `Luna` `4.2 pp` behind `Sol` on the remaining 313 tasks.

*Open-weight scaling (1.7B → 3.4B active) & Tier-4 Complexity Cliff.* `LFM3-1.7B` gains `+17.7 pp` from TTC (`32.2%` `none@1` → `49.9%` `high` `repair@8`), tying `Sol` on `EvalPlus` (`90.0%`, $p=1.00$, 4.3× cheaper) and reaching statistical parity on `BigCodeBench-Hard` (`41.2%` vs. `46.2%`, $p=0.53$, 2.6× cheaper), but stays `33.8 pp` behind overall. Moving from 1.7B dense to *3.0B–3.4B active MoE* yields a dramatic leap (Figure 1, right): on the strictly matched 240-task Core-3 suite (`EvalPlus` + `BigCodeBench` + `LiveCodeBench`), `Qwen4-35B-A3B` (`low@4`: `73.3%`, oracle `77.5%`, `$0.0033`/task) and `Inkling-2-Mini` (`low@4`: `73.3%`, oracle `78.8%`, `$0.0016`/task, *6.3× cheaper than `Sol`*) approach `Sol` (`77.5%`, `$0.0103`/task) at $1.25–1.47 times 10^(14)$ active FLOPs/task. `Inkling-2-Mini` even exceeds `Sol` on `EvalPlus` (`93.8%`) and `BigCodeBench-Hard` (`50.0%`).

*Yet on Tier 3–4 Docker agents (Figure 2B), every small model hits a cliff.* `Sol` solves `26.7%–65.0%` in one rollout, while `Luna`/`Ember` drop to `0%–25.8%` even at $N=4$, and *both* open-weight models score *0.0%* (`LFM3` 0/200 across all 3 suites; `Inkling-2` 0/80 on `MaxxBench`, despite 0 tool-format errors and 87.8% prompt-cache hits). Extra rollouts amplify existing capability; they cannot create long-horizon repository planning from scratch.

#place(
  top + center,
  scope: "parent",
  float: true,
  figure(
    image("../figures/fig2_flops_pareto.png", width: 96%),
    caption: [Active-Parameter FLOPs Pareto across open-weight scales (1.7B dense vs. 3.0B MoE vs. 3.4B looped MoE) on strictly matched cohorts: (A) all 5 single-turn benchmarks (393 tasks) and (B) Core-3 (240 tasks).]
  )
)

== Thinking vs. Running Code & Repair vs. Parallel (RQ2)
*Reasoning fixes algorithms; execution feedback fixes libraries.* Figure 3A illustrates a clean double dissociation on `Luna`: raising reasoning from `none → max` at $N=1$ boosts `ContestForge` by *`+44.7 pp`* (`45.5% → 90.2%`) while giving *`−0.2 pp`* on `BigCodeBench-Hard` (`43.0% → 42.8%`) despite spending 10× more reasoning tokens. Conversely, 8-turn self-repair without reasoning adds *`+13.7 pp`* on `BigCodeBench-Hard` (`+18.8 pp` with `max` reasoning), because tracebacks pinpoint library API mismatches that pure reasoning cannot guess. `Ember` replicates this split (`+0.5 pp` from reasoning vs. `+10–15 pp` from repair on `BigCodeBench`).

*Overthinking collapse on unbounded depth.* On `Inkling-2-Mini`, unbounded `high` reasoning degrades `SciCode` (`23.5%`) and `ContestForge` (`15.2%`) via reasoning-loop truncations, whereas bounded `low` reasoning achieves `48.4%` and `31.7%` (`59.4%` and `45.9%` at $N=4$)—a clear reversal where parallel *width* beats unbounded *depth* (Figure 2A). Notably, execution feedback in `high` repair breaks `Inkling-2` out of reasoning loops on `SciCode` (`23.5% → 57.8%`).

*Self-repair Pareto-dominates parallel Best-of-$N$ on every model.* At matched budget $N=4$ across 393 single-turn tasks, sequential repair beats parallel sampling for `Luna max` (`83.7%` vs. `79.7%`, `+4.03 pp`, $p=0.0015$), `LFM none` (`42.7%` vs. `39.7%`, `+3.07 pp`, $p=0.037$), `Ember max` (`83.1%` vs. `81.0%`, `+2.15 pp`, $p=0.055$, $n=379$), `Inkling-2 high` (`58.8%` vs. `56.7%`, `+2.10 pp`, $p=0.18$), and `LFM high` (`48.9%` vs. `47.1%`, `+1.78 pp`, $p=0.21$). Because repair halts on the first visible pass (`1.2–1.3` mean turns for `Luna`/`Ember`; `1.7–2.2` for `LFM`/`Inkling-2`), it is *1.9×–3.1× cheaper* than parallel sampling. The trade-off is wall-clock latency (`119.5s` for tied `Luna` repair vs. `48s` for `Sol`).

#place(
  top + center,
  scope: "parent",
  float: true,
  figure(
    image("../figures/fig6_width_vs_depth_and_tiers.png", width: 96%),
    caption: [(A) Width ($N$) vs. Depth (reasoning effort) on matched 393 single-turn tasks. (B) Four-tier complexity cliff comparing best Small + TTC against frontier `GPT-6.2 Sol` (N/A = `Inkling-2` not run on Tier 3 Terminal-Bench).]
  )
)

== Error Survival, False-Pass Pollution & Simpson's Paradox
Across *28,800* labeled failed attempts (deterministic Layer-1 execution tags + Layer-2 `gpt-6.2-sol` semantic judge), Table 2 shows what survives TTC on `Luna (none)`: runtime crashes drop `3×` (`10.0% → 3.3%`) and logic bugs fall (`25.0% → 15.8%`), whereas *misunderstood specifications* barely budge (`13.1% → 11.5%`) and remain `Sol`'s largest failure mode (`47%` of `Sol` failures).

#figure(
  table(
    columns: (auto, auto, auto, auto),
    inset: 3.2pt,
    align: (left, right, right, right),
    stroke: (x, y) => if y == 0 { (top: 0.9pt, bottom: 0.6pt) } else if y == 4 { (bottom: 0.9pt) } else { none },
    [*Submitted-code error (%)*], [*1 try*], [*Best of 8*], [*Repair (8)*],
    [Runtime error (Layer 1)], [10.0], [7.0], [*3.3*],
    [Incorrect logic (Layer 2)], [25.0], [18.9], [*15.8*],
    [Misunderstood spec (Layer 2)], [13.1], [10.8], [11.5],
    [False pass (vis ✓, hid ✗)], [13.2], [19.2], [*24.7*],
  ),
  caption: [Residual error rates on 393 single-turn tasks (`Luna`, no reasoning; lower is better).]
)

*Weak visible tests drive false-pass overfitting and pollute cascades/ensembles.* Optimizing harder against sparse prompt examples nearly doubles `Luna`'s false-pass rate (`13.2% → 24.7%`). False passes explode as model capability drops: after 8 repair turns they reach `14.8%` (`Luna max`), `16.9%` (`Ember max`), and *`38.7%`* (`LFM high`) vs. `4.8%` for `Sol`; on `ContestForge` (`N=1`, max effort), false-pass rates are `0%` (`Sol`), `5.9%` (`Luna`), `10.8%` (`Ember`), and *`68.5%`* (`LFM`). Consequently, escalating to `Sol` only when visible tests fail *worsens* with more `LFM` tries (`64.8% → 54.2%`), and mixing 4 `LFM` candidates into 4 `Luna` candidates *drops `Luna` from `71.7%` to `61.7%`* (`−10.0 pp`) despite raising oracle accuracy to `79.9%`. Verification selectors (`CodeT`, clustering, listwise reranking) recover only `0.7–2.5 pp` above visible-test ranking; on `LFM none`, self-reranking adds `+0.1 pp` while external `rerank_luna` adds `+2.1 pp` for `$0.00024`/task (generator-verifier asymmetry).

*Refuting "Confident Consensus" via Simpson's Paradox.* Pooled over closed-model runs, specification errors appeared to exhibit higher failing-output agreement than logic errors (`66.4%` vs. `59.1%`, $p=0.0025$). Stratifying within each benchmark (Figure 3B) reveals a *Simpson's paradox*: specification errors cluster in `BigCodeBench-Hard` (where agreement is high for all errors) while logic errors cluster in `ContestForge` (where agreement is low). Within benchmarks, the gap vanishes (`+0.5 pp`, 95% CI `[−4.1, +5.3]`), reversing in 6 of 8 suites; across our full 28,800-label dataset (`632` spec vs. `886` logic groups), even the pooled difference disappears (`0.636` vs. `0.635`, $p=0.926$).

#place(
  top + center,
  scope: "parent",
  float: true,
  figure(
    grid(
      columns: (1fr, 1fr),
      gutter: 8pt,
      image("../analysis_part2/figures/fig_think_vs_repair.png", width: 100%),
      image("../analysis_part2/figures/fig_consensus_simpson.png", width: 100%),
    ),
    caption: [(A) Reasoning (`none → max`, blue) vs. 8-turn self-repair without reasoning (orange) on `Luna`: thinking fixes algorithms while execution feedback fixes library code. (B) Simpson's paradox in failing-candidate consensus: pooled spec-misread agreement looks higher, but vanishes inside 6 of 8 benchmarks.]
  )
)

= Discussion & Limitations
Our findings align with Brown et al. (2024) on the generation-vs-selection gap, Snell et al. (2024) on difficulty-dependent TTC returns, and Liu et al. (2023) on weak test suites. Two contrasts stand out: unlike Olausson et al. (2024), our self-repair is the *cheapest* TTC lever because it uses real execution tracebacks and early-stops on visible pass (echoing S\*, Li et al., 2025); unlike CodeT's `+18.8 pp` gain over random choice, our selectors add `0.7–2.5 pp` because our baseline already filters by real visible tests.

*Limitations.* (1) The comparison is asymmetric: `Sol` received one attempt without execution feedback. (2) Layer-2 semantic error labels come from `gpt-6.2-sol` (one of the evaluated models) without human double-annotation. (3) Closed anchors have undisclosed parameter counts (excluded from FLOPs Pareto), and `EvalPlus` is widely considered saturated/potentially contaminated. (4) Docker suites are small (15–20 tasks each), and extended open-weight runs (`Inkling-2-Mini` and `Qwen4-35B-A3B`) omit Terminal-Bench and verification selectors due to compute/time constraints. (5) Independent re-runs of the same recipe vary by `~1 pp` overall and up to `4.7 pp` on single 80-task benchmarks.

= Team Contributions & Responsible AI
*Contributions.* *Nihad Gurbanov* designed the 8-benchmark evaluation harness, Modal H100 vLLM serving, isolated Docker agent runner, all 6-model execution runs (`28,270` attempts + `28,800` error labels), offline bootstrap/FLOPs pipeline, and cross-model Pareto figures. *Amir Hamidullin* authored Sections 1–3 (introduction, literature synthesis, experimental design), paired repair verification scripts, and defense Q&A notes (`docs/test-guided-repair/`). *Pavel Popov* conducted the 27-round statistical and red-team error analysis (`analysis_part2/`), identified the task-type reversal, double dissociation, and Simpson's paradox in consensus, and authored Sections 4–5.

*Responsible AI Usage.* Generative AI coding assistants were used to help engineer the evaluation harness, benchmark adapters, Docker runners, and plotting utilities. All experimental configurations, raw execution logs, paired bootstrap statistics, and written claims were independently verified by the authors, who take full responsibility for the work.

= References
#set text(size: 7.5pt)
#set par(leading: 0.42em, spacing: 0.3em)
- Brown, B., et al. (2024). *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling.* arXiv:2407.21787.
- Chen, B., et al. (2022). *CodeT: Code Generation with Generated Tests.* ICLR 2023. arXiv:2207.10397.
- He, Y., et al. (2026). *The Verification Trap.* EMNLP 2026.
- Jain, N., et al. (2024). *LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs for Code.* ICLR 2025.
- Li, D., et al. (2025). *S\*: Test Time Scaling for Code Generation.* Findings of EMNLP 2025. arXiv:2502.14382.
- Liu, J., et al. (2023). *Is Your Code Generated by ChatGPT Really Correct?* NeurIPS 2023 (EvalPlus).
- Olausson, T. X., et al. (2024). *Is Self-Repair a Silver Bullet for Code Generation?* ICLR 2024. arXiv:2306.09896.
- Snell, C., et al. (2024). *Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters.* ICLR 2025.
- Zhuo, T. Y., et al. (2024). *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls.* ICLR 2025.
