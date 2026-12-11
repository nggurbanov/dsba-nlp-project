# Findings from the analysis rounds — final ranked list (phase 1 + phase 2)

Source: aggregated results in `data/pack_v1` only. Every number comes from a script in `rounds/round_N.py`.
Labels: [fact] = computed from the data, [conclusion] = reasonable conclusion, [guess] = needs raw logs.
Status: **NEW** = phase 2. **KEEP / WEAKEN** = phase-1 finding after the red-team in Rounds 7–12. Dropped items are listed at the end.

---

## 1. NEW — "Parity" is a big win on library code plus a clear loss on algorithms

**Numbers** (`main_results.csv` paired columns; `round_14.py`, `round_21.py`):
- [fact] Luna@max repair ×8 vs Sol, by tier:
  - Tier 0: +1.2.
  - **Tier 1 (algorithms, 169 tasks): −8.3 [−13.0, −4.1], p=0.001.**
  - **Tier 2 (library + science, 144 tasks): +11.1 [+4.2, +18.1], p=0.005.**
  - Task-weighted, these give the overall +0.8.
- [fact] On Tier 1, **0 of 35** small-model configs reach parity. The best is −5.4 [−8.7, −2.5].
- [fact] Leave-one-benchmark-out, Luna@max repair ×8: dropping BigCodeBench gives **−4.2**; dropping any other benchmark gives +0.6 to +3.8. Ember@max repair ×4 without BigCodeBench: −3.9.
- [fact] BigCodeBench is Sol's weakest benchmark: 46.2% vs 85.9–98.9% on the other four.

---

## 2. KEEP — Thinking fixes algorithms; only running the code fixes library tasks

**Numbers** (`main_results.csv`; `round_3.py`, `round_7.py`; figure `figures/fig_think_vs_repair.png`). Both baselines are stated explicitly:
- [fact] **Thinking** = parallel N=1, Luna none → max.
  - ContestForge 45.5 → 90.2 (**+44.7**, CIs disjoint).
  - BigCodeBench 43.0 → 42.8 (**−0.2**, CIs [33, 53]) with ×10 reasoning tokens.
- [fact] **Repair** = inside the repair run, turn 1 → 8, Luna@none.
  - BigCodeBench 40.0 → 53.8 (**+13.7**).
  - ContestForge 43.8 → 64.0 (+20.2).
  - Luna@max on BigCodeBench: 47.5 → 66.2 (**+18.8**).
- [fact] "Thinking ≈ 0 on BigCodeBench" replicates: Ember low → max +0.5; Luna at N=8 45.0 → 45.2.
- [fact] On a single benchmark, separate runs of the same recipe differ by up to 4.7 pp. That noise covers the thinking deltas; the repair deltas are within one run, so it does not apply to them.

---

## 3. NEW — The parity config makes Sol's kinds of mistakes, but 3× more of its "passes" are fake

**Numbers** (`error_survival_closed.csv`, same 393 tasks; `round_18.py`, `round_22.py`):
- [fact] Luna@max repair ×8 vs Sol: logic 8.9 vs 8.7, misread 6.6 vs 7.6, runtime 2.5 vs 6.6. **False pass 14.8 vs 4.8%.**
- [fact] Sol has fewer false passes on 4 of 5 benchmarks: BigCodeBench 31.2 vs 11.2, LiveCodeBench 15.0 vs 1.2, SciCode 12.5 vs 4.7, ContestForge 6.7 vs 0.0. EvalPlus is a tie at ~8% for every model.
- [fact] Against Luna none ×1, **thinking is the only lever that lowers false passes** (−3.3 pp). Width raises them by +6.0, repair by +11.5. Thinking also cuts misreads the most (−3.9 vs −2.3 width, −1.7 repair).
- [fact] Misread becomes the largest share of what is left: 34% of failures (Luna none ×1) → 43% (parity config) → **47% (Sol)**.
- [fact] Docker: thinking cuts Luna's misreads from 53.4% to 21.0% of tasks (`round_20.py`).

---

## 4. NEW — Small models trade money for time; Sol is a bad buy on 3 of 5 benchmarks

**Numbers** (`main_results.csv`; `round_15.py`, `round_16.py`, `round_13.py`):
- [fact] Sol is **off the cost–accuracy Pareto front** on EvalPlus, BigCodeBench and SciCode. A cheaper small config matches or beats it there:
  - EvalPlus: Luna@none repair ×2, 91.2 vs 90.0, **30× cheaper**.
  - BigCodeBench: Luna@none repair ×2, 48.8 vs 46.2, **36×**.
  - SciCode: Luna@max repair ×2, 85.9 vs 85.9, **9×**.
- [fact] On ContestForge and LiveCodeBench no small config reaches Sol's accuracy: 98.9 and 96.2, against the best small 95.8 and 93.3.
- [fact] Repair is on every single-turn Pareto front.
- [fact] Latency on the same 393 tasks: Luna@max repair ×8 takes 123.9 s per task, Sol 47.8 s (**2.6× slower**). Per benchmark it is 1.8–4.3× slower, except EvalPlus (0.9×).
- [fact] Reasoning tokens, Luna@max vs Sol: 3.4× on ContestForge, 4.2× on LiveCodeBench.
- [conclusion] On Docker, "$ per solved task" flatters the small models ($0.20–0.35 vs Sol's $1.06–1.80), because they solve 3–30× fewer tasks. Report Docker as accuracy only.

---

## 5. KEEP — In Docker the cliff is half a selection cliff (and the smart selectors were never run there)

**Numbers** (`main_results.csv`, `error_survival_closed.csv`; `round_4.py`, `round_9.py`, `round_20.py`):
- [fact] Oracle@4 vs Selected@4 is ≫ in 6 of 6 Docker cells. MaxxBench: Ember 50.0 [30, 70] vs 25.8 [11.7, 40.8]; Luna 40.0 vs 20.4. Sol × 1 = 65.0 [45, 85].
- [fact] In-container checks pass about 85% of Ember@max rollouts at N=4. Fake share among visible passes is 83–100% at every bandwidth.
- [fact] Tool/format errors: Luna@max 20.0%, Ember@max 12.0%, Sol 4.0% of tasks. Width filters them out (Ember 12.0 → 4.0% at N=4), while OK rises only 12.5 → 14.3%.
- [conclusion] **The smart selectors were not run on Docker.** All 240 Docker smart-selector rows equal the naive rows in every column and have $0 verifier spend; all 594 single-turn N>1 rows have non-zero spend.

---

## 6. WEAKEN — Repair: one good second look; its win over parallel is a library-code effect

**Numbers** (`main_results.csv`, `repair_vs_parallel.csv`; `round_1.py`, `round_8.py`, `round_19.py`):
- [fact] Turn 2 gives 65–74% of the 1→8 gain pooled; 100% on EvalPlus, 50–100% on ContestForge, but only 25–67% on BigCodeBench, where later turns matter.
- [fact] Repair − parallel at the largest N, 20 cells:
  - better by > 2 pp in 7, all on BigCodeBench or SciCode;
  - tie in 10;
  - worse by > 2 pp in 3, all on ContestForge or LiveCodeBench.
  - The pooled +4.3 pp (Luna@max N=8, ≈16.8 tasks) ≈ BigCodeBench's +21.0 pp × 80 tasks ≈ 16.8 tasks.
- [fact] Repair is cheaper in **20 of 20** cells (1.6–7.7×).
- [fact] Corrected fake share of new visible passes over the repair run: **31–45%** pooled, 38–58% on BigCodeBench. At step 1→2 this is similar to parallel (e.g. BigCodeBench 48 vs 50%).
- [fact] Repair is as fast as parallel at equal N (0.96–1.05×), except on BigCodeBench (~2× slower).

---

## 7. KEEP — Escalate to the big model early or not at all; same-model repair is cheaper

**Numbers** (`hybrid_escalation.csv`, `repair_vs_parallel.csv`; `round_2.py`, `round_11.py`):
- [fact] Within one task set, hybrid accuracy never rises with k (4 of 4 series). Ember@low 78.6 → 78.4 while cost grows $0.0079 → $0.0191. Luna@none prompt-div 75.8 → 71.1.
- [fact] Lift from Sol shrinks from +5.4 to +0.3 pp (Ember@low). False pass rises 12.3 → 14.7% as zero-visible-pass falls 17.3 → 9.2%.
- [fact] Same model, same tasks:
  - Ember@low: hybrid 78.6 @ $0.0079 vs repair 78.9 @ $0.0031.
  - Luna@max (390 tasks): hybrid 80.3 @ $0.0253 vs repair 84.4 @ $0.0038.
  - Exception: Luna@none prompt-div k=1, 75.8 @ $0.0109 vs repair 72.8 @ $0.0011.

---

## 8. NEW + WEAKEN — Weak tests cap selection: more tests or more variety help only where tests agree with the hidden suite

**Numbers** (`bandwidth_sweep.csv`, `multimodel_ensemble.csv`, `prompt_diversity.csv`; `round_17.py`, `round_8.py`, `round_12.py`):
- [fact] 0 visible tests → Selected@N equals one-try accuracy: width buys nothing without a test signal.
- [fact] One test is enough on ContestForge and LiveCodeBench (71–77% of the gain). SciCode needs two: 1 test gives 34%, and fake|vis halves 24.4 → 12.7.
- [fact] BigCodeBench: even all visible tests leave **38% of visible-passing picks fake**. Docker: 83–100%.
- [fact] On BigCodeBench, about **8.6% of picks pass the hidden tests but fail the visible ones** (7.5–9.2 across configs).
- [fact] Variety does not raise the score. Adding 4 Luna candidates to Ember ×4: Selected 77.5 → 76.4 (Oracle 82.8 → 86.4). Prompt diversity: Selected −0.1 to −1.6 pp, Oracle only +1.5 at N=8.

---

## Method notes (for Limitations, not findings)

- **Run noise** (`round_10.py`). Two runs of the same recipe differ by ~1 pp pooled (393 tasks) but by 2–5 pp on a single benchmark (max 4.7), which is consistent with binomial noise. Cross-run per-benchmark differences under ~8 pp need a paired test. Selector comparisons are on the same candidate pool, so run noise does not apply to them; the phase-1 claim "selector gains ≈ noise" is withdrawn.
- **Effort labels are not comparable across models** (`round_13.py`). Ember's "low" already uses 764–6,694 reasoning tokens, while Luna's "none" uses 63–922. "Thinking helps Luna more than Ember" is a baseline artefact. In tokens, both follow a similar rising curve, with a model offset of up to +5 pp.
- **Task-set trap.** Repair exists only on 390–393 tasks, while "all" = 443 includes Docker. Never put a repair number next to a 443-task number.
- **Dropped in phase 2:** "smart selectors gain 0.0 on Docker" (they were not run); the phase-1 "stop precision 52% / 30% / 10%" (wrong formula); "repair games the visible exam more than parallel" (not supported).

## Only raw per-attempt logs can check these

1. Per-task paired CIs for the leave-one-benchmark-out deficit (−4.2 pp) and for the hybrid / ensemble comparisons.
2. Why ~9% of BigCodeBench picks fail visible tests but pass hidden ones: wrong docstring examples, or environment-dependent checks?
3. Layer-1 tags per benchmark for BigCodeBench-Hard (import, mock or API errors vs wrong output), to confirm "library-hard".
4. Turn-level repair traces: what turns a task green with a fake pass (special-casing visible inputs?).
5. Docker: run the smart selectors / a patch-level judge on the saved rollouts, and see whether Selected moves toward Oracle.
6. Which escalation-blocked tasks Sol would have solved (hybrid, per task).
7. Reasoning-token length of correct vs failed attempts: does a long think predict success or confusion?
8. A human audit of the Layer-2 labels (misread vs logic), since the judge is Sol itself.
