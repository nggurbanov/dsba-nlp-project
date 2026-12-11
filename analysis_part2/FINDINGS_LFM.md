# Findings — data/pack_lfm, three small models side by side (Luna, Ember, LFM-1.7B)

Ranked. Labels: [fact] = computed from the pack; [conclusion] = reasoning on top of facts; [guess] = needs raw logs.
Each number gives its script in `rounds_lfm/`. Data: `data/pack_lfm/eval_4model_8bench/`. Tiers are as in the data, not as in the README: T0 EvalPlus, T1 ContestForge + LiveCodeBench, T2 BigCodeBench + SciCode, T3 TB3 + TB-Science, T4 MaxxBench.
LFM dollar costs are not used for conclusions (provider `local_mlx`, pricing method unknown).

---

## 1. One pattern, three strengths: algorithms are lost by everyone, library code splits the models

- [fact] Repair ×8 at max effort vs Sol, paired (`round_1.py`).
  - **Tier 1 (algorithms):** every model loses significantly. Luna −8.3 [−13.0, −4.1]; Ember −7.2 [−12.0, −3.0]; LFM −53.3 [−60.4, −46.2]. Across all naive/repair configs, 0 of 49 (20 Luna, 15 Ember, 14 LFM) are not significantly worse than Sol.
  - **Tier 2 (libraries + science):** Luna +11.1 [+4.2, +18.1] (beats Sol); Ember +4.2 [−2.8, +11.9] (n.s.); LFM −29.9 [−39.6, −20.1].
  - **Tier 0 (EvalPlus, leaked control):** all three tie with Sol, including LFM (90.0 vs 90.0).
  - **All 393 single-turn tasks:** Luna 84.5 (+0.8, p=0.76), Ember 82.3 (−1.3, p=0.58, 390 tasks), LFM 49.9 (−33.8 [−39.2, −28.5]).
- [fact] BigCodeBench-Hard, LFM repair ×8: 41.2 vs 46.2, **p=0.53, CI [−16.2, +7.5]**. This is "not significantly different", not parity.
- [fact] Docker: LFM 0.0 on all three benchmarks at every config. Best Luna is 20.4, best Ember 25.8 (MaxxBench ×4); Sol 65.0.
- [conclusion] The closed small models (Luna, Ember) reach Sol overall because a library-code gain offsets an algorithm loss. The 1.7B open model reaches Sol only on the leaked control.

## 2. False passes grow as models get smaller: the visible tests stop working for the 1.7B model

- [fact] False-pass share of visible-passing picks (fp|vis), one try at max effort (`round_2.py`):

| Benchmark | Sol | Luna | Ember | LFM |
|---|---:|---:|---:|---:|
| ContestForge | 0.0 | 6.1 | 11.2 | **75.1** |
| LiveCodeBench | 1.3 | 10.0 | 4.9 | 35.2 |
| BigCodeBench | 22.5 | 36.6 | 36.5 | 48.9 |
| SciCode | 5.3 | 9.5 | 12.0 | 23.1 |

  EvalPlus is flat at 7.8–10.7 for all models.
- [fact] After repair ×8, false pass as % of tasks: Luna 14.8, Ember 16.9, **LFM 38.7** (393/390 tasks). On ContestForge it is **74.2%** for LFM vs 6.7% Luna, 11.5% Ember, 0.0% Sol.
- [fact] Thinking lowers LFM's fp|vis on the four non-saturated benchmarks (none → high: BigCodeBench 60.0 → 48.9, LiveCodeBench 43.4 → 35.2, ContestForge 80.1 → 75.1, SciCode 29.4 → 23.1).
- [conclusion] For LFM, passing the visible tests means little: on ContestForge 91% of tasks show a visible pass but only 22.8% are correct. Every method that trusts visible tests (selection, early-stop repair, escalation) is weakened in proportion.

## 3. Cascades to Sol: more small tries never help, and for LFM they hurt (false passes block escalation)

- [fact] Cascade accuracy vs k on a fixed task set (`round_5.py`):
  - Luna max (443): 75.9 → 74.5 (k=1 → 4).
  - Ember low (393): 78.6 → 78.4 (k=1 → 8).
  - **LFM none (393): 64.8 → 58.8 → 54.2.**
  - **LFM high (443): 58.4 → 56.0 → 54.1.**
- [fact] LFM none, k=1 → 4: its own accuracy +7.5 pp (32.2 → 39.7), its false passes **+12.4 pp** (21.5 → 33.9), escalations −19.8 pp (47.3 → 27.5%).
- [conclusion] Each extra LFM try more often produces a fake visible pass than a real solution. A fake pass cancels the call to Sol, so the cascade loses tasks Sol would have solved. For Luna/Ember, fakes and real solves roughly cancel (flat curve); for LFM, fakes dominate (falling curve). Best setting for every model: k = 1.

## 4. Think vs repair depends on model strength

- [fact] BigCodeBench, thinking gain (parallel N=1, min → max effort): Luna −0.2, Ember +0.5, **LFM +13.8** (14.1 → 27.8). Repair turn 1 → 8 helps all three: Luna +13.7 / +18.8, Ember +10.0 / +15.0, LFM +23.8 / +16.2 (min / max effort) (`round_3.py`).
- [fact] ContestForge thinking gain: Luna +44.7, Ember +11.8 (88/89 tasks), LFM +12.9. LFM reaches only 22.8% even with ~28k reasoning tokens per task.
- [fact] LFM needs the most repair turns: mean 2.24 (high) / 2.86 (none) at ×8, vs 1.25–1.31 for Luna max / Ember max. On SciCode it is 4.9–5.0 turns.
- [fact] SciCode LFM repair ×8: none 34.4 vs high 25.0. **Untested**: separate runs, no paired test in the data. [guess] Repair at high effort "overthinks"; needs per-task logs.
- [conclusion] "Thinking does not help library code" holds for models that already know the libraries (Luna, Ember). A 1.7B model gains from both levers, because it is weak at everything.

## 5. Repair vs parallel at equal N: significant for Luna and LFM@none, not for Ember; never worse

- [fact] Paired, `repair_vs_parallel.csv` (`round_4.py`):
  - Luna max N=4: +4.03 [+1.43, +6.59] p=0.0015; N=8 +4.32, p=0.0005.
  - Luna none N=4: +3.40, p=0.032.
  - LFM none N=4: **+3.07 [+0.30, +5.85] p=0.037**; N=2 +2.86, p=0.026.
  - LFM high N=4: +1.78, p=0.21.
  - Ember max N=4: +2.15, p=0.055 (379 tasks).
  - Ember low: n.s. at every N (+0.7 to +1.1).
- [fact] No configuration shows repair significantly worse at N ≥ 2. Repair uses 1.2–2.0 calls on average where parallel uses N. It raises false passes for every model (e.g. Ember low N=8: 14.7 → 20.6%).
- [conclusion] For all three models the defensible claim is "repair matches or beats parallel with far fewer model calls". "Repair is more accurate" is significant for Luna and for LFM without reasoning only.

---

## Not done (time box) and raw-log checks

- Skipped: Q5 selectors (self vs Luna judge), Q7 ensembles, Q8 Docker tokens / false passes for LFM, Q9. No figures.
- Needs raw logs: the SciCode none-vs-high repair gap for LFM (paired test); whether LFM's ContestForge false passes are hard-coded examples or wrong algorithms; which cascade tasks a fake pass blocked.
