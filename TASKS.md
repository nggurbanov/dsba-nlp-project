# Task Breakdown & Execution Plan
> **Target:** Complete all code + Stage 1–3 benchmark runs today (Dec 10) / overnight; leave tomorrow (Dec 11) for final charts, report polish, and presentation ahead of the Dec 12 deadline.  
> **Spec:** [EXPERIMENT_SPEC.md](file:///Users/tyrell/Projects/hse/ttc-coding-study/EXPERIMENT_SPEC.md)

---

## Locked Stage 1 Benchmark Sizing (Stages 2–3 Sized From Measured Stage 1 Cost)

| Tier | Benchmark | Stage 1 Tasks | Max $N$ | Backend |
|---|---|---:|---:|---|
| Tier 0 | `EvalPlus` (`HumanEval+`) | 80 (stratified) | 8 | Python sandbox (Mac) |
| Tier 1 | `ContestForge` (`eventvoid/ContestForge`, Nov 2026) | **All 89** (or 60) | 8 | Python sandbox (Mac) |
| Tier 1 | `LiveCodeBench` (`v6`, `medium`/`hard`) | 80 | 8 | Python sandbox (Mac) |
| Tier 2 | `BigCodeBench-Hard` | 80 (or full 148) | 8 | Python sandbox (Mac) |
| Tier 2 | `SciCode-Verified` | **All 64** | 8 | Python sandbox (Mac) |
| Tier 3 | `Terminal-Bench 3.0` | 20 | 4 | Harbor / Pier Docker (**`cachy-beef`**) |
| Tier 3 | `Terminal-Bench-Science` | 20 | 4 | Harbor / Pier Docker (**`cachy-beef`**) |
| Tier 4 | `MaxxBench` (VKR held-out test!) | **All 89** | 4 | Harbor / Pier Docker (**`cachy-beef`**) |

**Stage 1 Total:** ~360 single-turn tasks + 129 agentic Docker tasks on `cachy-beef` (`$0` on Redivo AI).

---

## Workstreams (1–4 Build in Parallel via Subagents in ~30–45 min)

### WS1 — Core Infrastructure & Unified Provider Client *(Agent 1)*
- [ ] Create `configs/models.yaml` (all 9 models, endpoints, exact total/active params, official/imputed list prices, min/max reasoning params) and `configs/benchmarks.yaml`.
- [ ] Build `providers/client.py`: async OpenAI-compatible client supporting Redivo AI, OpenCode Go (proper `User-Agent` + `x-opencode-session`), and OpenRouter (hard `$` kill-switch + `:free` handling), with retries, rate-limit backoff, exact token/cache/FLOPs/latency accounting, and resumable append-only JSONL logging.
- [ ] Verify live connectivity on 1 cheap test call per provider (Redivo, OpenCode Go, OpenRouter).

### WS2 — Single-Turn Benchmark Adapters & Sandboxed Runners *(Agents 2 & 3)*
- [ ] `benchmarks/single_turn/evalplus_adapter.py` (`HumanEval+` + `MBPP+`, native `base` vs `plus`).
- [ ] `benchmarks/single_turn/atcoder_adapter.py` (`Nan-Do/atcoder_abc_contests`, strictly Oct–Dec 2026 filter, public vs hidden stdin/stdout).
- [ ] `benchmarks/single_turn/lcb_adapter.py` (`livecodebench/code_generation_lite`, `medium`/`hard`, native `public` vs `private`).
- [ ] `benchmarks/single_turn/bigcodebench_adapter.py` (`bigcode/bigcodebench-hard`, per-test runner supporting both `1–2` visible and `0` visible offline).
- [ ] `benchmarks/single_turn/scicode_adapter.py` (`shhu2001/SciCode-Verified`, per-test runner supporting both `1–2` visible and `0` visible offline).
- [ ] Shared isolated subprocess sandbox (`timeout`, memory limits, per-test `[bool, ...]` capture, Layer-1 auto execution tags).
- [ ] 2-task smoke test passing on every single-turn benchmark.

### WS3 — Unified Harbor / Pier Agentic Adapter *(Agent 4)*
- [ ] Verify Docker host (local Mac or x86 Linux workstation / Modal) and install/check `Pier` / `Harbor`.
- [ ] `benchmarks/harbor_pier/adapter.py`: unified runner for `Terminal-Bench 3.0`, `Terminal-Bench-Science`, and `MaxxBench` emitting the exact same JSONL candidate schema (repo/container visible check + hidden Harbor verifier + git diff/trajectory + cached token stats).
- [ ] 1-task smoke test passing on each Harbor/Pier benchmark.

### WS4 — Experiment Runners & Selectors *(Agent 5)*
- [ ] `runners/run_parallel.py`: Parallel Best-of-$N$ (`T=0.7` small min & max reasoning, `T=0` Sol `xhigh`, plus Stage 1 prompt-diversity mode on `gpt-6-luna`).
- [ ] `runners/run_repair.py`: Sequential Self-Repair up to `N=8` turns on single-turn tiers with realistic developer feedback (failing input, expected vs actual output, traceback).
- [ ] `runners/run_selectors.py`: Synthetic test generator (`input + expected output`) + randomized listwise LLM reranker (run for both self-verifier and fixed `gpt-6-luna` verifier, logging all verifier tokens).

### WS5 — Staged Execution *(Tonight / Overnight)*
- [ ] **Stage 1 (`$0`, Redivo):** Full 8-benchmark suite on `gpt-6-luna` (min & max effort, parallel + repair + prompt diversity) + `gpt-6.2-sol` (`xhigh`, $N=1$).
- [ ] **Cost & Quota Gate:** Run cost projector on Stage 1 measured token usage → confirm Go 5-hour/weekly headroom and exact OpenRouter `$` estimate for Stages 2 & 3.
- [ ] **Stage 2 (`$0` quota, Go + `:free`):** Run `muse-ember-1.1-free`, `hy4-flash`, `deepseek-v4.1-flash-1017`, `flint-v1.1:free`, `lfm-3-1.7b`.
- [ ] **Stage 3 (Paid OpenRouter, after approval):** Run `qwen4-35b-a3b` & `inkling-2-mini` under hard `$` cap.

### WS6 — Offline Analysis, Error Labeling & Presentation Pack *(Late Tonight / Tomorrow)*
- [ ] `analysis/evaluate_offline.py`: Exact expected tie-break, CodeT assertions, input-only clustering, listwise reranker, visible-test bandwidth sweep (`0/1/2/all`), heterogeneous multi-model Best-of-8, offline hybrid escalation curve, Oracle vs Selected gap, False-Pass rate, paired bootstrap 95% CIs.
- [ ] `analysis/label_errors.py`: Layer-1 auto tags + Layer-2 `gpt-6.2-sol` structured JSON rubric judge (`Logic` vs `Spec Misread`) + confident-consensus check across $N$.
- [ ] `analysis/make_figures.py`: Publication-grade plots (Dollar Pareto, Active-FLOPs Pareto, Latency, Selection Gap, Error Survival across $N$, Test Overfitting, Multi-Model & Width-vs-Depth).
- [ ] **Teammate Handoff (Tomorrow):** Combine active teammate's Related Work + our clean CSV/JSON/figures for the presentation teammate to build final slides & report.
