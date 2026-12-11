# Experiment Architecture & Research Spec
**Working Title:** *When Does Trying Harder Beat Thinking Bigger? Test-Time Compute Scaling, Selection Bottlenecks, and Failure Dynamics Across Small Coding Models*

> **Status:** Spec v1.0 — All 9 Design Levers Locked (2026-12-10)  
> **Project Workspace:** `/Users/tyrell/Projects/hse/ttc-coding-study/`  
> **Course Proposal Alignment:** Compares small coding models against a single attempt by a larger model across correctness and computational cost using separate hidden tests, with structured error analysis (*syntax*, *incorrect logic*, *misunderstanding the specification*).  
> **VKR Synergy:** Tier 4 (`MaxxBench` in `Pier`) + `gpt-6-luna` / `gpt-6.2-sol` + offline hybrid escalation directly reuse/produce pilot artifacts for [vkr-design-spec.md](file:///Users/tyrell/Projects/hse/vkr-design-spec.md).

---

## 1. Central Research Questions (Why This Project Is Exceptional)

Rather than a flat *"Best-of-N helps small models"* benchmark dump, the experiment answers **five sharp empirical questions** along a single coherent arc:

1. **RQ1 — Realism & Contamination Ladder:** How far does Small × $N$ catch up to a full-power Large model (`gpt-6.2-sol @ xhigh`) across a 4-tier complexity ladder — from classic/leaked functions (`EvalPlus`) to strictly post-cutoff contests (`AtCoder Oct–Dec 2026`), fresh scientific/library specs (`SciCode-Verified`, `BigCodeBench-Hard`), and real terminal/repo agents (`Terminal-Bench 3.0`, `Terminal-Bench-Science`, `MaxxBench`)?
2. **RQ2 — Spend Strategy (Width vs. Depth vs. Feedback vs. Escalation):** At matched compute/dollar cost, which scaling axis wins: **Parallel Width** (Best-of-$N$ at min reasoning), **Reasoning Depth** (max reasoning effort), **Sequential Self-Repair** (iterative visible-test debugging), **Heterogeneous Multi-Model Best-of-$N$** (mixing small families), or **Hybrid Escalation** (small tries → fallback to Sol on zero-pass)?
3. **RQ3 — Generation Gap vs. Selection Bottleneck:** When Small × $N$ loses to Large × 1, is it because the small model failed to *generate* a valid solution (`Oracle@N`), or because visible tests failed to *select* it (`Selected@N`)? How much of the selection gap is recovered by **self-generated assertions**, **input-only behavioral clustering**, **listwise LLM reranking**, and **visible-test bandwidth** (`0, 1, 2, all` tests)?
4. **RQ4 — Economic & Physical Cost Frontier:** How do the approaches compare across **three honest cost lenses** — Dollar Cost (`$`, including cached input tokens and all verifier/judge tokens), **Active-Parameter FLOPs** (for open-weight models, `1.7B` → `16B` active), and **Wall-Clock Latency** (parallel vs. sequential)?
5. **RQ5 — Failure Survival & Confident Wrongness:** Tracking a strict two-layer error taxonomy across $N = 1 \to 8$ and Parallel vs. Repair, which failures vanish (`syntax`, minor `logic`) vs. flatline (`misunderstanding the specification`, `test overfitting / False-Pass`) — and do spec misunderstandings trigger **high consensus on the same wrong answer**?

---

## 2. Locked Decisions Across All 9 Levers

### Lever 1 — 8-Benchmark, 4-Tier Complexity Ladder
All benchmarks emit into **one unified JSONL log schema** across only **two execution backends** (Python sandbox + Harbor/Pier Docker).

| Tier | Regime | Benchmark | Freshness / Source | Visible Tests (Selector) | Hidden Tests (Final Eval) | Max $N$ |
|---|---|---|---|---|---|---:|
| **Tier 0** | Classic / Leaked Control | `EvalPlus` (`HumanEval+` + `MBPP+`) | May 2024 *(intentional leaked control)* | Built-in `base` tests | Built-in 80× `plus` tests | 8 |
| **Tier 1** | Algorithmic (Post-Cutoff & Known) | `ContestForge` (Nov 2026) | **Nov 19, 2026** (`eventvoid/ContestForge`, MIT, `solves==4`, `rating<=2000`, 89 tasks; replaces gated `atcoder_abc_contests`) | Public `examples` | Full hidden `tests` (`small`/`edge`/`med`/`max`) | 8 |
| **Tier 1** | Algorithmic (Known Name) | `LiveCodeBench` (`medium`/`hard`) | `livecodebench/code_generation_lite` | Native `public_test_cases` | Native `private_test_cases` | 8 |
| **Tier 2** | Practical Libraries | `BigCodeBench-Hard` | `bigcode/bigcodebench-hard` | Offline compare: `1–2` docstring/simple tests **vs.** `0` visible | Held-out full unit suite | 8 |
| **Tier 2** | Scientific Coding | `SciCode-Verified` | **Nov 11, 2026** (`shhu2001/SciCode-Verified`) | Offline compare: `1–2` simple tests **vs.** `0` visible | Held-out verified unit suite | 8 |
| **Tier 3** | AA v5 Terminal / Science | `Terminal-Bench 3.0` | **Aug 2026** (`harborframework/terminal-bench-3.0`) | In-container self-checks / existing checks | Harbor verifier (`tests/`) | 4 |
| **Tier 3** | AA v5.0.2 Science/Coding | `Terminal-Bench-Science` | **Dec 9, 2026** (`harborframework/terminal-bench-science-lfs`) | In-container self-checks / existing checks | Harbor verifier (`tests/`) | 4 |
| **Tier 4** | Mutated Multi-File Repos (VKR) | `MaxxBench` (`Pier`) | `unlap-labs/maxxbench` *(anti-leak mutations)* | Existing repo test suite inside container | Hidden `Pier` verifier (`tests/`) | 4 |

*(Exact per-benchmark task counts sized during Stage 1 calibration so Stage 1 runs fast and informs exact Stage 2–3 budgets.)*

---

### Lever 2 — 9-Model Roster & Staged Cost-Safe Rollout

| Stage | Provider | Model ID | Weight Class (Total / Active) | AA-II v5 | List Price (`$/1M` in/out) | Out-of-Pocket |
|---|---|---|---|---:|---:|---:|
| **Stage 1** | Redivo AI | `gpt-6-luna` | Closed Small Tier | 27.9 | `$0.10 / $0.50` | **`$0`** |
| **Stage 1** | Redivo AI | `gpt-6.2-sol` *(Large Ref, $N=1$)* | Closed Large Workhorse | 57.3 | `$2.00 / $10.00` | **`$0`** |
| **Stage 2** | OpenCode Go | `muse-ember-1.1-free` | Closed Small Tier (Meta) | 40.8 | Imputed `$0.10 / $0.50`* | **`$0`** |
| **Stage 2** | OpenCode Go | `hy4-flash` | Open MoE **220B / 12B** | 24.3 | `$0.07 / $0.28` (`$100` Go lim) | **`$0`** |
| **Stage 2** | OpenCode Go | `deepseek-v4.1-flash-1017` | Open CED-MoE **748B / 8B in, 16B out** | 32.4 | `$0.15 / $0.60` (`$100` Go lim) | **`$0`** |
| **Stage 2** | OpenRouter | `recursive/flint-v1.1:free` | Open MoE **39.8B / 2.5B** | — | Imputed `$0.03 / $0.15`* | **`$0`** |
| **Stage 2** | OpenRouter | `liquid/lfm-3-1.7b` (`:free` → paid) | Compact Edge **1.7B** | — | `$0.08 / $0.20` (`:free` first) | **`$0`–`$1`** |
| **Stage 3** | OpenRouter | `qwen/qwen4-35b-a3b` | Open MoE **35B / 3B** | 24.7 | `$0.024 / $0.144` | **Gated on Stage 1** |
| **Stage 3** | OpenRouter | `thinkingmachines/inkling-2-mini` | Open Looped MoE **26.4B / 3.4B** | 20.1 | `$0.060 / $0.240` (`:tee` `$0.024/$0.097`) | **Gated on Stage 1** |

\* *Promo-free models are plotted on the Dollar Pareto chart with open markers at their real-world tier-equivalent price + explicit footnote (`meta/muse-ember` paid tier for Muse Ember 1.1; 3B-active MoE tier for Flint 1.1), while Flint 1.1 uses exact verified active FLOPs on the Compute chart.*

**Staged Rollout Gate:**
1. **Stage 1 (`$0`, Redivo):** Run full 8-benchmark suite on `gpt-6-luna` (min & max effort) + `gpt-6.2-sol` (`xhigh`, $N=1$) → produces exact measured token counts, validates every harness, and generates exact Go quota + OpenRouter `$` projections.
2. **Stage 2 (`$0` quota, Go + `:free`):** Run Go & `:free` models calibrated to fit inside Go's 5-hour (20%) / weekly (50%) allowance windows.
3. **Stage 3 (Paid OpenRouter):** User reviews exact `$` projection from Stage 1 and approves scope/budget cap before running `qwen4-35b-a3b` and `inkling-2-mini` (enforced by a hard `$` kill-switch in the runner).

---

### Lever 3 — Compute Allocation Strategies
1. **Parallel Best-of-$N$:** $N \in \{1, 2, 4, 8\}$ independent attempts on single-turn tiers (Tiers 0–2); $N \in \{1, 2, 4\}$ independent multi-turn rollouts on Harbor/Pier tiers (Tiers 3–4).
2. **Sequential Self-Repair (Single-Turn Tiers 0–2):** Up to $N = 8$ sequential turns (`attempt → run visible tests → feed back error → repair`) for matched-budget comparison against Parallel Best-of-$N$. *(On Tiers 3–4, each single rollout already performs multi-turn iterative debugging inside Docker.)*
3. **Hybrid Escalation (`$0` offline):** Try small model $k \in \{1, 2, 4, 8\}$ times; if **zero** candidates pass all visible tests, escalate to `gpt-6.2-sol` (`N=1, xhigh`). Computed 100% offline from saved runs.

---

### Lever 4 — Selectors & Verification Protocol
Four selectors compared side-by-side on the **exact same saved candidate pools**:
1. **Naive Visible-Test Ranking (Baseline):** Highest visible-test pass rate; ties scored via **exact expected accuracy under uniform random tie-breaking** (eliminates ordering-luck noise).
2. **Full Self-Generated Assertions (`CodeT`-style):** Model generates tricky edge-case tests (`input + expected output`); candidates ranked by visible pass + dual-agreement across generated assertions.
3. **Input-Only Behavioral Clustering (`$0` offline from #2):** Uses the **exact same generated inputs**, ignores expected outputs, executes all tied candidates, and selects from the largest identical-output cluster (majority vote on execution behavior — immune to bad mental math in tiny models).
4. **Listwise LLM Reranker:** Shows all tied candidates side-by-side in **randomized order** alongside visible-test execution traces, asking the verifier to choose the single best spec-compliant solution.

- **Verifier Identity (both evaluated):**
  - **Self-Verification:** Exact same small model writes synthetic tests & runs listwise reranking.
  - **Fixed Cheap Verifier:** `gpt-6-luna` (`$0` on Redivo) acts as uniform test-writer & listwise judge across all small models.
  - *Strict Cost Rule:* All test-generation and judge tokens are included in each selector's total cost.
- **Zero-Pass Fallback:** For Best-of-$N$, pick the candidate with the highest partial visible-test pass rate; simultaneously flag `zero-pass` as the escalation trigger for offline Hybrid Escalation.
- **Tiers 3–4 (Harbor/Pier) Selection:** Repo/container test outcomes + patch-level listwise reranker & diff consistency across the 4 rollouts.
- **`BigCodeBench-Hard` & `SciCode-Verified` Visible/Hidden Split:** Compare **both offline** — (a) `1–2` docstring/simple tests visible + rest hidden vs. (b) `0` visible tests (pure self-generated testing).

---

### Lever 5 — Cost Lenses & Headline Diagnostics
- **3 Cost Axes (all derived from unified logs):**
  1. **Dollar Pareto (`$`):** Official list prices with exact `cached_input_tokens` discounts + verifier tokens.
  2. **Active-Parameter FLOPs (`2 × active_params × tokens`):** True physical compute across all open-weight models (`1.7B`, `2.5B`, `3B`, `3.4B`, `12B`, `8B/16B` active).
  3. **Wall-Clock Latency (s/task):** Parallel Best-of-$N$ vs. Sequential Self-Repair vs. Large × 1.
- **Headline Diagnostics:**
  - Hidden-test Pass Rate (`Selected@N`)
  - **Generation vs. Selection Gap** (`Oracle@N` vs. `Selected@N`)
  - **False-Pass / Test Overfitting Rate** (passed 100% visible → failed hidden, tracked across $N$ and Parallel vs. Repair)
  - **Paired Bootstrap 95% CIs + paired significance tests** vs. `gpt-6.2-sol`

---

### Lever 6 — Diversity Strategy
- **Sampling Temperature:** Fixed `T = 0.7` for all small-model parallel Best-of-$N$ runs; `T = 0` (deterministic) for `gpt-6.2-sol` (`N=1`). *(No temperature sweep.)*
- **Heterogeneous Multi-Model Best-of-$N$ (`$0` offline):** Construct matched-budget mixed pools (e.g., `2 tries × 4 different small model families`) and pass them through the exact same selectors to test whether cross-family diversity beats homogeneous `8 × 1` sampling.
- **Prompt Diversity (Stage 1 `gpt-6-luna` only, `$0`):** Compare identical prompts vs. diversified prompts (explicit constraint/edge-case checklist + distinct algorithm framings) to test direct mitigation of *misunderstanding the specification*.

---

### Lever 7 — Visible-Test Bandwidth & Self-Repair Feedback
- **Per-Test Logging + Offline Bandwidth Sweep (`$0`):** Log pass/fail for every candidate against **every individual visible test**, enabling an offline sweep over `0`, `1`, `2`, and `all` visible tests.
- **Sequential Self-Repair Feedback:** Standard realistic developer feedback across all models (failing input, expected vs. actual output, full Python traceback).

---

### Lever 8 — Reasoning Effort (Width × Depth Grid) & Token Budgets
- **Large Reference (`gpt-6.2-sol`, $N=1$):** **`xhigh`** reasoning effort (strongest un-nerfed anchor).
- **Small Models:** Run at **BOTH minimum AND maximum** supported reasoning effort levels with **no artificial token caps** — automatically producing the full **Width ($N$) × Depth (`min` vs. `max` reasoning)** grid.
- **Safety Gate:** Stage 1 (`gpt-6-luna` on Redivo) measures real uncapped `max`-effort token distributions first, informing exact quota/cost projections before Stages 2–3 execute.

---

### Lever 9 — Two-Layer Error Taxonomy & Confident Consensus
- **Layer 1 (100% Automatic Execution Tag):** `Syntax/Parse Error` · `Runtime Exception` · `Timeout/TLE` · `Wrong Output` · `Tool/Format Error` (agentic).
- **Layer 2 (Semantic Root-Cause Tag):** `Incorrect Logic / Algorithm` vs. `Misunderstanding the Specification` — plus automatic `False-Pass / Test Overfitting` flag. Tracked dynamically across $N = 1 \to 8$ and Parallel vs. Sequential Self-Repair.
- **Labeling Judge:** Single frontier judge (**`gpt-6.2-sol`**, `$0` on Redivo) via strict structured JSON rubric (receives problem spec, model code, failing hidden test, and trace); no manual audit.
- **Confident Consensus Analysis (`$0` offline):** Measure output-behavior agreement across the $N$ candidates conditioned on error type — testing whether `Misunderstanding the Specification` produces high consensus on the *same wrong answer* while `Incorrect Logic` scatters.

---

## 3. Unified System Architecture (Zero Duplication)

```text
ttc-coding-study/
├── EXPERIMENT_SPEC.md          # This spec (single source of truth)
├── configs/
│   ├── models.yaml             # 9 models: provider, endpoint, exact params, list pricing, min/max effort
│   └── benchmarks.yaml         # 8 benchmarks: HF/Harbor sources, splits, task budgets, timeouts
├── providers/
│   └── client.py               # Unified async client: Redivo AI, OpenCode Go (+ x-opencode-session), OpenRouter (+ hard $ kill-switch)
├── benchmarks/
│   ├── single_turn/            # EvalPlus, AtCoder-2026, LiveCodeBench, BigCodeBench-Hard, SciCode-Verified
│   └── harbor_pier/            # Unified Harbor/Pier adapter: Terminal-Bench 3.0, Terminal-Bench-Science, MaxxBench
├── runners/
│   ├── run_parallel.py         # Parallel Best-of-N (min & max reasoning) + Stage-1 prompt diversity
│   ├── run_repair.py           # Sequential Self-Repair (realistic traceback/diff feedback)
│   └── run_selectors.py        # Self-generated tests + Listwise LLM reranker (self & fixed Luna)
├── analysis/
│   ├── evaluate_offline.py     # Exact expected tie-break, CodeT, input-only clustering, bandwidth sweep, multi-model ensemble, hybrid escalation
│   ├── label_errors.py         # Layer 1 auto tags + Layer 2 gpt-6.2-sol rubric judge + confident-consensus metric
│   └── make_figures.py         # Dollar Pareto, Active-FLOPs Pareto, Latency, Selection Gap, Error Survival, Overfitting curves
└── data/                       # Resumable append-only JSONL logs per (stage, benchmark, model, effort, mode)
```

### Unified Candidate Log Schema (1 JSON record per attempt)
Every benchmark and runner writes the same core fields so all offline analysis runs identically across tiers:
- `task_id`, `benchmark`, `tier`, `model_id`, `provider`, `reasoning_effort`, `mode` (`parallel` | `repair` | `prompt_div`)
- `attempt_idx` (or `turn_idx`), `code_or_patch`, `reasoning_text`
- `usage`: `prompt_tokens`, `cached_tokens`, `completion_tokens`, `reasoning_tokens`, `latency_s`, `list_cost_usd`, `actual_spend_usd`, `active_flops`
- `visible_results`: per-test list `[bool, ...]` + `pass_rate` + `stdout/stderr/trace`
- `hidden_results`: `passed_all` (`bool`) + `pass_rate` + `exec_tag` (Layer 1) + `first_fail_trace`
