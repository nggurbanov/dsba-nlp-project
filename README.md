# When Does Test-Time Compute Beat Scale in Code Generation?

**HSE DSBA — Applied NLP Course Project (2026)**

A controlled empirical study comparing **small coding models + Test-Time Compute (TTC)** (parallel Best-of-$N$, sequential execution-guided self-repair, verification selectors, and an LLM-judged failure taxonomy) against a single high-effort attempt by a **large frontier reference model** across an **8-benchmark, 4-tier complexity ladder** spanning single-function synthesis, library-heavy engineering, competitive algorithms, scientific computing, and multi-file Docker repository tasks.

---

## Core Research Questions

1. **RQ1 — Small + TTC vs. Large Frontier & The Complexity Cliff:**
   At matched dollar and active-FLOPs budgets, when do small models (1.7B dense, 3.0B–3.4B active open MoE, and low-cost small commercial anchors) paired with TTC match or outperform a single high-effort frontier attempt (`gpt-6.2-sol @ xhigh`), and where does the multi-file agentic complexity cliff emerge?
2. **RQ2 — Parallel Sampling vs. Sequential Self-Repair & Confident Consensus:**
   At matched attempt budget ($N = 4$ / $N = 8$), does execution-guided sequential self-repair beat parallel Best-of-$N$, which failure modes survive TTC on strictly matched task cohorts, and why do specification misunderstandings defeat majority-vote / reranking selectors via *Confident Consensus*?

*(Secondary ablations — prompt diversity, hybrid escalation, multi-model ensembles, and bandwidth sweeps — are supported by the same offline analysis pipeline.)*

---

Read the [introduction, related work and experimental design](docs/test-guided-repair/README.md) (Amir) and the [Part 2 results, discussion and error analysis](analysis_part2/README.md) (Pavel) for the full team write-up and reproduction scripts.

## Model Roster (`configs/models.yaml`)

| Model ID | Class | Active / Total Params | Pricing ($/1M in / out) | Benchmark Scope |
|---|---|---|---:|---|
| `gpt-6.2-sol` | Closed Large Frontier Reference | Unknown (large) | $2.00 / $10.00 | 8/8 benchmarks ($N=1$, `xhigh`) |
| `gpt-6-luna` | Closed Small Commercial Anchor | Unknown (small) | $0.10 / $0.50 | 8/8 benchmarks (`none`/`max`, + `prompt_div`) |
| `muse-ember-1.1-free` | Closed Small Commercial Anchor | Unknown (small, promo-free) | $0.10 / $0.50 *(imputed)* | 8/8 benchmarks (`low`/`max`) |
| `lfm-3-1.7b` | Open Compact Edge (Dense FP8) | **1.7B / 1.7B** | $0.08 / $0.20 | 8/8 benchmarks (`none`/`high`, Modal H100 vLLM FP8) |
| `inkling-2-mini` | Open Looped MoE | **3.4B / 26.4B** | $0.024 / $0.097 | 5/5 single-turn + `MaxxBench` Docker (`low`/`high`) |
| `qwen4-35b-a3b` | Open Sparse MoE *(additional point)* | **3.0B / 35.0B** | $0.024 / $0.144 | `EvalPlus`, `BigCodeBench-Hard`, `LiveCodeBench` |

> **Note on transparency:** Closed models (`gpt-6-luna`, `muse-ember-1.1-free`) have undisclosed parameter counts and are treated strictly as low-cost commercial anchors (included in Dollar Pareto, excluded from Active-FLOPs Pareto). No artificial `max_tokens` caps are applied anywhere in the pipeline.

---

## 8-Benchmark, 4-Tier Complexity Ladder (`configs/benchmarks.yaml`)

| Tier | Benchmark | Tasks | Execution Mode | Primary Metric |
|---|---|---:|---|---|
| **Tier 0** | EvalPlus (HumanEval+ / MBPP+) | 80 | Single-turn Python sandbox | Hidden unit tests |
| **Tier 1** | LiveCodeBench | 80 | Single-turn stdin/stdout | Hidden competitive tests |
| **Tier 1** | ContestForge-2026 | 89 | Single-turn algorithmic | Hidden stress tests |
| **Tier 2** | BigCodeBench-Hard | 80 | Single-turn Python sandbox | Hidden library tests |
| **Tier 2** | SciCode-Verified | 64 | Single-turn NumPy/SciPy HDF5 | Hidden scientific tests |
| **Tier 3** | Terminal-Bench 3 | 15 | Multi-turn Docker agent | Network-isolated verifier |
| **Tier 3** | Terminal-Bench Science | 15 | Multi-turn Docker agent | Network-isolated verifier |
| **Tier 4** | MaxxBench | 20 | Multi-turn Docker agent | Network-isolated verifier |

Total curated benchmark cohort: **443 tasks** (**393 single-turn** + **50 multi-file Docker**). All error-survival and head-to-head statistics are computed on **strictly matched task cohorts** (`scope=single_turn` vs. `scope=docker`).

---

## Repository Structure

```text
.
├── configs/
│   ├── models.yaml              # Model specs, active params, list pricing, effort styles
│   └── benchmarks.yaml          # 8-benchmark ladder definitions & sampling budgets
├── ttc_study/
│   ├── providers.py             # Async SSE client (Redivo, OpenRouter, Darkbloom, Modal vLLM)
│   ├── schemas.py               # AttemptRecord, SelectorRecord, UsageStats, ErrorLabel schemas
│   ├── sandbox.py               # Isolated single-turn execution & visible/hidden test harness
│   ├── benchmarks/              # Benchmark loaders & evaluators (EvalPlus..ContestForge)
│   ├── runners/
│   │   ├── run_parallel.py      # Parallel Best-of-N (+ prompt diversity) runner
│   │   ├── run_repair.py        # Execution-guided sequential self-repair runner
│   │   └── run_selectors.py     # Majority vote, synthetic-test & listwise reranking selectors
│   └── analysis/
│       ├── evaluate_offline.py  # Paired bootstrap (2,000 resamples), Pareto & hybrid analyses
│       ├── label_errors.py      # Layer-2 LLM failure taxonomy + matched-cohort survival + consensus
│       └── make_figures.py      # Publication figure generator (PNG + SVG)
├── harbor_docker/
│   └── run_docker_eval.py       # Local Docker multi-turn coding agent + isolated verifier runner
├── harbor_modal/
│   ├── serve_lfm3_vllm.py       # Modal H100 vLLM FP8 server for LFM3-1.7B-FP8
│   └── manifests/               # Frozen 50-task Docker manifest (stage1_docker_50.json)
├── scripts/                     # Provider & single-turn smoke tests
├── tests/                       # Mocked end-to-end pipeline & schema unit tests
├── EXPERIMENT_SPEC.md           # Full experimental design & statistical protocol
├── data/analysis/               # Final aggregated CSV/JSON tables (added after final eval)
└── figures/                     # Final publication figures (added after final eval)
```

---

## Reproducing the Pipeline

### 1. Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in API keys
```

### 2. Verify Pipeline Tests
```bash
pytest -q
```

### 3. Run Single-Turn Experiments
```bash
# Parallel Best-of-N
python -m ttc_study.runners.run_parallel \
  --models gpt-6-luna,lfm-3-1.7b,inkling-2-mini \
  --benchmarks evalplus,bigcodebench_hard,livecodebench,scicode_verified,contestforge_2026 \
  --efforts min,max --n 4

# Sequential Self-Repair (reusing turn 0 from parallel)
python -m ttc_study.runners.run_repair \
  --models gpt-6-luna,lfm-3-1.7b,inkling-2-mini \
  --benchmarks evalplus,bigcodebench_hard,livecodebench,scicode_verified,contestforge_2026 \
  --efforts max --max-turns 8 --reuse-turn0

# Selectors (self-verification & cross-model reranking)
python -m ttc_study.runners.run_selectors \
  --benchmarks evalplus,bigcodebench_hard,livecodebench,scicode_verified,contestforge_2026 \
  --generator-models gpt-6-luna,lfm-3-1.7b,inkling-2-mini \
  --efforts min,max --verifiers gpt-6-luna,self
```

### 4. Run Multi-File Docker Agent Evaluation
```bash
python harbor_docker/run_docker_eval.py \
  --manifest harbor_modal/manifests/stage1_docker_50.json \
  --benchmarks maxxbench,terminal_bench_3,terminal_bench_science \
  --runs "gpt-6.2-sol:xhigh:1:0.0,gpt-6-luna:max:4:0.7,lfm-3-1.7b:high:4:0.7"
```

### 5. Offline Evaluation, Failure Taxonomy & Figures
```bash
python -m ttc_study.analysis.evaluate_offline --runs-dir data/runs --selectors-dir data/selectors --out-dir data/analysis --bootstrap 2000
python -m ttc_study.analysis.label_errors --runs-dir data/runs --selectors-dir data/selectors --out-dir data/analysis --bootstrap 2000
python -m ttc_study.analysis.make_figures --summary-json data/analysis/summary.json --error-analysis-json data/analysis/error_analysis.json --out-dir figures
```

---

## Key Final Results (`B = 2,000` Paired Bootstrap, `28,270` Evaluated Attempts)

All cross-model comparisons use **strictly matched task cohorts** (`393` single-turn tasks, `240` Core-3 open-weight tasks, and `443` all-8 tasks). Full tables live in [data/analysis/](data/analysis/) and publication figures in [figures/](figures/).

### 1. Single-Turn Suite (Strictly Matched 393 Tasks)

| Model | Class / Active Params | Mode | Pass@1 | Par@4 (Oracle@4) | Repair@4 (K=8) | List Cost / Task |
|---|---|---|---:|---:|---:|---:|
| `gpt-6.2-sol` | Frontier Ref | `xhigh` | **83.7%** | — | — | `$0.02401` |
| `gpt-6-luna` | Closed Small | `max` | 76.5% | 79.7% (84.1%) | **83.7%** (**84.4%**) | `$0.00385` *(K=8, 6.2× cheaper)* |
| `muse-ember-1.1-free` | Closed Small *(imputed)* | `max` | 78.2% | 81.0% (84.4%) | **83.1%** *(379)* | `$0.00519` *(K=4, 4.6× cheaper)* |
| `inkling-2-mini` | Open Looped MoE (**3.4B act**) | `low` | **57.8%** | **64.8%** (**70.5%**) | — | `$0.00191` *(12.6× cheaper)* |
| `inkling-2-mini` | Open Looped MoE (**3.4B act**) | `high` | 48.7% | 56.7% (59.5%) | **58.8%** | `$0.00077` *(K=4)* |
| `lfm-3-1.7b` | Open Dense FP8 (**1.7B**) | `high` | 42.9% | 47.1% (55.2%) | **48.9%** (**49.9%**) | `$0.00833` *(K=8)* |
| `lfm-3-1.7b` | Open Dense FP8 (**1.7B**) | `none` | 32.2% | 39.7% (45.8%) | **42.7%** *(p=0.037 vs Par)* | `$0.00507` *(K=4)* |

### 2. Core-3 Open-Weight Active-FLOPs Pareto (Strictly Matched 240 Tasks: EvalPlus + BCB-Hard + LCB)

| Model | Active / Total | Effort | Pass@1 | Par@4 | Oracle@4 | List Cost (Par@4) | Active FLOPs (Par@4) |
|---|---|---|---:|---:|---:|---:|---:|
| `lfm-3-1.7b` | 1.7B / 1.7B | `high` | 55.2% | 58.7% | 67.5% | `$0.00938` | `1.63e14` |
| `qwen4-35b-a3b` | 3.0B / 35.0B | `low` | 65.1% | **73.3%** | **77.5%** | `$0.00334` | `1.47e14` |
| `inkling-2-mini` | 3.4B / 26.4B | `low` | **70.0%** | **73.3%** | **78.8%** | `$0.00164` | **`1.25e14`** |
| `gpt-6.2-sol` | Large Frontier | `xhigh` | **77.5%** | — | — | `$0.01026` | — |

### 3. Headline Takeaways
- **Parity on T0–T1, Cliff on T4:** On `EvalPlus`, `LFM3-1.7B` (`high Repair@4 = 90.0%`, `p = 1.00`, 4.3× cheaper) ties `Sol`, while `Inkling-2-Mini` reaches `93.8%` (`BigCodeBench-Hard`: `50.0%` vs `Sol 46.2%`). On Tier-4 multi-file Docker agents, both `LFM3-1.7B` (`0/200` across all 3 suites) and `Inkling-2-Mini` (`0/80` on `MaxxBench`) collapse to **`0.0%`** vs `Sol 65.0%`.
- **Self-Repair Dominates Parallel Best-of-N:** At matched budget `N = 4`, execution-guided self-repair beats parallel sampling across every model at **1.9×–3.1× lower cost** (`Luna max`: `+4.03 pp, p = 0.0015`; `LFM3 none`: `+3.07 pp, p = 0.037`).
- **Overthinking Reversal & False-Pass Pollution:** Unbounded `high` reasoning causes `Inkling-2-Mini` to collapse on `SciCode` (`23.5%`) and `ContestForge` (`15.2%`) compared to bounded `low` (`48.4%` / `31.7%`). Meanwhile, `LFM3-1.7B`'s `~35%` false-pass rate pollutes naive ensembles (`Luna@4 + LFM@4` drops `Luna` from `71.7%` to `61.7%`).
- **Error Taxonomy (`28,800` Labeled Attempts):** Syntactic/runtime errors decay quickly with `N`, while `incorrect_logic` (`n = 886` groups) and `misunderstanding_specification` (`n = 632` groups) survive with equally high *Confident Consensus* (`max-cluster ≈ 0.635`, `p = 0.926`).

---

## Responsible AI Usage Disclosure

Generative AI coding assistants were used to assist in engineering the evaluation harness, benchmark adapters, isolated Docker runners, and figure-generation utilities. All experimental design decisions, configurations, statistical analyses, and reported results were verified directly against raw execution logs and automated unit tests (`pytest -q`) by the authors, who take full responsibility for the submitted work.
