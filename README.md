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

Read the [introduction, related work and experimental design](docs/test-guided-repair/README.md) for the comparison of Sol, Luna, Ember and LFM3-1.7B across eight benchmarks. The section includes the benchmark figure, the paired repair results and the code to reproduce them.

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
| **Tier 1** | BigCodeBench-Hard | 80 | Single-turn Python sandbox | Hidden library tests |
| **Tier 2** | LiveCodeBench | 80 | Single-turn stdin/stdout | Hidden competitive tests |
| **Tier 2** | SciCode-Verified | 64 | Single-turn NumPy/SciPy HDF5 | Hidden scientific tests |
| **Tier 3** | ContestForge-2026 | 89 | Single-turn algorithmic | Hidden stress tests |
| **Tier 4** | MaxxBench | 20 | Multi-turn Docker agent | Network-isolated verifier |
| **Tier 4** | Terminal-Bench 3 | 15 | Multi-turn Docker agent | Network-isolated verifier |
| **Tier 4** | Terminal-Bench Science | 15 | Multi-turn Docker agent | Network-isolated verifier |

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
python -m ttc_study.analysis.make_figures --analysis-dir data/analysis --out-dir figures
```

---

## Status

Code, configs, experimental protocol, and test suite are finalized. Final 6-model aggregated tables (`data/analysis/`) and publication figures (`figures/`) are added as soon as the final open-weight verification runs complete.
