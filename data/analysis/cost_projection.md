# Stage 2 & Stage 3 Cost & Quota Projection (from Stage 1 Measured Tokens)
Benchmarks: bigcodebench_hard, contestforge_2026, evalplus, livecodebench, scicode_verified | Task scale: 1.00x | Go 5h=$20 / Weekly=$50

## Stage 1 Measured Per-Call Token Averages
| Benchmark | Effort | Mode | Tasks | Calls/Task | Prompt Tok | Cached Tok | Output Tok | Reas Tok | Cache Hit% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| bigcodebench_hard | max | parallel | 80 | 8.00 | 269 | 0 | 2971 | 2662 | 0.0% |
| bigcodebench_hard | max | repair | 80 | 2.04 | 1185 | 414 | 3720 | 3298 | 34.9% |
| bigcodebench_hard | min | parallel | 80 | 8.00 | 269 | 0 | 516 | 258 | 0.0% |
| bigcodebench_hard | min | prompt_div | 80 | 8.00 | 291 | 0 | 696 | 351 | 0.0% |
| bigcodebench_hard | min | repair | 80 | 2.42 | 1189 | 351 | 431 | 136 | 29.5% |
| bigcodebench_hard | xhigh | parallel | 80 | 1.00 | 269 | 0 | 1450 | 1135 | 0.0% |
| contestforge_2026 | max | parallel | 89 | 7.76 | 536 | 1 | 14282 | 13513 | 0.3% |
| contestforge_2026 | min | parallel | 89 | 8.00 | 547 | 6 | 1623 | 922 | 1.1% |
| contestforge_2026 | min | prompt_div | 89 | 8.00 | 569 | 3 | 1675 | 901 | 0.5% |
| contestforge_2026 | min | repair | 89 | 1.56 | 1280 | 203 | 1550 | 766 | 15.8% |
| contestforge_2026 | xhigh | parallel | 89 | 1.00 | 547 | 0 | 4808 | 4087 | 0.0% |
| evalplus | max | parallel | 80 | 8.00 | 231 | 0 | 331 | 241 | 0.0% |
| evalplus | max | repair | 80 | 1.05 | 260 | 0 | 448 | 343 | 0.0% |
| evalplus | min | parallel | 80 | 8.00 | 231 | 0 | 154 | 63 | 0.0% |
| evalplus | min | prompt_div | 80 | 8.00 | 254 | 0 | 270 | 126 | 0.0% |
| evalplus | min | repair | 80 | 1.05 | 253 | 0 | 157 | 64 | 0.0% |
| evalplus | xhigh | parallel | 80 | 1.00 | 231 | 0 | 285 | 196 | 0.0% |
| livecodebench | max | parallel | 80 | 8.00 | 597 | 2 | 3720 | 3378 | 0.3% |
| livecodebench | max | repair | 80 | 1.10 | 649 | 0 | 4231 | 3864 | 0.0% |
| livecodebench | min | parallel | 80 | 8.00 | 613 | 6 | 822 | 506 | 1.0% |
| livecodebench | min | prompt_div | 80 | 8.00 | 636 | 11 | 853 | 473 | 1.8% |
| livecodebench | min | repair | 80 | 1.45 | 1255 | 321 | 891 | 485 | 25.6% |
| livecodebench | xhigh | parallel | 80 | 1.00 | 613 | 0 | 1119 | 799 | 0.0% |
| scicode_verified | max | parallel | 64 | 8.00 | 2366 | 1713 | 6031 | 4669 | 72.4% |
| scicode_verified | max | repair | 64 | 1.34 | 3575 | 447 | 6547 | 4968 | 12.5% |
| scicode_verified | min | parallel | 64 | 8.00 | 2366 | 1581 | 1459 | 338 | 66.8% |
| scicode_verified | min | prompt_div | 64 | 8.00 | 2388 | 720 | 1626 | 319 | 30.2% |
| scicode_verified | min | repair | 64 | 2.03 | 7257 | 4432 | 1828 | 315 | 61.1% |
| scicode_verified | xhigh | parallel | 64 | 1.00 | 2366 | 0 | 3585 | 2532 | 0.0% |

## Projected Cost & Quota Table (All Stages)
| Stage | Model | Provider | Effort | Mode | Tasks | Prompt M | Out M | List $ | Actual $ | Go 5h% | Go Wk% | Notes |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `gpt-6-luna` | redivo | min (none) | parallel | 393 | 2.31 | 2.86 | $1.59 | $0.00 | — | — | $0 Redivo (measured reference) |
| 1 | `gpt-6-luna` | redivo | min (none) | repair | 393 | 1.52 | 0.65 | $0.41 | $0.00 | — | — | $0 Redivo (measured reference) |
| 1 | `gpt-6-luna` | redivo | max (max) | parallel | 393 | 2.29 | 17.75 | $9.03 | $0.00 | — | — | $0 Redivo (measured reference) |
| 1 | `gpt-6-luna` | redivo | max (max) | repair | 393 | 0.75 | 2.04 | $1.08 | $0.00 | — | — | $0 Redivo (measured reference) |
| 1 | `gpt-6.2-sol` | redivo | xhigh (xhigh) | parallel | 393 | 0.29 | 0.89 | $9.44 | $0.00 | — | — | $0 Redivo (measured reference) |
| 2 | `muse-ember-1.1-free` | redivo | min (low) | parallel | 393 | 2.31 | 2.86 | $1.59 | $0.00 | 0.0% | 0.0% | promo-free via Redivo->Go (imputed list $ shown) |
| 2 | `muse-ember-1.1-free` | redivo | min (low) | repair | 393 | 1.52 | 0.65 | $0.41 | $0.00 | 0.0% | 0.0% | promo-free via Redivo->Go (imputed list $ shown) |
| 2 | `muse-ember-1.1-free` | redivo | max (max) | parallel | 393 | 2.29 | 17.75 | $9.03 | $0.00 | 0.0% | 0.0% | promo-free via Redivo->Go (imputed list $ shown) |
| 2 | `muse-ember-1.1-free` | redivo | max (max) | repair | 393 | 0.75 | 2.04 | $1.08 | $0.00 | 0.0% | 0.0% | promo-free via Redivo->Go (imputed list $ shown) |
| 2 | `hy4-flash` | redivo | min (none) | parallel | 393 | 2.31 | 2.86 | $0.91 | $0.00 | 4.6% | 1.8% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `hy4-flash` | redivo | min (none) | repair | 393 | 1.52 | 0.65 | $0.24 | $0.00 | 1.2% | 0.5% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `hy4-flash` | redivo | max (high) | parallel | 393 | 2.29 | 17.75 | $5.09 | $0.00 | 25.4% | 10.2% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `hy4-flash` | redivo | max (high) | repair | 393 | 0.75 | 2.04 | $0.62 | $0.00 | 3.1% | 1.2% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `deepseek-v4.1-flash` | redivo | min (low) | parallel | 393 | 2.31 | 2.86 | $1.94 | $0.00 | 9.7% | 3.9% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `deepseek-v4.1-flash` | redivo | min (low) | repair | 393 | 1.52 | 0.65 | $0.52 | $0.00 | 2.6% | 1.0% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `deepseek-v4.1-flash` | redivo | max (max) | parallel | 393 | 2.29 | 17.75 | $10.87 | $0.00 | 54.3% | 21.7% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `deepseek-v4.1-flash` | redivo | max (max) | repair | 393 | 0.75 | 2.04 | $1.32 | $0.00 | 6.6% | 2.6% | uses OpenCode Go $100 allowance (via Redivo) |
| 2 | `flint-v1.1` | openrouter | min (low) | parallel | 393 | 2.31 | 2.86 | $0.48 | $0.00 | — | — | :free tier (imputed list $ shown) |
| 2 | `flint-v1.1` | openrouter | min (low) | repair | 393 | 1.52 | 0.65 | $0.12 | $0.00 | — | — | :free tier (imputed list $ shown) |
| 2 | `flint-v1.1` | openrouter | max (high) | parallel | 393 | 2.29 | 17.75 | $2.71 | $0.00 | — | — | :free tier (imputed list $ shown) |
| 2 | `flint-v1.1` | openrouter | max (high) | repair | 393 | 0.75 | 2.04 | $0.32 | $0.00 | — | — | :free tier (imputed list $ shown) |
| 2 | `lfm-3-1.7b` | openrouter | min (low) | parallel | 393 | 2.31 | 2.86 | $0.70 | $0.00 | — | — | :free primary; paid fallback ~$0.70 |
| 2 | `lfm-3-1.7b` | openrouter | min (low) | repair | 393 | 1.52 | 0.65 | $0.20 | $0.00 | — | — | :free primary; paid fallback ~$0.20 |
| 2 | `lfm-3-1.7b` | openrouter | max (high) | parallel | 393 | 2.29 | 17.75 | $3.67 | $0.00 | — | — | :free primary; paid fallback ~$3.67 |
| 2 | `lfm-3-1.7b` | openrouter | max (high) | repair | 393 | 0.75 | 2.04 | $0.46 | $0.00 | — | — | :free primary; paid fallback ~$0.46 |
| 3 | `qwen4-35b-a3b` | openrouter | min (low) | parallel | 393 | 2.31 | 2.86 | $0.45 | $0.45 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `qwen4-35b-a3b` | openrouter | min (low) | repair | 393 | 1.52 | 0.65 | $0.12 | $0.12 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `qwen4-35b-a3b` | openrouter | max (high) | parallel | 393 | 2.29 | 17.75 | $2.59 | $2.59 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `qwen4-35b-a3b` | openrouter | max (high) | repair | 393 | 0.75 | 2.04 | $0.31 | $0.31 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `inkling-2-mini` | openrouter | min (low) | parallel | 393 | 2.31 | 2.86 | $0.32 | $0.32 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `inkling-2-mini` | openrouter | min (low) | repair | 393 | 1.52 | 0.65 | $0.08 | $0.08 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `inkling-2-mini` | openrouter | max (high) | parallel | 393 | 2.29 | 17.75 | $1.76 | $1.76 | — | — | PAID OpenRouter (hard $ cap enforced) |
| 3 | `inkling-2-mini` | openrouter | max (high) | repair | 393 | 0.75 | 2.04 | $0.21 | $0.21 | — | — | PAID OpenRouter (hard $ cap enforced) |

## Gate Summary
- **Stage 2 OpenCode Go (non-promo models):** $21.50 equiv (107.5% of 5-hr window, 43.0% of weekly window; recommended scale to fit weekly cap: `1.00x`)
- **Stage 2 OpenRouter paid fallback ceiling (`lfm-3-1.7b` if `:free` throttled):** $5.03
- **Stage 3 Paid OpenRouter (`qwen4-35b-a3b` + `inkling-2-mini`):** **$5.84** total exact projected spend
