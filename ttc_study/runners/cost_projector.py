"""Stage 1 measured token analyzer and Stage 2/3 cost & OpenCode Go quota projector."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from ttc_study.runners._io_compat import load_attempts_dir, load_selectors_dir
from ttc_study.schemas import AttemptRecord, ModelSpec, SelectorRecord


@dataclass
class MeasuredProfile:
    benchmark: str
    tier: int
    effort_bucket: str  # "min" | "max" | "xhigh"
    mode: str  # "parallel" | "repair" | "prompt_div"
    n_tasks_measured: int
    n_records: int
    mean_prompt_tokens: float
    mean_cached_tokens: float
    mean_completion_tokens: float
    mean_reasoning_tokens: float
    mean_cache_hit_rate: float
    mean_attempts_or_turns_per_task: float
    mean_latency_s: float
    total_list_cost_usd: float


@dataclass
class ModelProjectionRow:
    stage: int
    model_id: str
    provider: str
    effort_bucket: str  # "min" | "max" | "xhigh"
    resolved_effort: str
    mode: str  # "parallel" | "repair"
    n_tasks_projected: int
    calls_per_task: float
    projected_prompt_tokens: int
    projected_cached_tokens: int
    projected_completion_tokens: int
    projected_list_cost_usd: float
    projected_actual_spend_usd: float
    go_5hr_pct: Optional[float]  # % of OpenCode Go 5-hour allowance
    go_weekly_pct: Optional[float]  # % of OpenCode Go weekly allowance
    promo_free: bool
    notes: str = ""


def _load_models_fallback(models_yaml: Path) -> Dict[str, ModelSpec]:
    try:
        from ttc_study.providers import load_models  # type: ignore

        loaded = load_models(models_yaml)
        if isinstance(loaded, dict):
            return loaded
        return {m.id: m for m in loaded}
    except Exception:
        pass

    with models_yaml.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    models_raw = raw.get("models", raw) if isinstance(raw, dict) else raw
    specs: Dict[str, ModelSpec] = {}
    for entry in models_raw:
        spec = ModelSpec(**entry)
        specs[spec.id] = spec
    return specs


def _load_benchmarks_fallback(benchmarks_yaml: Path) -> Dict[str, Dict[str, Any]]:
    try:
        from ttc_study.providers import load_benchmarks  # type: ignore

        loaded = load_benchmarks(benchmarks_yaml)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    with benchmarks_yaml.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return dict(raw.get("benchmarks", raw))


def _classify_effort_bucket(effort: str, model: Optional[ModelSpec]) -> str:
    eff = (effort or "").strip().lower()
    if model is not None:
        if model.is_large_ref or eff == "xhigh":
            return "xhigh"
        if model.min_effort and eff == model.min_effort.lower():
            return "min"
        if model.max_effort and eff == model.max_effort.lower():
            return "max"
    if eff in ("none", "minimal", "low", "min"):
        return "min"
    if eff in ("high", "max"):
        return "max"
    if eff == "xhigh":
        return "xhigh"
    return eff or "min"


def summarize_stage1_measurements(
    attempts: Sequence[AttemptRecord],
    models: Dict[str, ModelSpec],
    reference_small_model: str = "gpt-6-luna",
    reference_large_model: str = "gpt-6.2-sol",
) -> Tuple[List[MeasuredProfile], Dict[Tuple[str, str, str], MeasuredProfile]]:
    """Aggregate Stage 1 measured token distributions per (benchmark, effort_bucket, mode)."""
    grouped: Dict[Tuple[str, str, str], List[AttemptRecord]] = defaultdict(list)
    for rec in attempts:
        if rec.model_id not in (reference_small_model, reference_large_model):
            continue
        spec = models.get(rec.model_id)
        bucket = _classify_effort_bucket(rec.reasoning_effort, spec)
        grouped[(rec.benchmark, bucket, rec.mode)].append(rec)

    profiles: List[MeasuredProfile] = []
    by_key: Dict[Tuple[str, str, str], MeasuredProfile] = {}

    for (bench, bucket, mode), recs in sorted(grouped.items()):
        tasks = {r.task_id for r in recs}
        n_tasks = max(1, len(tasks))
        n_recs = len(recs)
        tier = recs[0].tier

        prompt_toks = sum(r.usage.prompt_tokens for r in recs) / n_recs
        cached_toks = sum(r.usage.cached_tokens for r in recs) / n_recs
        comp_toks = sum(r.usage.completion_tokens for r in recs) / n_recs
        reas_toks = sum(r.usage.reasoning_tokens for r in recs) / n_recs
        total_p = sum(r.usage.prompt_tokens for r in recs)
        total_c = sum(r.usage.cached_tokens for r in recs)
        cache_rate = (total_c / total_p) if total_p > 0 else 0.0
        mean_lat = sum(r.usage.latency_s for r in recs) / n_recs
        total_cost = sum(r.usage.list_cost_usd for r in recs)

        # Average calls per task (for repair this captures early-stop turn count!)
        calls_per_task = n_recs / n_tasks

        prof = MeasuredProfile(
            benchmark=bench,
            tier=tier,
            effort_bucket=bucket,
            mode=mode,
            n_tasks_measured=len(tasks),
            n_records=n_recs,
            mean_prompt_tokens=prompt_toks,
            mean_cached_tokens=cached_toks,
            mean_completion_tokens=comp_toks,
            mean_reasoning_tokens=reas_toks,
            mean_cache_hit_rate=cache_rate,
            mean_attempts_or_turns_per_task=calls_per_task,
            mean_latency_s=mean_lat,
            total_list_cost_usd=total_cost,
        )
        profiles.append(prof)
        by_key[(bench, bucket, mode)] = prof

    return profiles, by_key


def _fallback_profile_for(
    profiles_by_key: Dict[Tuple[str, str, str], MeasuredProfile],
    bench: str,
    bucket: str,
    mode: str,
) -> Optional[MeasuredProfile]:
    """Find exact or closest fallback Stage 1 token profile."""
    if (bench, bucket, mode) in profiles_by_key:
        return profiles_by_key[(bench, bucket, mode)]
    # Same effort & mode averaged across other measured benchmarks
    same_em = [p for (b, e, m), p in profiles_by_key.items() if e == bucket and m == mode]
    if same_em:
        return _merge_profiles(bench, same_em, bucket, mode)
    # Fallback: same benchmark, parallel mode, same or any effort
    if mode == "repair" and (bench, bucket, "parallel") in profiles_by_key:
        base = profiles_by_key[(bench, bucket, "parallel")]
        # Conservative estimate if repair hasn't been measured yet: ~4.0 turns avg, 50% cache hit
        return MeasuredProfile(
            benchmark=bench,
            tier=base.tier,
            effort_bucket=bucket,
            mode="repair",
            n_tasks_measured=base.n_tasks_measured,
            n_records=base.n_records,
            mean_prompt_tokens=base.mean_prompt_tokens * 2.2,
            mean_cached_tokens=base.mean_prompt_tokens * 1.1,
            mean_completion_tokens=base.mean_completion_tokens,
            mean_reasoning_tokens=base.mean_reasoning_tokens,
            mean_cache_hit_rate=0.50,
            mean_attempts_or_turns_per_task=4.0,
            mean_latency_s=base.mean_latency_s,
            total_list_cost_usd=base.total_list_cost_usd,
        )
    any_small = [p for (_, e, _), p in profiles_by_key.items() if e != "xhigh"]
    if any_small:
        return _merge_profiles(bench, any_small, bucket, mode)
    return None


def _merge_profiles(
    bench: str,
    profs: Sequence[MeasuredProfile],
    bucket: str,
    mode: str,
) -> MeasuredProfile:
    n = len(profs)
    return MeasuredProfile(
        benchmark=bench,
        tier=profs[0].tier,
        effort_bucket=bucket,
        mode=mode,
        n_tasks_measured=sum(p.n_tasks_measured for p in profs),
        n_records=sum(p.n_records for p in profs),
        mean_prompt_tokens=sum(p.mean_prompt_tokens for p in profs) / n,
        mean_cached_tokens=sum(p.mean_cached_tokens for p in profs) / n,
        mean_completion_tokens=sum(p.mean_completion_tokens for p in profs) / n,
        mean_reasoning_tokens=sum(p.mean_reasoning_tokens for p in profs) / n,
        mean_cache_hit_rate=sum(p.mean_cache_hit_rate for p in profs) / n,
        mean_attempts_or_turns_per_task=sum(p.mean_attempts_or_turns_per_task for p in profs) / n,
        mean_latency_s=sum(p.mean_latency_s for p in profs) / n,
        total_list_cost_usd=sum(p.total_list_cost_usd for p in profs),
    )


def project_costs(
    attempts: Sequence[AttemptRecord],
    models: Dict[str, ModelSpec],
    benchmarks_cfg: Dict[str, Dict[str, Any]],
    selectors: Optional[Sequence[SelectorRecord]] = None,
    *,
    go_5hr_budget_usd: float = 20.0,
    go_weekly_budget_usd: float = 50.0,
    task_scale: float = 1.0,
    include_benchmarks: Optional[Sequence[str]] = None,
    reference_small_model: str = "gpt-6-luna",
    reference_large_model: str = "gpt-6.2-sol",
) -> Dict[str, Any]:
    """Compute Stage 1 measured stats and full Stage 2 & Stage 3 cost/quota projections."""
    profiles, profiles_by_key = summarize_stage1_measurements(
        attempts,
        models,
        reference_small_model=reference_small_model,
        reference_large_model=reference_large_model,
    )

    # Determine benchmark list and target task counts
    measured_bench_counts: Dict[str, int] = {}
    for p in profiles:
        measured_bench_counts[p.benchmark] = max(
            measured_bench_counts.get(p.benchmark, 0), p.n_tasks_measured
        )

    if include_benchmarks:
        bench_names = [b for b in include_benchmarks if b in benchmarks_cfg or b in measured_bench_counts]
    elif measured_bench_counts:
        # Project across benchmarks observed in Stage 1 logs
        bench_names = sorted(measured_bench_counts.keys())
    else:
        bench_names = list(benchmarks_cfg.keys())

    # Selector overhead per task (if Stage 1 selector logs exist)
    selector_overhead_tokens: Dict[str, Tuple[float, float]] = {}  # type -> (in_toks, out_toks)
    if selectors:
        by_sel: Dict[str, List[SelectorRecord]] = defaultdict(list)
        for sr in selectors:
            by_sel[sr.selector_type].append(sr)
        for stype, srs in by_sel.items():
            selector_overhead_tokens[stype] = (
                sum(s.usage.prompt_tokens for s in srs) / len(srs),
                sum(s.usage.completion_tokens for s in srs) / len(srs),
            )

    rows: List[ModelProjectionRow] = []

    for model_id, spec in models.items():
        if spec.is_large_ref:
            effort_pairs = [("xhigh", spec.max_effort or "xhigh")]
            modes = ["parallel"]
        else:
            effort_pairs = [
                ("min", spec.min_effort or "low"),
                ("max", spec.max_effort or "high"),
            ]
            modes = ["parallel", "repair"]

        for bucket, resolved_eff in effort_pairs:
            for mode in modes:
                total_tasks = 0
                total_calls = 0.0
                total_prompt = 0.0
                total_cached = 0.0
                total_comp = 0.0
                total_list_usd = 0.0

                for bench in bench_names:
                    bcfg = (
                        benchmarks_cfg.get(bench)
                        or (benchmarks_cfg.get("atcoder_2026") if bench == "contestforge_2026" else None)
                        or (benchmarks_cfg.get("contestforge_2026") if bench == "atcoder_2026" else None)
                        or {}
                    )
                    supports_repair = bool(bcfg.get("supports_repair", True))
                    if mode == "repair" and not supports_repair:
                        continue

                    n_tasks_base = measured_bench_counts.get(bench) or int(
                        bcfg.get("stage1_limit") or bcfg.get("total_available") or 50
                    )
                    n_tasks = max(1, int(round(n_tasks_base * task_scale)))

                    prof = _fallback_profile_for(profiles_by_key, bench, bucket, mode)
                    if prof is None:
                        continue

                    if spec.is_large_ref:
                        calls_per_task = 1.0
                    elif mode == "parallel":
                        calls_per_task = float(bcfg.get("max_n", 8))
                    else:
                        # Measured average turns before early stop (capped at benchmark max_repair_turns)
                        max_t = float(bcfg.get("max_repair_turns", 8))
                        calls_per_task = min(max_t, max(1.0, prof.mean_attempts_or_turns_per_task))

                    b_calls = n_tasks * calls_per_task
                    b_prompt = b_calls * prof.mean_prompt_tokens
                    b_cached = b_calls * prof.mean_cached_tokens
                    b_comp = b_calls * prof.mean_completion_tokens
                    b_cost = spec.compute_list_cost(
                        int(round(b_prompt)), int(round(b_cached)), int(round(b_comp))
                    )

                    total_tasks += n_tasks
                    total_calls += b_calls
                    total_prompt += b_prompt
                    total_cached += b_cached
                    total_comp += b_comp
                    total_list_usd += b_cost

                if total_tasks == 0:
                    continue

                actual_usd = total_list_usd if spec.actual_paid_openrouter else 0.0
                go_5hr_pct: Optional[float] = None
                go_wk_pct: Optional[float] = None
                note = ""

                is_go_upstream = spec.provider == "opencode_go" or (
                    spec.api_model or ""
                ).startswith("opencode-go/")

                if is_go_upstream:
                    if spec.promo_free:
                        go_5hr_pct = 0.0
                        go_wk_pct = 0.0
                        note = "promo-free via Redivo->Go (imputed list $ shown)" if spec.provider == "redivo" else "promo-free (imputed list $ shown)"
                    else:
                        go_5hr_pct = (total_list_usd / go_5hr_budget_usd) * 100.0 if go_5hr_budget_usd > 0 else None
                        go_wk_pct = (total_list_usd / go_weekly_budget_usd) * 100.0 if go_weekly_budget_usd > 0 else None
                        note = "uses OpenCode Go $100 allowance (via Redivo)" if spec.provider == "redivo" else "uses OpenCode Go $100 allowance"
                elif spec.provider == "openrouter":
                    if spec.promo_free:
                        note = ":free tier (imputed list $ shown)"
                    elif not spec.actual_paid_openrouter and spec.fallback_api_model:
                        note = f":free primary; paid fallback ~${total_list_usd:.2f}"
                    elif spec.actual_paid_openrouter:
                        note = "PAID OpenRouter (hard $ cap enforced)"
                elif spec.provider == "redivo":
                    note = "$0 Redivo (measured reference)"

                rows.append(
                    ModelProjectionRow(
                        stage=spec.stage,
                        model_id=model_id,
                        provider=spec.provider,
                        effort_bucket=bucket,
                        resolved_effort=resolved_eff,
                        mode=mode,
                        n_tasks_projected=total_tasks,
                        calls_per_task=total_calls / total_tasks,
                        projected_prompt_tokens=int(round(total_prompt)),
                        projected_cached_tokens=int(round(total_cached)),
                        projected_completion_tokens=int(round(total_comp)),
                        projected_list_cost_usd=round(total_list_usd, 4),
                        projected_actual_spend_usd=round(actual_usd, 4),
                        go_5hr_pct=round(go_5hr_pct, 1) if go_5hr_pct is not None else None,
                        go_weekly_pct=round(go_wk_pct, 1) if go_wk_pct is not None else None,
                        promo_free=spec.promo_free,
                        notes=note,
                    )
                )

    # Aggregate stage totals
    stage2_go_total_usd = sum(
        r.projected_list_cost_usd
        for r in rows
        if r.stage == 2 and (r.provider == "opencode_go" or r.go_weekly_pct is not None) and not r.promo_free
    )
    stage3_paid_total_usd = sum(
        r.projected_actual_spend_usd for r in rows if r.stage == 3
    )
    stage2_fallback_max_usd = sum(
        r.projected_list_cost_usd
        for r in rows
        if r.stage == 2 and r.provider == "openrouter" and not r.promo_free
    )

    summary = {
        "benchmarks_included": bench_names,
        "task_scale": task_scale,
        "go_5hr_budget_usd": go_5hr_budget_usd,
        "go_weekly_budget_usd": go_weekly_budget_usd,
        "stage1_measured_profiles": [asdict(p) for p in profiles],
        "selector_overhead_tokens": {
            k: {"mean_prompt_tokens": round(v[0], 1), "mean_completion_tokens": round(v[1], 1)}
            for k, v in selector_overhead_tokens.items()
        },
        "projections": [asdict(r) for r in rows],
        "totals": {
            "stage2_opencode_go_list_usd": round(stage2_go_total_usd, 4),
            "stage2_opencode_go_5hr_pct": round(
                (stage2_go_total_usd / go_5hr_budget_usd) * 100.0, 1
            )
            if go_5hr_budget_usd > 0
            else None,
            "stage2_opencode_go_weekly_pct": round(
                (stage2_go_total_usd / go_weekly_budget_usd) * 100.0, 1
            )
            if go_weekly_budget_usd > 0
            else None,
            "stage2_openrouter_fallback_max_usd": round(stage2_fallback_max_usd, 4),
            "stage3_paid_openrouter_total_usd": round(stage3_paid_total_usd, 4),
            "recommended_go_scale_for_weekly_cap": round(
                min(1.0, go_weekly_budget_usd / stage2_go_total_usd), 2
            )
            if stage2_go_total_usd > 0
            else 1.0,
        },
    }
    return summary


def format_projection_report(report: Dict[str, Any]) -> str:
    """Format a crisp Markdown cost & quota projection table for user sign-off."""
    lines: List[str] = []
    lines.append("# Stage 2 & Stage 3 Cost & Quota Projection (from Stage 1 Measured Tokens)")
    lines.append(
        f"Benchmarks: {', '.join(report['benchmarks_included'])} | "
        f"Task scale: {report['task_scale']:.2f}x | "
        f"Go 5h=${report['go_5hr_budget_usd']:.0f} / Weekly=${report['go_weekly_budget_usd']:.0f}"
    )
    lines.append("")

    # Stage 1 measured token summary
    profs = report.get("stage1_measured_profiles", [])
    if profs:
        lines.append("## Stage 1 Measured Per-Call Token Averages")
        lines.append("| Benchmark | Effort | Mode | Tasks | Calls/Task | Prompt Tok | Cached Tok | Output Tok | Reas Tok | Cache Hit% |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for p in profs:
            lines.append(
                f"| {p['benchmark']} | {p['effort_bucket']} | {p['mode']} | "
                f"{p['n_tasks_measured']} | {p['mean_attempts_or_turns_per_task']:.2f} | "
                f"{p['mean_prompt_tokens']:.0f} | {p['mean_cached_tokens']:.0f} | "
                f"{p['mean_completion_tokens']:.0f} | {p['mean_reasoning_tokens']:.0f} | "
                f"{p['mean_cache_hit_rate'] * 100:.1f}% |"
            )
        lines.append("")

    lines.append("## Projected Cost & Quota Table (All Stages)")
    lines.append(
        "| Stage | Model | Provider | Effort | Mode | Tasks | Prompt M | Out M | List $ | Actual $ | Go 5h% | Go Wk% | Notes |"
    )
    lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in report.get("projections", []):
        g5 = f"{r['go_5hr_pct']:.1f}%" if r["go_5hr_pct"] is not None else "—"
        gw = f"{r['go_weekly_pct']:.1f}%" if r["go_weekly_pct"] is not None else "—"
        lines.append(
            f"| {r['stage']} | `{r['model_id']}` | {r['provider']} | "
            f"{r['effort_bucket']} ({r['resolved_effort']}) | {r['mode']} | "
            f"{r['n_tasks_projected']} | {r['projected_prompt_tokens'] / 1e6:.2f} | "
            f"{r['projected_completion_tokens'] / 1e6:.2f} | "
            f"${r['projected_list_cost_usd']:.2f} | ${r['projected_actual_spend_usd']:.2f} | "
            f"{g5} | {gw} | {r['notes']} |"
        )
    lines.append("")

    tot = report.get("totals", {})
    lines.append("## Gate Summary")
    lines.append(
        f"- **Stage 2 OpenCode Go (non-promo models):** "
        f"${tot.get('stage2_opencode_go_list_usd', 0.0):.2f} equiv "
        f"({tot.get('stage2_opencode_go_5hr_pct', 0.0)}% of 5-hr window, "
        f"{tot.get('stage2_opencode_go_weekly_pct', 0.0)}% of weekly window; "
        f"recommended scale to fit weekly cap: `{tot.get('recommended_go_scale_for_weekly_cap', 1.0):.2f}x`)"
    )
    lines.append(
        f"- **Stage 2 OpenRouter paid fallback ceiling (`lfm-3-1.7b` if `:free` throttled):** "
        f"${tot.get('stage2_openrouter_fallback_max_usd', 0.0):.2f}"
    )
    lines.append(
        f"- **Stage 3 Paid OpenRouter (`qwen4-35b-a3b` + `inkling-2-mini`):** "
        f"**${tot.get('stage3_paid_openrouter_total_usd', 0.0):.2f}** total exact projected spend"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Project Stage 2 OpenCode Go quotas and Stage 3 OpenRouter $ spend from Stage 1 logs."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--selectors-dir", type=Path, default=Path("data/selectors"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--benchmarks-yaml", type=Path, default=Path("configs/benchmarks.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis"))
    parser.add_argument("--go-5hr-usd", type=float, default=20.0)
    parser.add_argument("--go-weekly-usd", type=float, default=50.0)
    parser.add_argument("--task-scale", type=float, default=1.0)
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="",
        help="Optional comma-separated subset of benchmarks to project.",
    )
    args = parser.parse_args(argv)

    models = _load_models_fallback(args.models_yaml)
    benchmarks_cfg = _load_benchmarks_fallback(args.benchmarks_yaml)
    attempts = load_attempts_dir(args.runs_dir)
    selectors = load_selectors_dir(args.selectors_dir)
    include = [b.strip() for b in args.benchmarks.split(",") if b.strip()] or None

    report = project_costs(
        attempts=attempts,
        models=models,
        benchmarks_cfg=benchmarks_cfg,
        selectors=selectors,
        go_5hr_budget_usd=args.go_5hr_usd,
        go_weekly_budget_usd=args.go_weekly_usd,
        task_scale=args.task_scale,
        include_benchmarks=include,
    )
    md = format_projection_report(report)
    print(md)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cost_projection.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (args.out_dir / "cost_projection.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
