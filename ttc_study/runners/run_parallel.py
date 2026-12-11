"""Parallel Best-of-N and Stage-1 Prompt-Diversity experiment runner.

CLI example:
    python -m ttc_study.runners.run_parallel \\
        --stage 1 --models gpt-6-luna,gpt-6.2-sol \\
        --benchmarks evalplus,atcoder_2026 --efforts min,max --n 8 --prompt-div
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ttc_study.providers import (
    BudgetExceededError,
    ChatResult,
    ProviderClient,
    load_benchmarks,
    load_models,
)
from ttc_study.runners._io_compat import (
    append_jsonl,
    load_existing_attempt_keys,
    run_jsonl_path,
    utc_now_iso,
)
from ttc_study.runners.prompts import build_coding_messages, select_template_id
from ttc_study.schemas import AttemptRecord, ModelSpec, TaskItem, TestRunResult

logger = logging.getLogger(__name__)


def _default_load_benchmark(
    name: str, limit: Optional[int] = None, seed: int = 42
) -> List[TaskItem]:
    from ttc_study.benchmarks import load_benchmark  # type: ignore

    return load_benchmark(name, limit=limit, seed=seed)


def _default_evaluate_candidate(
    task: TaskItem, code: str, split: str = "visible"
) -> TestRunResult:
    from ttc_study.benchmarks import evaluate_candidate  # type: ignore

    return evaluate_candidate(task, code, split=split)


def _default_extract_python_code(
    raw_text: str, starter_code: Optional[str] = None
) -> str:
    from ttc_study.sandbox import extract_python_code  # type: ignore

    return extract_python_code(raw_text, starter_code=starter_code)


def resolve_efforts(spec: ModelSpec, effort_tokens: Sequence[str]) -> List[str]:
    """Resolve CLI tokens ('min', 'max', or explicit names) to model-specific effort values."""
    if spec.is_large_ref:
        return [spec.max_effort or spec.min_effort or "xhigh"]

    resolved: List[str] = []
    for tok in effort_tokens:
        t = tok.strip().lower()
        if not t:
            continue
        if t == "min":
            eff = spec.min_effort or "low"
        elif t == "max":
            eff = spec.max_effort or "high"
        else:
            eff = tok.strip()
        if eff not in resolved:
            resolved.append(eff)
    return resolved or [spec.min_effort or "default"]


def select_models(
    all_models: Dict[str, ModelSpec],
    *,
    stage: Optional[int] = None,
    model_names: Optional[Sequence[str]] = None,
) -> List[ModelSpec]:
    if model_names:
        out: List[ModelSpec] = []
        for mid in model_names:
            if mid not in all_models:
                raise ValueError(f"Unknown model_id {mid!r}. Available: {sorted(all_models.keys())}")
            out.append(all_models[mid])
        return out
    if stage is not None:
        return [m for m in all_models.values() if m.stage == stage]
    return list(all_models.values())


async def run_parallel_matrix(
    *,
    client: ProviderClient,
    models: Sequence[ModelSpec],
    benchmark_names: Sequence[str],
    benchmarks_cfg: Dict[str, Dict[str, Any]],
    effort_tokens: Sequence[str] = ("min", "max"),
    n: int = 8,
    prompt_div: bool = False,
    limit: Optional[int] = None,
    seed: int = 42,
    concurrency: int = 16,
    eval_workers: int = 8,
    runs_dir: Path = Path("data/runs"),
    load_benchmark_fn: Callable[..., List[TaskItem]] = _default_load_benchmark,
    evaluate_candidate_fn: Callable[..., TestRunResult] = _default_evaluate_candidate,
    extract_code_fn: Callable[..., str] = _default_extract_python_code,
) -> Dict[str, Any]:
    """Execute resumable Parallel Best-of-N (or Prompt Diversity) across models x benchmarks x efforts."""
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    api_sem = asyncio.Semaphore(max(1, concurrency))
    eval_sem = asyncio.Semaphore(max(1, eval_workers))

    # Load each benchmark once
    tasks_by_bench: Dict[str, List[TaskItem]] = {}
    for bname in benchmark_names:
        bcfg = (
            benchmarks_cfg.get(bname)
            or (benchmarks_cfg.get("atcoder_2026") if bname == "contestforge_2026" else None)
            or (benchmarks_cfg.get("contestforge_2026") if bname == "atcoder_2026" else None)
            or {}
        )
        if bcfg.get("backend") == "harbor_pier" or bcfg.get("task_type") == "harbor":
            logger.info("Skipping Harbor/Pier benchmark %s in single-turn run_parallel.", bname)
            continue
        eff_limit = limit if limit is not None else bcfg.get("stage1_limit")
        tasks = load_benchmark_fn(bname, limit=eff_limit, seed=seed)
        tasks_by_bench[bname] = tasks
        logger.info("Loaded %d tasks for benchmark %s", len(tasks), bname)

    stats = {
        "scheduled": 0,
        "skipped_existing": 0,
        "completed": 0,
        "failed": 0,
        "budget_stopped": False,
        "output_files": [],
    }
    budget_event = asyncio.Event()

    for bname, tasks in tasks_by_bench.items():
        bcfg = benchmarks_cfg.get(bname, {})
        bench_max_n = int(bcfg.get("max_n", n))

        for spec in models:
            if prompt_div and spec.is_large_ref:
                logger.info(
                    "Skipping large reference model %s for --prompt-div mode (small-model ablation).",
                    spec.id,
                )
                continue

            mode = "prompt_div" if prompt_div else "parallel"
            efforts = resolve_efforts(spec, effort_tokens)
            # Fixed T=0.0 & N=1 for large ref; fixed T=0.7 for small models (Lever 6)
            temp = 0.0 if spec.is_large_ref else 0.7
            n_attempts = 1 if spec.is_large_ref else min(n, bench_max_n)

            for effort in efforts:
                out_path = run_jsonl_path(runs_dir, bname, spec.id, effort, mode)
                if str(out_path) not in stats["output_files"]:
                    stats["output_files"].append(str(out_path))
                existing_keys = load_existing_attempt_keys([out_path])

                work_items: List[Tuple[TaskItem, int]] = []
                for task in tasks:
                    for att_idx in range(n_attempts):
                        key = (task.task_id, spec.id, effort, mode, att_idx, 0)
                        if key in existing_keys:
                            stats["skipped_existing"] += 1
                            continue
                        work_items.append((task, att_idx))

                stats["scheduled"] += len(work_items)
                if not work_items:
                    logger.info(
                        "All %d attempts already logged for %s / %s / %s / %s",
                        len(tasks) * n_attempts,
                        bname,
                        spec.id,
                        effort,
                        mode,
                    )
                    continue

                async def _run_one(
                    task: TaskItem,
                    att_idx: int,
                    *,
                    _spec: ModelSpec = spec,
                    _effort: str = effort,
                    _mode: str = mode,
                    _temp: float = temp,
                    _out_path: Path = out_path,
                    _bname: str = bname,
                ) -> None:
                    if budget_event.is_set():
                        return
                    tpl_id = select_template_id(att_idx, prompt_div=(_mode == "prompt_div"))
                    messages = build_coding_messages(task, template_id=tpl_id)
                    att_seed = seed if _spec.is_large_ref else (seed + att_idx)
                    session_id = f"par-{_bname}-{task.task_id}-{_spec.id}-{_effort}-{att_idx}"

                    async with api_sem:
                        if budget_event.is_set():
                            return
                        try:
                            chat_res: ChatResult = await client.chat(
                                _spec,
                                messages,
                                temperature=_temp,
                                reasoning_effort=_effort,
                                session_id=session_id,
                                seed=att_seed if _spec.is_large_ref else None,
                            )
                        except BudgetExceededError as exc:
                            logger.error("Budget kill-switch triggered: %s", exc)
                            budget_event.set()
                            stats["budget_stopped"] = True
                            return
                        except Exception as exc:
                            logger.error(
                                "API call failed for %s/%s (%s, eff=%s, att=%d): %s",
                                _bname,
                                task.task_id,
                                _spec.id,
                                _effort,
                                att_idx,
                                exc,
                            )
                            stats["failed"] += 1
                            return

                    code = extract_code_fn(chat_res.content, starter_code=task.starter_code or None)

                    async with eval_sem:
                        visible_res = await asyncio.to_thread(
                            evaluate_candidate_fn, task, code, "visible"
                        )
                        hidden_res = await asyncio.to_thread(
                            evaluate_candidate_fn, task, code, "hidden"
                        )

                    record = AttemptRecord(
                        task_id=task.task_id,
                        benchmark=task.benchmark,
                        tier=task.tier,
                        model_id=_spec.id,
                        provider=chat_res.provider_used or _spec.provider,
                        reasoning_effort=_effort,
                        mode=_mode,
                        attempt_idx=att_idx,
                        turn_idx=0,
                        temperature=_temp,
                        code_or_patch=code,
                        raw_response=chat_res.content,
                        reasoning_text=chat_res.reasoning_text,
                        usage=chat_res.usage,
                        visible=visible_res,
                        hidden=hidden_res,
                        timestamp=utc_now_iso(),
                        prompt_template_id=tpl_id,
                        messages=messages,
                        finish_reason=chat_res.finish_reason,
                        api_model_returned=chat_res.api_model_returned,
                        request_id=chat_res.request_id,
                        seed=att_seed if _spec.is_large_ref else None,
                        turn_history=[],
                        extra={
                            "api_model_requested": chat_res.api_model_requested,
                            "used_fallback_model": chat_res.used_fallback_model,
                            "retries": chat_res.retries,
                            "task_type": task.task_type,
                            "entry_point": task.entry_point,
                        },
                    )
                    append_jsonl(_out_path, record)
                    stats["completed"] += 1

                await asyncio.gather(*(_run_one(t, idx) for t, idx in work_items))
                if budget_event.is_set():
                    return stats

    return stats


async def run_cli_async(args: argparse.Namespace) -> Dict[str, Any]:
    all_models = load_models(args.models_yaml)
    benchmarks_cfg = load_benchmarks(args.benchmarks_yaml)

    model_names = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    models = select_models(all_models, stage=args.stage, model_names=model_names)

    if args.benchmarks:
        bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    else:
        bench_names = [
            bid
            for bid, cfg in benchmarks_cfg.items()
            if cfg.get("backend") != "harbor_pier" and cfg.get("task_type") != "harbor"
        ]

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]

    client_kwargs: Dict[str, Any] = {
        "allow_paid_fallback": not args.no_paid_fallback,
    }
    if args.max_openrouter_spend is not None:
        client_kwargs["max_openrouter_spend_usd"] = args.max_openrouter_spend

    async with ProviderClient(**client_kwargs) as client:
        stats = await run_parallel_matrix(
            client=client,
            models=models,
            benchmark_names=bench_names,
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=efforts,
            n=args.n,
            prompt_div=args.prompt_div,
            limit=args.limit,
            seed=args.seed,
            concurrency=args.concurrency,
            eval_workers=args.eval_workers,
            runs_dir=args.runs_dir,
        )
    return stats


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run resumable Parallel Best-of-N or Stage-1 Prompt Diversity experiments."
    )
    parser.add_argument("--stage", type=int, default=None, help="Filter models by rollout stage (1, 2, 3).")
    parser.add_argument("--models", type=str, default="", help="Comma-separated model IDs.")
    parser.add_argument("--benchmarks", type=str, default="", help="Comma-separated benchmark IDs.")
    parser.add_argument(
        "--efforts",
        type=str,
        default="min,max",
        help="Comma-separated effort tokens ('min,max' or explicit names).",
    )
    parser.add_argument("--n", type=int, default=8, help="Parallel attempts per task for small models.")
    parser.add_argument(
        "--prompt-div",
        action="store_true",
        help="Use 4 diversified prompt templates (mode=prompt_div).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Override per-benchmark task limit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--benchmarks-yaml", type=Path, default=Path("configs/benchmarks.yaml"))
    parser.add_argument("--max-openrouter-spend", type=float, default=None)
    parser.add_argument("--no-paid-fallback", action="store_true")
    args = parser.parse_args(argv)

    stats = asyncio.run(run_cli_async(args))
    print(
        f"run_parallel done: completed={stats['completed']} skipped={stats['skipped_existing']} "
        f"failed={stats['failed']} budget_stopped={stats['budget_stopped']}"
    )


if __name__ == "__main__":
    main()
