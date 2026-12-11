"""Iterative multi-turn append-only Sequential Self-Repair runner (up to max_turns).

CLI example:
    python -m ttc_study.runners.run_repair \\
        --models gpt-6-luna --benchmarks evalplus,atcoder_2026 --efforts min,max --max-turns 8
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
from collections import defaultdict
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
    attempt_from_dict,
    load_jsonl,
    run_jsonl_path,
    utc_now_iso,
)
from ttc_study.runners.prompts import (
    build_coding_messages,
    build_repair_followup_message,
)
from ttc_study.runners.run_parallel import (
    _default_evaluate_candidate,
    _default_extract_python_code,
    _default_load_benchmark,
    resolve_efforts,
    select_models,
)
from ttc_study.schemas import AttemptRecord, ModelSpec, TaskItem, TestRunResult

logger = logging.getLogger(__name__)


def _turn_snapshot(
    turn_idx: int,
    code: str,
    visible: TestRunResult,
    hidden: TestRunResult,
    chat_res: Optional[ChatResult],
    usage_dict: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "turn_idx": turn_idx,
        "code_len": len(code),
        "visible_passed_all": bool(visible.passed_all),
        "visible_pass_rate": float(visible.pass_rate),
        "visible_per_test": list(visible.per_test),
        "visible_exec_tag": visible.exec_tag,
        "visible_first_fail_detail": visible.first_fail_detail[:1000],
        "hidden_passed_all": bool(hidden.passed_all),
        "hidden_pass_rate": float(hidden.pass_rate),
        "hidden_exec_tag": hidden.exec_tag,
        "prompt_tokens": int(usage_dict.get("prompt_tokens", 0)),
        "cached_tokens": int(usage_dict.get("cached_tokens", 0)),
        "prefix_cache_hit_rate": float(usage_dict.get("prefix_cache_hit_rate", 0.0)),
        "completion_tokens": int(usage_dict.get("completion_tokens", 0)),
        "reasoning_tokens": int(usage_dict.get("reasoning_tokens", 0)),
        "latency_s": float(usage_dict.get("latency_s", 0.0)),
        "list_cost_usd": float(usage_dict.get("list_cost_usd", 0.0)),
        "request_id": chat_res.request_id if chat_res else "",
        "finish_reason": chat_res.finish_reason if chat_res else "",
    }


def _visible_fully_passed(res: TestRunResult) -> bool:
    if res.per_test:
        return all(res.per_test)
    return bool(res.passed_all and res.pass_rate >= 1.0 - 1e-9)


def _load_existing_repair_turns(out_path: Path) -> Dict[str, List[AttemptRecord]]:
    """Load saved repair turns grouped by task_id, sorted by turn_idx."""
    by_task: Dict[str, Dict[int, AttemptRecord]] = defaultdict(dict)
    for row in load_jsonl(out_path):
        try:
            rec = attempt_from_dict(row)
        except Exception:
            continue
        if rec.mode == "repair":
            by_task[rec.task_id][rec.turn_idx] = rec
    return {
        tid: [turns[t] for t in sorted(turns.keys())]
        for tid, turns in by_task.items()
    }


def _load_parallel_turn0_map(
    runs_dir: Path, benchmark: str, model_id: str, effort: str
) -> Dict[str, AttemptRecord]:
    par_path = run_jsonl_path(runs_dir, benchmark, model_id, effort, "parallel")
    out: Dict[str, AttemptRecord] = {}
    for row in load_jsonl(par_path):
        try:
            rec = attempt_from_dict(row)
        except Exception:
            continue
        if rec.attempt_idx == 0 and rec.turn_idx == 0 and rec.task_id not in out:
            out[rec.task_id] = rec
    return out


async def run_repair_matrix(
    *,
    client: ProviderClient,
    models: Sequence[ModelSpec],
    benchmark_names: Sequence[str],
    benchmarks_cfg: Dict[str, Dict[str, Any]],
    effort_tokens: Sequence[str] = ("min", "max"),
    max_turns: int = 8,
    reuse_turn0: bool = False,
    limit: Optional[int] = None,
    seed: int = 42,
    concurrency: int = 12,
    eval_workers: int = 8,
    runs_dir: Path = Path("data/runs"),
    load_benchmark_fn: Callable[..., List[TaskItem]] = _default_load_benchmark,
    evaluate_candidate_fn: Callable[..., TestRunResult] = _default_evaluate_candidate,
    extract_code_fn: Callable[..., str] = _default_extract_python_code,
) -> Dict[str, Any]:
    """Run resumable append-only multi-turn Sequential Self-Repair across models x benchmarks."""
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    task_sem = asyncio.Semaphore(max(1, concurrency))
    eval_sem = asyncio.Semaphore(max(1, eval_workers))

    tasks_by_bench: Dict[str, List[TaskItem]] = {}
    for bname in benchmark_names:
        bcfg = (
            benchmarks_cfg.get(bname)
            or (benchmarks_cfg.get("atcoder_2026") if bname == "contestforge_2026" else None)
            or (benchmarks_cfg.get("contestforge_2026") if bname == "atcoder_2026" else None)
            or {}
        )
        if not bcfg.get("supports_repair", True) or bcfg.get("task_type") == "harbor":
            logger.info("Skipping benchmark %s (supports_repair=False).", bname)
            continue
        eff_limit = limit if limit is not None else bcfg.get("stage1_limit")
        tasks_by_bench[bname] = load_benchmark_fn(bname, limit=eff_limit, seed=seed)
        logger.info("Loaded %d tasks for repair on %s", len(tasks_by_bench[bname]), bname)

    stats = {
        "tasks_total": 0,
        "tasks_skipped_done": 0,
        "turns_logged": 0,
        "early_stops": 0,
        "failed_calls": 0,
        "budget_stopped": False,
        "output_files": [],
    }
    budget_event = asyncio.Event()

    for bname, tasks in tasks_by_bench.items():
        bcfg = benchmarks_cfg.get(bname, {})
        bench_max_turns = min(max_turns, int(bcfg.get("max_repair_turns", max_turns)))

        for spec in models:
            if spec.is_large_ref:
                logger.info("Skipping large ref %s in sequential self-repair.", spec.id)
                continue

            efforts = resolve_efforts(spec, effort_tokens)
            for effort in efforts:
                out_path = run_jsonl_path(runs_dir, bname, spec.id, effort, "repair")
                if str(out_path) not in stats["output_files"]:
                    stats["output_files"].append(str(out_path))

                existing_by_task = _load_existing_repair_turns(out_path)
                par_turn0_map = (
                    _load_parallel_turn0_map(runs_dir, bname, spec.id, effort)
                    if reuse_turn0
                    else {}
                )

                async def _run_task_trajectory(
                    task: TaskItem,
                    *,
                    _spec: ModelSpec = spec,
                    _effort: str = effort,
                    _out_path: Path = out_path,
                    _bname: str = bname,
                    _max_t: int = bench_max_turns,
                    _existing_map: Dict[str, List[AttemptRecord]] = existing_by_task,
                    _par0_map: Dict[str, AttemptRecord] = par_turn0_map,
                ) -> None:
                    stats["tasks_total"] += 1
                    saved_turns = _existing_map.get(task.task_id, [])

                    # Check if trajectory already completed (early-stopped or reached max_turns)
                    if saved_turns:
                        if any(_visible_fully_passed(r.visible) for r in saved_turns):
                            stats["tasks_skipped_done"] += 1
                            return
                        if saved_turns[-1].turn_idx >= _max_t - 1:
                            stats["tasks_skipped_done"] += 1
                            return

                    # Reconstruct append-only message history & turn_history if resuming mid-trajectory
                    if saved_turns:
                        last = saved_turns[-1]
                        messages: List[Dict[str, Any]] = list(last.messages)
                        messages.append({"role": "assistant", "content": last.raw_response})
                        messages.append(
                            build_repair_followup_message(
                                task, last.visible, turn_idx=last.turn_idx + 1
                            )
                        )
                        turn_history: List[Dict[str, Any]] = list(last.turn_history)
                        start_turn = last.turn_idx + 1
                    else:
                        messages = build_coding_messages(task, template_id="default")
                        turn_history = []
                        start_turn = 0

                    session_id = f"repair-{_bname}-{task.task_id}-{_spec.id}-{_effort}"

                    async with task_sem:
                        for t_idx in range(start_turn, _max_t):
                            if budget_event.is_set():
                                return

                            # Optional Turn-0 reuse from saved parallel attempt 0
                            if t_idx == 0 and reuse_turn0 and task.task_id in _par0_map:
                                p0 = _par0_map[task.task_id]
                                code = p0.code_or_patch
                                visible_res = p0.visible
                                hidden_res = p0.hidden
                                raw_resp = p0.raw_response
                                reas_text = p0.reasoning_text
                                usage = p0.usage
                                finish_reason = p0.finish_reason
                                api_model_ret = p0.api_model_returned
                                req_id = p0.request_id
                                provider_used = p0.provider
                                extra_meta = {
                                    **p0.extra,
                                    "reused_from_parallel_attempt0": True,
                                }
                                if p0.messages:
                                    messages = list(p0.messages)
                                snap = _turn_snapshot(
                                    0, code, visible_res, hidden_res, None, dataclasses.asdict(usage)
                                )
                                snap["request_id"] = req_id
                                snap["finish_reason"] = finish_reason
                                turn_history.append(snap)
                            else:
                                try:
                                    chat_res: ChatResult = await client.chat(
                                        _spec,
                                        messages,
                                        temperature=0.7,
                                        reasoning_effort=_effort,
                                        session_id=session_id,
                                    )
                                except BudgetExceededError as exc:
                                    logger.error("Budget kill-switch triggered: %s", exc)
                                    budget_event.set()
                                    stats["budget_stopped"] = True
                                    return
                                except Exception as exc:
                                    logger.error(
                                        "Repair API call failed for %s/%s (%s eff=%s turn=%d): %s",
                                        _bname,
                                        task.task_id,
                                        _spec.id,
                                        _effort,
                                        t_idx,
                                        exc,
                                    )
                                    stats["failed_calls"] += 1
                                    return

                                code = extract_code_fn(
                                    chat_res.content, starter_code=task.starter_code or None
                                )
                                async with eval_sem:
                                    visible_res = await asyncio.to_thread(
                                        evaluate_candidate_fn, task, code, "visible"
                                    )
                                    hidden_res = await asyncio.to_thread(
                                        evaluate_candidate_fn, task, code, "hidden"
                                    )

                                raw_resp = chat_res.content
                                reas_text = chat_res.reasoning_text
                                usage = chat_res.usage
                                finish_reason = chat_res.finish_reason
                                api_model_ret = chat_res.api_model_returned
                                req_id = chat_res.request_id
                                provider_used = chat_res.provider_used or _spec.provider
                                extra_meta = {
                                    "api_model_requested": chat_res.api_model_requested,
                                    "used_fallback_model": chat_res.used_fallback_model,
                                    "retries": chat_res.retries,
                                    "session_id": session_id,
                                    "task_type": task.task_type,
                                    "entry_point": task.entry_point,
                                }
                                snap = _turn_snapshot(
                                    t_idx,
                                    code,
                                    visible_res,
                                    hidden_res,
                                    chat_res,
                                    dataclasses.asdict(usage),
                                )
                                turn_history.append(snap)

                            record = AttemptRecord(
                                task_id=task.task_id,
                                benchmark=task.benchmark,
                                tier=task.tier,
                                model_id=_spec.id,
                                provider=provider_used,
                                reasoning_effort=_effort,
                                mode="repair",
                                attempt_idx=0,
                                turn_idx=t_idx,
                                temperature=0.7,
                                code_or_patch=code,
                                raw_response=raw_resp,
                                reasoning_text=reas_text,
                                usage=usage,
                                visible=visible_res,
                                hidden=hidden_res,
                                timestamp=utc_now_iso(),
                                prompt_template_id="default" if t_idx == 0 else "repair_followup",
                                messages=list(messages),
                                finish_reason=finish_reason,
                                api_model_returned=api_model_ret,
                                request_id=req_id,
                                seed=None,
                                turn_history=list(turn_history),
                                extra=extra_meta,
                            )
                            append_jsonl(_out_path, record)
                            stats["turns_logged"] += 1

                            # Early stop if 100% visible tests pass!
                            if _visible_fully_passed(visible_res):
                                stats["early_stops"] += 1
                                break

                            # If benchmark task has zero visible tests at all, there is no visible
                            # test feedback to repair from, so stop after turn 0 cleanly.
                            if not task.visible_tests and not visible_res.per_test:
                                break

                            # Strictly append-only conversation update so prefix cache stays hot
                            if t_idx + 1 < _max_t:
                                messages = list(messages)
                                messages.append({"role": "assistant", "content": raw_resp})
                                messages.append(
                                    build_repair_followup_message(
                                        task, visible_res, turn_idx=t_idx + 1
                                    )
                                )

                await asyncio.gather(*(_run_task_trajectory(t) for t in tasks))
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
            if cfg.get("supports_repair", True) and cfg.get("task_type") != "harbor"
        ]

    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()]

    client_kwargs: Dict[str, Any] = {
        "allow_paid_fallback": not args.no_paid_fallback,
    }
    if args.max_openrouter_spend is not None:
        client_kwargs["max_openrouter_spend_usd"] = args.max_openrouter_spend

    async with ProviderClient(**client_kwargs) as client:
        return await run_repair_matrix(
            client=client,
            models=models,
            benchmark_names=bench_names,
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=efforts,
            max_turns=args.max_turns,
            reuse_turn0=args.reuse_turn0,
            limit=args.limit,
            seed=args.seed,
            concurrency=args.concurrency,
            eval_workers=args.eval_workers,
            runs_dir=args.runs_dir,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run resumable append-only multi-turn Sequential Self-Repair experiments."
    )
    parser.add_argument("--stage", type=int, default=None)
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--benchmarks", type=str, default="")
    parser.add_argument("--efforts", type=str, default="min,max")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument(
        "--reuse-turn0",
        action="store_true",
        help="Optionally bootstrap turn 0 from saved parallel attempt_idx=0.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--benchmarks-yaml", type=Path, default=Path("configs/benchmarks.yaml"))
    parser.add_argument("--max-openrouter-spend", type=float, default=None)
    parser.add_argument("--no-paid-fallback", action="store_true")
    args = parser.parse_args(argv)

    stats = asyncio.run(run_cli_async(args))
    print(
        f"run_repair done: tasks={stats['tasks_total']} skipped={stats['tasks_skipped_done']} "
        f"turns_logged={stats['turns_logged']} early_stops={stats['early_stops']} "
        f"failed={stats['failed_calls']}"
    )


if __name__ == "__main__":
    main()
