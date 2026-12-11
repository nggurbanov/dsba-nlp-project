"""Synthetic-test & randomized Listwise LLM Reranker selector runner (Lever 4).

CLI example:
    python -m ttc_study.runners.run_selectors \\
        --benchmarks evalplus,atcoder_2026 \\
        --generator-models gpt-6-luna \\
        --efforts min,max \\
        --verifiers self,gpt-6-luna
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ttc_study.providers import (
    BudgetExceededError,
    ChatResult,
    ProviderClient,
    load_benchmarks,
    load_models,
)
from ttc_study.runners._io_compat import (
    append_jsonl,
    load_attempts_dir,
    load_jsonl,
    selector_jsonl_path,
    selector_key,
    utc_now_iso,
)
from ttc_study.runners.prompts import (
    build_listwise_rerank_messages,
    build_synthetic_test_messages,
    parse_listwise_rerank_response,
    parse_synthetic_tests_response,
)
from ttc_study.runners.run_parallel import (
    _default_load_benchmark,
    resolve_efforts,
)
from ttc_study.schemas import AttemptRecord, ModelSpec, SelectorRecord, TaskItem

logger = logging.getLogger(__name__)


def _default_run_synthetic_tests_matrix(
    candidates: Sequence[str],
    synthetic_tests: Sequence[Dict[str, Any]],
    task: TaskItem,
    timeout_s: float = 4.0,
) -> List[List[Dict[str, Any]]]:
    from ttc_study.sandbox import run_synthetic_tests_matrix  # type: ignore

    return run_synthetic_tests_matrix(
        list(candidates), list(synthetic_tests), task, timeout_s=timeout_s
    )


def _fallback_task_from_attempt(rec: AttemptRecord) -> TaskItem:
    prompt_txt = ""
    for msg in rec.messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            prompt_txt = str(msg.get("content") or "")
            break
    task_type = str(rec.extra.get("task_type") or ("harbor" if rec.tier >= 3 else "function"))
    return TaskItem(
        task_id=rec.task_id,
        benchmark=rec.benchmark,
        tier=rec.tier,
        prompt=prompt_txt or f"Task {rec.benchmark}/{rec.task_id}",
        task_type=task_type,
        entry_point=rec.extra.get("entry_point"),
        starter_code="",
    )


def _tied_top_indices(cands: Sequence[AttemptRecord]) -> List[int]:
    """Return local indices of candidates tied at maximum visible pass rate."""
    if not cands:
        return []
    rates = []
    for c in cands:
        if c.visible.per_test:
            r = sum(1 for ok in c.visible.per_test if ok) / len(c.visible.per_test)
        else:
            r = float(c.visible.pass_rate)
        rates.append(r)
    max_r = max(rates)
    return [i for i, r in enumerate(rates) if abs(r - max_r) <= 1e-12]


def _load_existing_selector_keys(path: Path) -> Set[Tuple[str, str, str, str, str, str]]:
    keys: Set[Tuple[str, str, str, str, str, str]] = set()
    for row in load_jsonl(path):
        try:
            keys.add(selector_key(row))
        except KeyError:
            continue
    return keys


async def run_selectors_pipeline(
    *,
    client: ProviderClient,
    all_models: Dict[str, ModelSpec],
    benchmarks_cfg: Dict[str, Dict[str, Any]],
    benchmark_names: Optional[Sequence[str]] = None,
    generator_models: Optional[Sequence[str]] = None,
    effort_tokens: Optional[Sequence[str]] = None,
    verifier_tokens: Sequence[str] = ("self", "gpt-6-luna"),
    mode: str = "parallel",
    run_synthetic: bool = True,
    run_rerank: bool = True,
    num_synthetic_tests: int = 10,
    sandbox_timeout_s: float = 4.0,
    seed: int = 42,
    concurrency: int = 12,
    eval_workers: int = 8,
    runs_dir: Path = Path("data/runs"),
    selectors_dir: Path = Path("data/selectors"),
    limit: Optional[int] = None,
    load_benchmark_fn: Callable[..., List[TaskItem]] = _default_load_benchmark,
    run_synthetic_matrix_fn: Callable[..., List[List[Dict[str, Any]]]] = _default_run_synthetic_tests_matrix,
) -> Dict[str, Any]:
    """Run synthetic test generation + matrix execution and randomized listwise reranking."""
    selectors_dir = Path(selectors_dir)
    selectors_dir.mkdir(parents=True, exist_ok=True)

    attempts = load_attempts_dir(runs_dir)
    bench_filter: Optional[Set[str]] = None
    if benchmark_names:
        bench_filter = set(benchmark_names)
        if "atcoder_2026" in bench_filter:
            bench_filter.add("contestforge_2026")
        if "contestforge_2026" in bench_filter:
            bench_filter.add("atcoder_2026")
    gen_filter = set(generator_models) if generator_models else None

    # Resolve allowed efforts per generator model if effort_tokens provided
    allowed_efforts_by_model: Dict[str, Set[str]] = {}
    if effort_tokens:
        for mid, spec in all_models.items():
            allowed_efforts_by_model[mid] = set(resolve_efforts(spec, effort_tokens))

    # Group saved candidate pools by (benchmark, gen_model, gen_effort) -> task_id -> [AttemptRecord]
    pools: Dict[Tuple[str, str, str], Dict[str, List[AttemptRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in attempts:
        if rec.mode != mode:
            continue
        if bench_filter and rec.benchmark not in bench_filter:
            continue
        if gen_filter and rec.model_id not in gen_filter:
            continue
        spec = all_models.get(rec.model_id)
        if spec and spec.is_large_ref:
            continue
        if rec.model_id in allowed_efforts_by_model:
            if rec.reasoning_effort not in allowed_efforts_by_model[rec.model_id]:
                continue
        pools[(rec.benchmark, rec.model_id, rec.reasoning_effort)][rec.task_id].append(rec)

    for task_map in pools.values():
        for tid in task_map:
            task_map[tid].sort(key=lambda r: (r.attempt_idx, r.turn_idx))

    # Load TaskItems per benchmark present in pools (graceful fallback if unavailable)
    tasks_lookup: Dict[Tuple[str, str], TaskItem] = {}
    for bname in sorted({k[0] for k in pools.keys()}):
        bcfg = (
            benchmarks_cfg.get(bname)
            or (benchmarks_cfg.get("atcoder_2026") if bname == "contestforge_2026" else None)
            or (benchmarks_cfg.get("contestforge_2026") if bname == "atcoder_2026" else None)
            or {}
        )
        if bcfg.get("backend") == "harbor_pier" or bcfg.get("task_type") == "harbor":
            continue
        try:
            eff_limit = limit if limit is not None else bcfg.get("stage1_limit")
            for item in load_benchmark_fn(bname, limit=eff_limit, seed=seed):
                tasks_lookup[(bname, item.task_id)] = item
                tasks_lookup[(item.benchmark, item.task_id)] = item
        except Exception as exc:
            logger.warning(
                "Could not load TaskItems for %s (%s); will reconstruct minimal prompts from logs.",
                bname,
                exc,
            )

    api_sem = asyncio.Semaphore(max(1, concurrency))
    eval_sem = asyncio.Semaphore(max(1, eval_workers))
    budget_event = asyncio.Event()

    stats = {
        "synthetic_completed": 0,
        "synthetic_skipped": 0,
        "rerank_completed": 0,
        "rerank_skipped": 0,
        "rerank_no_tie": 0,
        "failed": 0,
        "budget_stopped": False,
        "output_files": [],
    }

    all_coros = []
    for (bname, gen_model_id, gen_effort), task_map in sorted(pools.items()):
        for v_tok in verifier_tokens:
            v_tok = v_tok.strip()
            if not v_tok:
                continue
            verifier_id = gen_model_id if v_tok.lower() == "self" else v_tok
            verifier_spec = all_models.get(verifier_id)
            if verifier_spec is None:
                raise ValueError(
                    f"Verifier model {verifier_id!r} (from token {v_tok!r}) not found in models.yaml"
                )

            # Use matching effort if self-verifier, else fixed verifier's min_effort (cheap fast verifier)
            if verifier_id == gen_model_id:
                verifier_effort = gen_effort
            else:
                verifier_effort = verifier_spec.min_effort or verifier_spec.max_effort or "none"

            syn_path = selector_jsonl_path(
                selectors_dir, bname, gen_model_id, gen_effort, verifier_id, "synthetic_tests"
            )
            rer_path = selector_jsonl_path(
                selectors_dir, bname, gen_model_id, gen_effort, verifier_id, "listwise_rerank"
            )
            existing_syn = _load_existing_selector_keys(syn_path) if run_synthetic else set()
            existing_rer = _load_existing_selector_keys(rer_path) if run_rerank else set()

            if run_synthetic and str(syn_path) not in stats["output_files"]:
                stats["output_files"].append(str(syn_path))
            if run_rerank and str(rer_path) not in stats["output_files"]:
                stats["output_files"].append(str(rer_path))

            async def _process_task(
                tid: str,
                cands: List[AttemptRecord],
                *,
                _bname: str = bname,
                _gen_id: str = gen_model_id,
                _gen_eff: str = gen_effort,
                _ver_spec: ModelSpec = verifier_spec,
                _ver_eff: str = verifier_effort,
                _syn_path: Path = syn_path,
                _rer_path: Path = rer_path,
                _existing_syn: Set[Tuple[str, str, str, str, str, str]] = existing_syn,
                _existing_rer: Set[Tuple[str, str, str, str, str, str]] = existing_rer,
            ) -> None:
                if budget_event.is_set() or not cands:
                    return
                task = tasks_lookup.get((_bname, tid)) or _fallback_task_from_attempt(cands[0])

                # 1. Synthetic Tests (single-turn Tiers 0-2)
                if run_synthetic and task.task_type != "harbor":
                    skey = (tid, _bname, _gen_id, _gen_eff, _ver_spec.id, "synthetic_tests")
                    if skey in _existing_syn:
                        stats["synthetic_skipped"] += 1
                    else:
                        syn_msgs = build_synthetic_test_messages(task, num_tests=num_synthetic_tests)
                        async with api_sem:
                            if budget_event.is_set():
                                return
                            try:
                                res: ChatResult = await client.chat(
                                    _ver_spec,
                                    syn_msgs,
                                    temperature=0.0,
                                    reasoning_effort=_ver_eff,
                                    session_id=f"syn-{_bname}-{tid}-{_gen_id}-{_ver_spec.id}",
                                )
                            except BudgetExceededError as exc:
                                logger.error("Budget kill-switch triggered in synthetic selector: %s", exc)
                                budget_event.set()
                                stats["budget_stopped"] = True
                                return
                            except Exception as exc:
                                logger.error(
                                    "Synthetic test gen failed (%s/%s, ver=%s): %s",
                                    _bname,
                                    tid,
                                    _ver_spec.id,
                                    exc,
                                )
                                stats["failed"] += 1
                                res = None  # type: ignore

                        if res is not None:
                            parsed_tests = parse_synthetic_tests_response(
                                res.content, task_type=task.task_type
                            )
                            cand_codes = [c.code_or_patch for c in cands]
                            if parsed_tests:
                                async with eval_sem:
                                    matrix = await asyncio.to_thread(
                                        run_synthetic_matrix_fn,
                                        cand_codes,
                                        parsed_tests,
                                        task,
                                        sandbox_timeout_s,
                                    )
                            else:
                                matrix = [[] for _ in cand_codes]

                            srec = SelectorRecord(
                                task_id=tid,
                                benchmark=_bname,
                                tier=task.tier,
                                generator_model_id=_gen_id,
                                generator_effort=_gen_eff,
                                verifier_model_id=_ver_spec.id,
                                selector_type="synthetic_tests",
                                generated_tests=parsed_tests,
                                candidate_test_matrix=matrix,
                                raw_prompt_messages=syn_msgs,
                                raw_response=res.content,
                                reasoning_text=res.reasoning_text,
                                finish_reason=res.finish_reason,
                                api_model_returned=res.api_model_returned,
                                request_id=res.request_id,
                                usage=res.usage,
                                timestamp=utc_now_iso(),
                                extra={
                                    "mode": mode,
                                    "verifier_effort": _ver_eff,
                                    "candidate_attempt_indices": [c.attempt_idx for c in cands],
                                    "n_parsed_tests": len(parsed_tests),
                                },
                            )
                            append_jsonl(_syn_path, srec)
                            stats["synthetic_completed"] += 1

                # 2. Randomized Listwise LLM Reranker (whenever >= 2 candidates tie at max visible pass rate)
                if run_rerank and not budget_event.is_set():
                    rkey = (tid, _bname, _gen_id, _gen_eff, _ver_spec.id, "listwise_rerank")
                    if rkey in _existing_rer:
                        stats["rerank_skipped"] += 1
                        return

                    tied_local = _tied_top_indices(cands)
                    if len(tied_local) < 2:
                        stats["rerank_no_tie"] += 1
                        return

                    # Reproducible randomized presentation order to eliminate position bias
                    rng = random.Random(
                        f"{seed}:{_bname}:{tid}:{_gen_id}:{_gen_eff}:{_ver_spec.id}:{mode}"
                    )
                    presented_local = list(tied_local)
                    rng.shuffle(presented_local)

                    cand_dicts = [
                        {"code_or_patch": c.code_or_patch, "visible": c.visible}
                        for c in cands
                    ]
                    rer_msgs, labels = build_listwise_rerank_messages(
                        task, cand_dicts, presented_local
                    )

                    async with api_sem:
                        if budget_event.is_set():
                            return
                        try:
                            rres: ChatResult = await client.chat(
                                _ver_spec,
                                rer_msgs,
                                temperature=0.0,
                                reasoning_effort=_ver_eff,
                                session_id=f"rerank-{_bname}-{tid}-{_gen_id}-{_ver_spec.id}",
                            )
                        except BudgetExceededError as exc:
                            logger.error("Budget kill-switch triggered in reranker: %s", exc)
                            budget_event.set()
                            stats["budget_stopped"] = True
                            return
                        except Exception as exc:
                            logger.error(
                                "Listwise rerank failed (%s/%s, ver=%s): %s",
                                _bname,
                                tid,
                                _ver_spec.id,
                                exc,
                            )
                            stats["failed"] += 1
                            return

                    chosen_local, rationale = parse_listwise_rerank_response(
                        rres.content, labels, presented_local
                    )
                    chosen_attempt_idx = (
                        int(cands[chosen_local].attempt_idx)
                        if (chosen_local is not None and 0 <= chosen_local < len(cands))
                        else None
                    )

                    rrec = SelectorRecord(
                        task_id=tid,
                        benchmark=_bname,
                        tier=task.tier,
                        generator_model_id=_gen_id,
                        generator_effort=_gen_eff,
                        verifier_model_id=_ver_spec.id,
                        selector_type="listwise_rerank",
                        rerank_candidate_indices=[int(cands[i].attempt_idx) for i in tied_local],
                        rerank_presented_order=[int(cands[i].attempt_idx) for i in presented_local],
                        rerank_chosen_cand_idx=chosen_attempt_idx,
                        rerank_rationale=rationale,
                        raw_prompt_messages=rer_msgs,
                        raw_response=rres.content,
                        reasoning_text=rres.reasoning_text,
                        finish_reason=rres.finish_reason,
                        api_model_returned=rres.api_model_returned,
                        request_id=rres.request_id,
                        usage=rres.usage,
                        timestamp=utc_now_iso(),
                        extra={
                            "mode": mode,
                            "verifier_effort": _ver_eff,
                            "presented_labels": labels,
                            "chosen_local_idx": chosen_local,
                        },
                    )
                    append_jsonl(_rer_path, rrec)
                    stats["rerank_completed"] += 1

            for tid, cs in sorted(task_map.items()):
                all_coros.append(_process_task(tid, cs))

    if all_coros:
        await asyncio.gather(*all_coros)

    return stats


async def run_cli_async(args: argparse.Namespace) -> Dict[str, Any]:
    all_models = load_models(args.models_yaml)
    benchmarks_cfg = load_benchmarks(args.benchmarks_yaml)

    bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()] or None
    gen_models = [m.strip() for m in args.generator_models.split(",") if m.strip()] or None
    efforts = [e.strip() for e in args.efforts.split(",") if e.strip()] or None
    verifiers = [v.strip() for v in args.verifiers.split(",") if v.strip()]

    client_kwargs: Dict[str, Any] = {
        "allow_paid_fallback": not args.no_paid_fallback,
    }
    if args.max_openrouter_spend is not None:
        client_kwargs["max_openrouter_spend_usd"] = args.max_openrouter_spend

    async with ProviderClient(**client_kwargs) as client:
        return await run_selectors_pipeline(
            client=client,
            all_models=all_models,
            benchmarks_cfg=benchmarks_cfg,
            benchmark_names=bench_names,
            generator_models=gen_models,
            effort_tokens=efforts,
            verifier_tokens=verifiers,
            mode=args.mode,
            run_synthetic=not args.skip_synthetic,
            run_rerank=not args.skip_rerank,
            num_synthetic_tests=args.num_tests,
            sandbox_timeout_s=args.timeout,
            seed=args.seed,
            concurrency=args.concurrency,
            eval_workers=args.eval_workers,
            runs_dir=args.runs_dir,
            selectors_dir=args.selectors_dir,
            limit=args.limit,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run synthetic-test matrix & randomized listwise reranker selectors."
    )
    parser.add_argument("--benchmarks", type=str, default="")
    parser.add_argument("--generator-models", type=str, default="")
    parser.add_argument("--efforts", type=str, default="min,max")
    parser.add_argument("--verifiers", type=str, default="self,gpt-6-luna")
    parser.add_argument("--mode", type=str, default="parallel")
    parser.add_argument("--num-tests", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=4.0)
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--selectors-dir", type=Path, default=Path("data/selectors"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--benchmarks-yaml", type=Path, default=Path("configs/benchmarks.yaml"))
    parser.add_argument("--max-openrouter-spend", type=float, default=None)
    parser.add_argument("--no-paid-fallback", action="store_true")
    args = parser.parse_args(argv)

    stats = asyncio.run(run_cli_async(args))
    print(
        f"run_selectors done: syn={stats['synthetic_completed']} (skip={stats['synthetic_skipped']}), "
        f"rerank={stats['rerank_completed']} (skip={stats['rerank_skipped']}, no_tie={stats['rerank_no_tie']}), "
        f"failed={stats['failed']}"
    )


if __name__ == "__main__":
    main()
