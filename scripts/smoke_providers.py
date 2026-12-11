#!/usr/bin/env python3
"""Live smoke test & verification script for Workstream 1 (configs, io_utils, providers)."""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ttc_study.io_utils import (
    ResumableJsonlWriter,
    attempt_dedup_key,
    load_attempts,
    make_attempt_key,
    save_raw_artifact,
    utc_now_iso,
)
from ttc_study.providers import (
    APIStatusError,
    BudgetExceededError,
    ChatResult,
    ProviderClient,
    load_benchmarks,
    load_models,
)
from ttc_study.schemas import AttemptRecord, ModelSpec, TestRunResult, UsageStats

TINY_PROMPT = "Write a Python function add(a, b) that returns the sum of a and b."


def _format_usage(u: UsageStats) -> Dict[str, Any]:
    return {
        "prompt_tokens": u.prompt_tokens,
        "cached_tokens": u.cached_tokens,
        "cache_creation_tokens": u.cache_creation_tokens,
        "completion_tokens": u.completion_tokens,
        "reasoning_tokens": u.reasoning_tokens,
        "total_tokens": u.total_tokens,
        "prefix_cache_hit_rate": round(u.prefix_cache_hit_rate, 4),
        "latency_s": round(u.latency_s, 3),
        "list_cost_usd": round(u.list_cost_usd, 8),
        "actual_spend_usd": round(u.actual_spend_usd, 8),
        "provider_reported_cost_usd": u.provider_reported_cost_usd,
        "active_flops": u.active_flops,
        "raw_usage": u.raw_usage,
    }


def verify_configs_and_io() -> Tuple[Dict[str, ModelSpec], Dict[str, Dict[str, Any]]]:
    models = load_models()
    benchmarks = load_benchmarks()
    assert len(models) == 9, f"Expected 9 models, got {len(models)}"
    assert len(benchmarks) == 8, f"Expected 8 benchmarks, got {len(benchmarks)}"

    # Verify io_utils resumable JSONL + flock + dedup + raw artifact saving
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "smoke.jsonl"
        writer = ResumableJsonlWriter(log_path)
        rec = AttemptRecord(
            task_id="smoke/0",
            benchmark="evalplus",
            tier=0,
            model_id="gpt-6-luna",
            provider="redivo",
            reasoning_effort="none",
            mode="parallel",
            attempt_idx=0,
            turn_idx=0,
            temperature=0.7,
            code_or_patch="def add(a, b):\n    return a + b\n",
            raw_response="```python\ndef add(a, b):\n    return a + b\n```",
            reasoning_text="",
            usage=UsageStats(prompt_tokens=20, cached_tokens=10, completion_tokens=15, total_tokens=35),
            visible=TestRunResult(passed_all=True, pass_rate=1.0, per_test=[True], exec_tag="ok"),
            hidden=TestRunResult(passed_all=True, pass_rate=1.0, per_test=[True], exec_tag="ok"),
            timestamp=utc_now_iso(),
        )
        assert writer.write(rec, skip_if_duplicate=True) is True
        assert writer.write(rec, skip_if_duplicate=True) is False  # dedup works
        assert writer.has_attempt("smoke/0", "gpt-6-luna", "none", "parallel", 0, 0)

        # Simulate interrupted run + corrupt trailing line
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write('{"truncated": true\n')

        resumed = ResumableJsonlWriter(log_path)
        expected_key = make_attempt_key("smoke/0", "gpt-6-luna", "none", "parallel", 0, 0)
        assert expected_key in resumed.completed_keys
        loaded = load_attempts(log_path, dedup=True)
        assert len(loaded) == 1
        assert attempt_dedup_key(loaded[0]) == expected_key

        art_path = save_raw_artifact(tmpdir, "sample.json", {"ok": True}, subdir="artifacts")
        assert art_path.is_file()

    print(f"[OK] Configs loaded: {len(models)} models, {len(benchmarks)} benchmarks")
    print("[OK] io_utils verified: flock JSONL append, dedup resume, corrupt-tail recovery, raw artifact write")
    return models, benchmarks


async def verify_kill_switch(models: Dict[str, ModelSpec]) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker_path = Path(tmpdir) / "spend_tracker.json"
        async with ProviderClient(
            max_openrouter_spend_usd=0.0,
            spend_tracker_path=tracker_path,
            max_retries=0,
        ) as client:
            paid_model = models["qwen4-35b-a3b"]
            try:
                await client.chat(
                    paid_model,
                    [{"role": "user", "content": TINY_PROMPT}],
                    reasoning_effort=paid_model.min_effort,
                )
            except BudgetExceededError as exc:
                print(f"[OK] OpenRouter hard $ kill-switch triggered before HTTP call: {exc}")
                return
            raise AssertionError("Expected BudgetExceededError for max_openrouter_spend_usd=0.0")


async def run_single_call(
    client: ProviderClient,
    model: ModelSpec,
    *,
    effort: Optional[str],
    temperature: float,
    messages: List[Dict[str, str]],
    label: str,
) -> Tuple[bool, Optional[ChatResult], Optional[str]]:
    try:
        res = await client.chat(
            model,
            messages,
            temperature=temperature,
            reasoning_effort=effort,
            session_id="smoke-providers-session",
        )
        return True, res, None
    except APIStatusError as exc:
        return False, None, f"HTTP {exc.status_code}: {exc.response_text}"
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def print_result(label: str, model_id: str, effort: Optional[str], ok: bool, res: Optional[ChatResult], err: Optional[str]) -> None:
    print(f"\n--- {label} | model={model_id} | reasoning_effort={effort!r} ---")
    if not ok or res is None:
        print(f"  STATUS: FAILED -> {err}")
        return
    print(f"  STATUS: OK")
    print(f"  api_model_returned: {res.api_model_returned!r}")
    print(f"  finish_reason:      {res.finish_reason!r}")
    print(f"  request_id:         {res.request_id!r}")
    print(f"  reasoning_len:      {len(res.reasoning_text)} chars")
    if res.reasoning_text:
        preview = res.reasoning_text[:160].replace("\n", "\\n")
        print(f"  reasoning_preview:  {preview!r}")
    content_preview = res.content[:200].replace("\n", "\\n")
    print(f"  content_preview:    {content_preview!r}")
    print(f"  usage:              {json.dumps(_format_usage(res.usage), indent=2)}")


async def run_redivo_smoke(models: Dict[str, ModelSpec], probe_efforts: bool = False) -> int:
    messages = [{"role": "user", "content": TINY_PROMPT}]
    failures = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tracker_path = Path(tmpdir) / "smoke_spend_tracker.json"
        async with ProviderClient(
            max_openrouter_spend_usd=0.0,
            spend_tracker_path=tracker_path,
            max_retries=2,
            timeout_s=180.0,
        ) as client:
            luna = models["gpt-6-luna"]
            sol = models["gpt-6.2-sol"]

            # 1. gpt-6-luna min effort
            min_candidates = ["none", "minimal", "low"] if probe_efforts else [luna.min_effort]
            if not probe_efforts and luna.min_effort not in ("none", "minimal", "low"):
                min_candidates = [luna.min_effort]
            min_worked = None
            for eff in min_candidates:
                ok, res, err = await run_single_call(
                    client, luna, effort=eff, temperature=0.7, messages=messages, label="luna_min"
                )
                print_result("gpt-6-luna (min effort probe)", luna.id, eff, ok, res, err)
                if ok and min_worked is None:
                    min_worked = eff
                    if not probe_efforts:
                        break
            if min_worked is None:
                failures += 1

            # 2. gpt-6-luna max effort
            max_candidates = ["max", "xhigh", "high"] if probe_efforts else [luna.max_effort]
            max_worked = None
            for eff in max_candidates:
                ok, res, err = await run_single_call(
                    client, luna, effort=eff, temperature=0.7, messages=messages, label="luna_max"
                )
                print_result("gpt-6-luna (max effort probe)", luna.id, eff, ok, res, err)
                if ok and max_worked is None:
                    max_worked = eff
                    if not probe_efforts:
                        break
            if max_worked is None:
                failures += 1

            # 3. gpt-6.2-sol xhigh (T=0.0)
            ok, res, err = await run_single_call(
                client, sol, effort=sol.max_effort, temperature=0.0, messages=messages, label="sol_xhigh"
            )
            print_result("gpt-6.2-sol (large ref xhigh)", sol.id, sol.max_effort, ok, res, err)
            if not ok:
                failures += 1

            # 4. Prefix-cache probe on gpt-6-luna (two identical long-prefix calls)
            long_prefix = (
                "You are a concise Python coding assistant. Follow PEP 8 and type annotations strictly.\n"
                + ("# Coding rubric rule: always handle integers and floats cleanly without side effects.\n" * 80)
            )
            cache_msgs = [
                {"role": "system", "content": long_prefix},
                {"role": "user", "content": TINY_PROMPT},
            ]
            eff_for_cache = min_worked or luna.min_effort
            ok1, res1, err1 = await run_single_call(
                client, luna, effort=eff_for_cache, temperature=0.0, messages=cache_msgs, label="cache_1"
            )
            ok2, res2, err2 = await run_single_call(
                client, luna, effort=eff_for_cache, temperature=0.0, messages=cache_msgs, label="cache_2"
            )
            print_result("gpt-6-luna (cache probe #1)", luna.id, eff_for_cache, ok1, res1, err1)
            print_result("gpt-6-luna (cache probe #2)", luna.id, eff_for_cache, ok2, res2, err2)

    return failures


async def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test provider client, configs, and Redivo AI models.")
    parser.add_argument(
        "--probe-efforts",
        action="store_true",
        help="Probe candidate min (none/minimal/low) and max (max/xhigh/high) effort strings on gpt-6-luna.",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Only verify configs, io_utils, and kill-switch without making live API calls.",
    )
    args = parser.parse_args()

    models, _ = verify_configs_and_io()
    await verify_kill_switch(models)

    if args.offline_only:
        return 0

    failures = await run_redivo_smoke(models, probe_efforts=args.probe_efforts)
    if failures:
        print(f"\n[WARN] Completed with {failures} failed probe group(s).")
        return 1
    print("\n[OK] All live Redivo smoke tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
