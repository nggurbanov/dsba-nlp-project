"""Two-layer error taxonomy labeling (Layer 1 auto + Layer 2 gpt-6.2-sol judge)
and Confident Consensus / Error Survival offline analysis (Lever 9 / RQ5).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ttc_study.analysis.evaluate_offline import (
    DEFAULT_NS,
    _cell_behavioral_token,
    _normalize_output_str,
    _select_naive_subset,
    _subset_indices,
    bootstrap_ci,
    classify_effort_bucket,
    load_model_specs,
    visible_score_at_bandwidth,
)
from ttc_study.providers import ProviderClient, load_models
from ttc_study.runners._io_compat import (
    append_jsonl,
    attempt_key,
    load_attempts_dir,
    load_jsonl,
    load_selectors_dir,
    utc_now_iso,
)
from ttc_study.runners.prompts import _extract_json_blob, _truncate
from ttc_study.schemas import AttemptRecord, ModelSpec, SelectorRecord, UsageStats

logger = logging.getLogger(__name__)

VALID_LAYER1_TAGS = (
    "ok",
    "syntax_error",
    "runtime_error",
    "timeout",
    "wrong_output",
    "tool_format_error",
)

VALID_LAYER2_LABELS = (
    "ok",
    "syntax_or_format",
    "incorrect_logic",
    "misunderstanding_specification",
)


# ---------------------------------------------------------------------------
# Layer 1 Automatic Execution Tagging + False-Pass Flag
# ---------------------------------------------------------------------------


def derive_layer1_tag(rec: AttemptRecord) -> str:
    """Standardized Layer 1 automatic execution tag for an AttemptRecord."""
    if rec.hidden.passed_all:
        return "ok"

    tag = (rec.hidden.exec_tag or "").strip().lower()
    if tag in VALID_LAYER1_TAGS and tag != "ok":
        return tag

    code = (rec.code_or_patch or "").strip()
    if not code:
        return "tool_format_error" if rec.tier >= 3 else "syntax_error"

    blob = " ".join(
        [
            rec.hidden.error_summary or "",
            rec.hidden.first_fail_detail or "",
            rec.hidden.stderr or "",
        ]
    ).lower()
    if any(tok in blob for tok in ("syntaxerror", "indentationerror", "taberror", "parse error")):
        return "syntax_error"
    if any(tok in blob for tok in ("timeout", "timed out", "tle", "time limit")):
        return "timeout"
    if any(tok in blob for tok in ("tool_format", "invalid tool", "malformed patch", "apply_patch")):
        return "tool_format_error"
    if any(
        tok in blob
        for tok in (
            "typeerror",
            "valueerror",
            "indexerror",
            "keyerror",
            "zerodivisionerror",
            "attributeerror",
            "nameerror",
            "recursionerror",
            "memoryerror",
            "importerror",
            "modulenotfounderror",
            "runtimeerror",
            "traceback (most recent call last)",
        )
    ):
        if "assertionerror" in blob and "traceback" in blob:
            # AssertionError in unit tests usually signifies wrong output unless another exception occurred
            non_assert = re.search(
                r"\b(?!assertion)[a-z]+error\b", blob
            )
            return "runtime_error" if non_assert else "wrong_output"
        return "runtime_error"
    return "wrong_output"


def is_false_pass(rec: AttemptRecord) -> bool:
    """True iff candidate passed 100% of visible tests (at least 1 test) yet failed hidden tests."""
    if rec.hidden.passed_all:
        return False
    if rec.visible.per_test:
        return all(rec.visible.per_test)
    return bool(rec.visible.passed_all and rec.visible.pass_rate >= 1.0 - 1e-9)


def _extract_problem_spec_from_attempt(
    rec: AttemptRecord,
    task_prompts: Optional[Dict[Tuple[str, str], str]] = None,
) -> str:
    if task_prompts and (rec.benchmark, rec.task_id) in task_prompts:
        return task_prompts[(rec.benchmark, rec.task_id)]
    for msg in rec.messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = str(msg.get("content") or "").strip()
            if content:
                return content
    return f"Benchmark: {rec.benchmark}, Task ID: {rec.task_id}"


# ---------------------------------------------------------------------------
# Layer 2 Semantic Root-Cause Judge (Single Frontier Model: gpt-6.2-sol)
# ---------------------------------------------------------------------------


def build_error_judge_messages(
    rec: AttemptRecord,
    layer1_tag: str,
    false_pass_flag: bool,
    problem_spec: str,
) -> List[Dict[str, str]]:
    """Build strict structured JSON rubric prompt for Layer 2 root-cause labeling."""
    system_msg = (
        "You are an expert software engineering researcher performing strict, reproducible "
        "root-cause error taxonomy labeling for a coding benchmark study. "
        "Given a problem specification, a failing candidate solution, and hidden test failure "
        "diagnostics, classify the PRIMARY root cause into EXACTLY ONE of two semantic labels:\n"
        '1. "incorrect_logic": The solution understood the specification, I/O contract, constraints, '
        "and requirements, but failed due to an algorithmic/implementation bug (e.g., off-by-one, "
        "wrong formula/DP transition, unhandled algorithmic case, wrong data structure, runtime bug, "
        "or suboptimal complexity causing TLE).\n"
        '2. "misunderstanding_specification": The solution fundamentally misread, ignored, or violated '
        "an explicit or implicit requirement of the problem statement (e.g., wrong input/output format, "
        "wrong tie-breaking or sorting rule, wrong indexing/units/return type, solving a subtly different "
        "problem, or ignoring stated constraints/edge-case rules).\n\n"
        "Respond ONLY with a strict JSON object inside a ```json block:\n"
        '{"label": "incorrect_logic" | "misunderstanding_specification", '
        '"confidence": <float 0.0-1.0>, '
        '"evidence": "<1-2 crisp sentences citing exact code & spec evidence>"}'
    )

    fail_detail = (
        rec.hidden.first_fail_detail
        or rec.hidden.error_summary
        or rec.hidden.stderr
        or "Hidden test suite failed."
    )

    user_parts = [
        f"## Problem Specification ({rec.benchmark} / {rec.task_id})\n{_truncate(problem_spec, 4500)}",
        f"## Candidate Code / Patch\n```python\n{_truncate(rec.code_or_patch or '', 4000)}\n```",
        (
            "## Execution Diagnostics\n"
            f"- Layer 1 execution tag: `{layer1_tag}`\n"
            f"- Visible pass rate: `{rec.visible.pass_rate:.2f}` (passed_all={rec.visible.passed_all})\n"
            f"- Hidden pass rate: `{rec.hidden.pass_rate:.2f}` (passed_all={rec.hidden.passed_all})\n"
            f"- Automatic False-Pass (overfit visible): `{false_pass_flag}`\n"
            f"- Failure detail:\n```\n{_truncate(fail_detail, 2200)}\n```"
        ),
        (
            'Return strictly JSON: `{"label": "incorrect_logic" | "misunderstanding_specification", '
            '"confidence": 0.0..1.0, "evidence": "..."}`.'
        ),
    ]

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def parse_error_judge_response(raw_text: str) -> Tuple[str, float, str]:
    """Parse Layer 2 judge JSON into (label, confidence, evidence)."""
    blob = _extract_json_blob(raw_text)
    label_raw = ""
    conf = 0.5
    evidence = ""

    if isinstance(blob, dict):
        label_raw = str(blob.get("label") or blob.get("root_cause") or blob.get("category") or "").strip().lower()
        try:
            conf = float(blob.get("confidence", 0.7))
            conf = min(1.0, max(0.0, conf))
        except (TypeError, ValueError):
            conf = 0.7
        evidence = str(blob.get("evidence") or blob.get("rationale") or blob.get("reason") or "").strip()

    if "misunderstand" in label_raw or "spec" in label_raw:
        return "misunderstanding_specification", conf, evidence
    if "logic" in label_raw or "algorithm" in label_raw:
        return "incorrect_logic", conf, evidence

    # Fallback regex search on raw text
    low = (raw_text or "").lower()
    if "misunderstanding_specification" in low:
        return "misunderstanding_specification", conf, evidence or _truncate(raw_text, 240)
    if "incorrect_logic" in low:
        return "incorrect_logic", conf, evidence or _truncate(raw_text, 240)
    return "incorrect_logic", 0.3, evidence or _truncate(raw_text or "unparseable judge response", 240)


async def label_attempts_async(
    attempts: Sequence[AttemptRecord],
    *,
    labels_path: Path,
    client: Optional[ProviderClient] = None,
    judge_model: Optional[ModelSpec] = None,
    judge_effort: Optional[str] = None,
    task_prompts: Optional[Dict[Tuple[str, str], str]] = None,
    concurrency: int = 16,
    offline_only: bool = False,
    judge_syntax: bool = False,
    max_judge: Optional[int] = None,
) -> Dict[Tuple[str, str, str, str, str, int, int], Dict[str, Any]]:
    """Run resumable Layer 1 + Layer 2 labeling across attempts and persist to JSONL."""
    existing: Dict[Tuple[str, str, str, str, str, int, int], Dict[str, Any]] = {}
    for row in load_jsonl(labels_path):
        try:
            k = (
                str(row["benchmark"]),
                str(row["task_id"]),
                str(row["model_id"]),
                str(row["reasoning_effort"]),
                str(row["mode"]),
                int(row["attempt_idx"]),
                int(row["turn_idx"]),
            )
            existing[k] = row
        except KeyError:
            continue

    to_judge: List[Tuple[Tuple[str, str, str, str, str, int, int], AttemptRecord, str, bool]] = []

    for rec in attempts:
        k = (
            rec.benchmark,
            rec.task_id,
            rec.model_id,
            rec.reasoning_effort,
            rec.mode,
            int(rec.attempt_idx),
            int(rec.turn_idx),
        )
        if k in existing:
            continue

        l1 = derive_layer1_tag(rec)
        fp = is_false_pass(rec)

        # Passing attempts & deterministic syntax/format failures don't require LLM judge call
        if l1 == "ok":
            row = _make_label_record(rec, l1, "ok", 1.0, "Passed all hidden tests.", fp)
            append_jsonl(labels_path, row)
            existing[k] = row
        elif l1 in ("syntax_error", "tool_format_error") and not judge_syntax:
            row = _make_label_record(
                rec,
                l1,
                "syntax_or_format",
                1.0,
                f"Automatic Layer 1 deterministic tag: {l1}.",
                fp,
            )
            append_jsonl(labels_path, row)
            existing[k] = row
        else:
            if not offline_only:
                to_judge.append((k, rec, l1, fp))

    if max_judge is not None and len(to_judge) > max_judge:
        to_judge = to_judge[:max_judge]

    if to_judge and not offline_only:
        if client is None or judge_model is None:
            raise ValueError("ProviderClient and judge_model are required when offline_only=False.")

        sem = asyncio.Semaphore(max(1, concurrency))
        eff = judge_effort or judge_model.max_effort or "xhigh"

        async def _judge_one(
            k: Tuple[str, str, str, str, str, int, int],
            rec: AttemptRecord,
            l1: str,
            fp: bool,
        ) -> None:
            spec_text = _extract_problem_spec_from_attempt(rec, task_prompts)
            messages = build_error_judge_messages(rec, l1, fp, spec_text)
            async with sem:
                try:
                    res = await client.chat(
                        judge_model,
                        messages,
                        temperature=0.0,
                        reasoning_effort=eff,
                        session_id=f"errjudge-{rec.benchmark}-{rec.task_id}",
                    )
                except Exception as exc:
                    logger.error("Error judge failed on %s: %s", k, exc)
                    return

            l2, conf, ev = parse_error_judge_response(res.content)
            row = _make_label_record(
                rec,
                l1,
                l2,
                conf,
                ev,
                fp,
                judge_model_id=judge_model.id,
                messages=messages,
                raw_response=res.content,
                reasoning_text=res.reasoning_text,
                finish_reason=res.finish_reason,
                api_model_returned=res.api_model_returned,
                request_id=res.request_id,
                usage=res.usage,
            )
            append_jsonl(labels_path, row)
            existing[k] = row

        await asyncio.gather(*(_judge_one(k, rec, l1, fp) for k, rec, l1, fp in to_judge))

    return existing


def _make_label_record(
    rec: AttemptRecord,
    layer1_tag: str,
    layer2_label: str,
    confidence: float,
    evidence: str,
    false_pass_flag: bool,
    *,
    judge_model_id: str = "automatic",
    messages: Optional[List[Dict[str, Any]]] = None,
    raw_response: str = "",
    reasoning_text: str = "",
    finish_reason: str = "",
    api_model_returned: str = "",
    request_id: str = "",
    usage: Optional[UsageStats] = None,
) -> Dict[str, Any]:
    u = usage or UsageStats()
    return {
        "benchmark": rec.benchmark,
        "task_id": rec.task_id,
        "tier": rec.tier,
        "model_id": rec.model_id,
        "reasoning_effort": rec.reasoning_effort,
        "mode": rec.mode,
        "attempt_idx": int(rec.attempt_idx),
        "turn_idx": int(rec.turn_idx),
        "layer1_tag": layer1_tag,
        "layer2_label": layer2_label,
        "confidence": round(float(confidence), 4),
        "evidence": evidence,
        "false_pass": bool(false_pass_flag),
        "judge_model_id": judge_model_id,
        "raw_prompt_messages": messages or [],
        "raw_response": raw_response,
        "reasoning_text": reasoning_text,
        "finish_reason": finish_reason,
        "api_model_returned": api_model_returned,
        "request_id": request_id,
        "usage": {
            "prompt_tokens": u.prompt_tokens,
            "cached_tokens": u.cached_tokens,
            "completion_tokens": u.completion_tokens,
            "reasoning_tokens": u.reasoning_tokens,
            "total_tokens": u.total_tokens,
            "latency_s": u.latency_s,
            "list_cost_usd": u.list_cost_usd,
            "actual_spend_usd": u.actual_spend_usd,
            "raw_usage": u.raw_usage,
        },
        "timestamp": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Error Survival Across N=1..8 (Parallel vs. Repair)
# ---------------------------------------------------------------------------


def compute_error_survival(
    attempts: Sequence[AttemptRecord],
    labels: Dict[Tuple[str, str, str, str, str, int, int], Dict[str, Any]],
    models: Dict[str, ModelSpec],
    ns: Sequence[int] = DEFAULT_NS,
) -> List[Dict[str, Any]]:
    """Track survival probability of every Layer 1 & Layer 2 error class as N grows 1 -> 8."""
    # Split cleanly by scope ("single_turn" tier<=2 vs "docker" tier>=3) so
    # survival curves NEVER mix 443 tasks at N=1..4 with 393 tasks at N=8.
    grouped_parallel: Dict[
        Tuple[str, str, str, str], Dict[Tuple[str, str], List[AttemptRecord]]
    ] = defaultdict(lambda: defaultdict(list))
    grouped_repair: Dict[
        Tuple[str, str, str], Dict[Tuple[str, str], List[AttemptRecord]]
    ] = defaultdict(lambda: defaultdict(list))
    for rec in attempts:
        scope = "docker" if int(getattr(rec, "tier", 0)) >= 3 else "single_turn"
        tk = (rec.benchmark, rec.task_id)
        if rec.mode == "repair":
            grouped_repair[(scope, rec.model_id, rec.reasoning_effort)][tk].append(rec)
        else:
            grouped_parallel[(scope, rec.model_id, rec.reasoning_effort, rec.mode)][tk].append(rec)

    def _get_tags(rec: AttemptRecord) -> Tuple[str, str, bool]:
        k = (
            rec.benchmark,
            rec.task_id,
            rec.model_id,
            rec.reasoning_effort,
            rec.mode,
            int(rec.attempt_idx),
            int(rec.turn_idx),
        )
        row = labels.get(k)
        if row:
            return (
                str(row.get("layer1_tag") or derive_layer1_tag(rec)),
                str(row.get("layer2_label") or ("ok" if rec.hidden.passed_all else "unlabeled")),
                bool(row.get("false_pass", is_false_pass(rec))),
            )
        l1 = derive_layer1_tag(rec)
        l2 = "ok" if l1 == "ok" else ("syntax_or_format" if l1 in ("syntax_error", "tool_format_error") else "unlabeled")
        return l1, l2, is_false_pass(rec)

    rows: List[Dict[str, Any]] = []

    # Parallel & prompt_div survival curves (strictly matched per scope!)
    for (scope, model_id, effort, mode), task_map in sorted(grouped_parallel.items()):
        spec = models.get(model_id)
        is_ref = bool(spec and spec.is_large_ref)
        model_ns = [1] if is_ref else list(ns)
        bucket = classify_effort_bucket(effort, spec)

        # Determine max N supported by at least 80% of tasks in this scope so every N
        # in the curve uses the exact same matched task cohort.
        max_avail = [len(cands) for cands in task_map.values()]
        eligible_ns = [
            n for n in model_ns if sum(1 for m in max_avail if m >= n) >= max(1, int(0.8 * len(task_map)))
        ]
        if not eligible_ns:
            eligible_ns = [1]
        max_cohort_n = max(eligible_ns)
        matched_tasks = {tk: cands for tk, cands in task_map.items() if len(cands) >= max_cohort_n}

        for n in eligible_ns:
            l1_totals = Counter({t: 0.0 for t in VALID_LAYER1_TAGS})
            l2_totals = Counter({t: 0.0 for t in (*VALID_LAYER2_LABELS, "unlabeled")})
            fp_total = 0.0
            n_tasks = 0

            for tk, cands in matched_tasks.items():
                if len(cands) < n:
                    continue
                cands_sorted = sorted(cands, key=lambda r: r.attempt_idx)
                vis_rates = [visible_score_at_bandwidth(c, "all")[0] for c in cands_sorted]
                tags = [_get_tags(c) for c in cands_sorted]
                subsets = _subset_indices(len(cands_sorted), n)
                inv_sub = 1.0 / len(subsets)

                for sub in subsets:
                    winners = _select_naive_subset(sub, vis_rates)
                    w_weight = inv_sub / len(winners)
                    for w in winners:
                        l1, l2, fp = tags[w]
                        l1_totals[l1] += w_weight
                        l2_totals[l2] += w_weight
                        if fp:
                            fp_total += w_weight
                n_tasks += 1

            if n_tasks == 0:
                continue
            row: Dict[str, Any] = {
                "scope": scope,
                "model_id": model_id,
                "reasoning_effort": effort,
                "effort_bucket": bucket,
                "mode": mode,
                "n": n,
                "n_tasks": n_tasks,
                "false_pass_rate": round(fp_total / n_tasks, 6),
            }
            for t in VALID_LAYER1_TAGS:
                row[f"l1_{t}"] = round(l1_totals[t] / n_tasks, 6)
            for t in (*VALID_LAYER2_LABELS, "unlabeled"):
                row[f"l2_{t}"] = round(l2_totals[t] / n_tasks, 6)
            rows.append(row)

    # Sequential self-repair survival curves
    for (scope, model_id, effort), task_map in sorted(grouped_repair.items()):
        spec = models.get(model_id)
        bucket = classify_effort_bucket(effort, spec)
        for max_t in ns:
            l1_totals = Counter({t: 0.0 for t in VALID_LAYER1_TAGS})
            l2_totals = Counter({t: 0.0 for t in (*VALID_LAYER2_LABELS, "unlabeled")})
            fp_total = 0.0
            n_tasks = 0

            for tk, turns in task_map.items():
                prefix = [r for r in sorted(turns, key=lambda x: x.turn_idx) if r.turn_idx < max_t]
                if not prefix:
                    continue
                chosen = None
                executed: List[AttemptRecord] = []
                for rec in prefix:
                    executed.append(rec)
                    _, passed_all, has_vis = visible_score_at_bandwidth(rec, "all")
                    if has_vis and passed_all:
                        chosen = rec
                        break
                if chosen is None:
                    best_r = -1.0
                    for rec in executed:
                        r_val = visible_score_at_bandwidth(rec, "all")[0]
                        if r_val >= best_r - 1e-12:
                            best_r = r_val
                            chosen = rec
                assert chosen is not None
                l1, l2, fp = _get_tags(chosen)
                l1_totals[l1] += 1.0
                l2_totals[l2] += 1.0
                if fp:
                    fp_total += 1.0
                n_tasks += 1

            if n_tasks == 0:
                continue
            row = {
                "scope": scope,
                "model_id": model_id,
                "reasoning_effort": effort,
                "effort_bucket": bucket,
                "mode": "repair",
                "n": max_t,
                "n_tasks": n_tasks,
                "false_pass_rate": round(fp_total / n_tasks, 6),
            }
            for t in VALID_LAYER1_TAGS:
                row[f"l1_{t}"] = round(l1_totals[t] / n_tasks, 6)
            for t in (*VALID_LAYER2_LABELS, "unlabeled"):
                row[f"l2_{t}"] = round(l2_totals[t] / n_tasks, 6)
            rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Confident Consensus Analysis ($0 Offline, RQ5)
# ---------------------------------------------------------------------------


def _attempt_behavioral_signature(
    rec: AttemptRecord,
    cand_local_idx: int,
    syn_rec: Optional[SelectorRecord],
) -> Optional[Tuple[str, ...]]:
    """Extract behavioral output fingerprint for a failing candidate."""
    # 1. Prefer synthetic test behavioral outputs (richest multi-input vector)
    if syn_rec is not None and syn_rec.candidate_test_matrix:
        matrix = syn_rec.candidate_test_matrix
        row_idx = cand_local_idx
        logged_ids = syn_rec.extra.get("candidate_attempt_indices")
        if isinstance(logged_ids, list) and len(logged_ids) == len(matrix):
            try:
                row_idx = logged_ids.index(rec.attempt_idx)
            except ValueError:
                row_idx = cand_local_idx
        if 0 <= row_idx < len(matrix) and matrix[row_idx]:
            vec = []
            for cell in matrix[row_idx]:
                tag, val = _cell_behavioral_token(cell)
                vec.append(f"{tag}:{val}")
            return tuple(vec)

    # 2. Fall back to hidden + visible outputs logged directly on AttemptRecord
    parts: List[str] = []
    if rec.hidden.outputs:
        parts.extend(f"H:{_normalize_output_str(o)}" for o in rec.hidden.outputs)
    if rec.visible.outputs:
        parts.extend(f"V:{_normalize_output_str(o)}" for o in rec.visible.outputs)
    if parts:
        return tuple(parts)

    # 3. Last resort: normalized stdout / first_fail_detail
    if rec.hidden.stdout and rec.hidden.stdout.strip():
        return (f"STDOUT:{_normalize_output_str(rec.hidden.stdout)}",)
    if rec.hidden.first_fail_detail and rec.hidden.first_fail_detail.strip():
        return (f"FAIL:{_normalize_output_str(rec.hidden.first_fail_detail[:200])}",)
    return None


def compute_confident_consensus(
    attempts: Sequence[AttemptRecord],
    labels: Dict[Tuple[str, str, str, str, str, int, int], Dict[str, Any]],
    selectors: Sequence[SelectorRecord],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure output-behavior agreement & entropy across failing parallel candidates,
    conditioned on Layer 2 semantic root-cause (`misunderstanding_specification` vs `incorrect_logic`).
    """
    # Group parallel attempts by (benchmark, task_id, model_id, reasoning_effort)
    grouped: Dict[Tuple[str, str, str, str], List[AttemptRecord]] = defaultdict(list)
    for rec in attempts:
        if rec.mode != "parallel":
            continue
        grouped[(rec.benchmark, rec.task_id, rec.model_id, rec.reasoning_effort)].append(rec)

    # Index synthetic test SelectorRecords (prefer gpt-6-luna verifier, fallback self)
    syn_map: Dict[Tuple[str, str, str, str], SelectorRecord] = {}
    for sr in selectors:
        if sr.selector_type != "synthetic_tests":
            continue
        gk = (sr.benchmark, sr.task_id, sr.generator_model_id, sr.generator_effort)
        if gk not in syn_map or sr.verifier_model_id == "gpt-6-luna":
            syn_map[gk] = sr

    per_group_rows: List[Dict[str, Any]] = []
    by_label: Dict[str, List[Dict[str, float]]] = defaultdict(list)

    for gk, cands in sorted(grouped.items()):
        cands.sort(key=lambda r: r.attempt_idx)
        syn_rec = syn_map.get(gk)

        failing_sigs: List[Tuple[str, ...]] = []
        failing_l2: List[str] = []

        for local_i, rec in enumerate(cands):
            if rec.hidden.passed_all:
                continue
            lk = (
                rec.benchmark,
                rec.task_id,
                rec.model_id,
                rec.reasoning_effort,
                rec.mode,
                int(rec.attempt_idx),
                int(rec.turn_idx),
            )
            lrow = labels.get(lk)
            l2 = str(lrow.get("layer2_label", "")) if lrow else ""
            if l2 not in ("incorrect_logic", "misunderstanding_specification"):
                continue
            sig = _attempt_behavioral_signature(rec, local_i, syn_rec)
            if sig is None:
                continue
            failing_sigs.append(sig)
            failing_l2.append(l2)

        n_fail = len(failing_sigs)
        if n_fail < 2:
            continue

        # Dominant Layer 2 semantic failure mode for this (task, model, effort)
        l2_counts = Counter(failing_l2)
        dominant_l2, dom_cnt = l2_counts.most_common(1)[0]
        purity = dom_cnt / n_fail

        sig_counts = Counter(failing_sigs)
        max_cluster = max(sig_counts.values())
        consensus_fraction = max_cluster / n_fail

        # Pairwise exact behavioral agreement
        total_pairs = n_fail * (n_fail - 1) / 2.0
        same_pairs = sum(c * (c - 1) / 2.0 for c in sig_counts.values())
        pairwise_agreement = same_pairs / total_pairs if total_pairs > 0 else 0.0

        # Normalized Shannon entropy in [0, 1] (0 = unanimous wrong answer, 1 = all distinct)
        probs = [c / n_fail for c in sig_counts.values()]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        max_entropy = math.log2(n_fail)
        norm_entropy = (entropy / max_entropy) if max_entropy > 0 else 0.0

        metrics = {
            "consensus_fraction": consensus_fraction,
            "pairwise_agreement": pairwise_agreement,
            "normalized_entropy": norm_entropy,
            "n_failing_candidates": float(n_fail),
            "n_unique_outputs": float(len(sig_counts)),
            "label_purity": purity,
        }
        by_label[dominant_l2].append(metrics)
        per_group_rows.append(
            {
                "benchmark": gk[0],
                "task_id": gk[1],
                "model_id": gk[2],
                "reasoning_effort": gk[3],
                "dominant_layer2": dominant_l2,
                **{k: round(v, 5) for k, v in metrics.items()},
            }
        )

    summary_by_label: Dict[str, Any] = {}
    for lbl in ("misunderstanding_specification", "incorrect_logic"):
        items = by_label.get(lbl, [])
        if not items:
            summary_by_label[lbl] = {
                "n_groups": 0,
                "consensus_fraction": None,
                "pairwise_agreement": None,
                "normalized_entropy": None,
            }
            continue
        cons_ci = bootstrap_ci([x["consensus_fraction"] for x in items], n_resamples=n_resamples, seed=seed)
        pair_ci = bootstrap_ci([x["pairwise_agreement"] for x in items], n_resamples=n_resamples, seed=seed + 1)
        ent_ci = bootstrap_ci([x["normalized_entropy"] for x in items], n_resamples=n_resamples, seed=seed + 2)
        summary_by_label[lbl] = {
            "n_groups": len(items),
            "consensus_fraction": round(cons_ci["mean"], 5),
            "consensus_ci_low": round(cons_ci["ci_low"], 5),
            "consensus_ci_high": round(cons_ci["ci_high"], 5),
            "pairwise_agreement": round(pair_ci["mean"], 5),
            "pairwise_ci_low": round(pair_ci["ci_low"], 5),
            "pairwise_ci_high": round(pair_ci["ci_high"], 5),
            "normalized_entropy": round(ent_ci["mean"], 5),
            "entropy_ci_low": round(ent_ci["ci_low"], 5),
            "entropy_ci_high": round(ent_ci["ci_high"], 5),
        }

    # Two-sample permutation p-value testing whether Spec Misunderstanding > Logic in consensus
    spec_vals = np.asarray(
        [x["consensus_fraction"] for x in by_label.get("misunderstanding_specification", [])],
        dtype=np.float64,
    )
    logic_vals = np.asarray(
        [x["consensus_fraction"] for x in by_label.get("incorrect_logic", [])],
        dtype=np.float64,
    )
    comparison: Dict[str, Any] = {
        "consensus_diff_spec_minus_logic": None,
        "p_value_two_sided": None,
    }
    if len(spec_vals) >= 1 and len(logic_vals) >= 1:
        obs_diff = float(np.mean(spec_vals) - np.mean(logic_vals))
        pooled = np.concatenate([spec_vals, logic_vals])
        n_s = len(spec_vals)
        rng = np.random.default_rng(seed + 10)
        ge = 0
        for _ in range(n_resamples):
            perm = rng.permutation(pooled)
            d = float(np.mean(perm[:n_s]) - np.mean(perm[n_s:]))
            if abs(d) >= abs(obs_diff) - 1e-12:
                ge += 1
        comparison = {
            "consensus_diff_spec_minus_logic": round(obs_diff, 5),
            "p_value_two_sided": round((ge + 1) / (n_resamples + 1), 6),
        }

    return {
        "by_layer2_label": summary_by_label,
        "comparison": comparison,
        "per_group": per_group_rows,
    }


def export_error_analysis(
    survival_rows: List[Dict[str, Any]],
    consensus: Dict[str, Any],
    labels: Dict[Tuple[str, str, str, str, str, int, int], Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    l1_dist = Counter(str(v.get("layer1_tag", "unknown")) for v in labels.values())
    l2_dist = Counter(str(v.get("layer2_label", "unknown")) for v in labels.values())
    fp_cnt = sum(1 for v in labels.values() if v.get("false_pass"))

    payload = {
        "totals": {
            "n_labeled_attempts": len(labels),
            "false_pass_attempts": fp_cnt,
            "layer1_counts": dict(l1_dist),
            "layer2_counts": dict(l2_dist),
        },
        "error_survival": survival_rows,
        "confident_consensus": consensus,
    }

    json_path = out_dir / "error_analysis.json"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    csv_path = out_dir / "error_survival.csv"
    if survival_rows:
        fieldnames = list(survival_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(survival_rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    return {"error_analysis_json": json_path, "error_survival_csv": csv_path}


async def run_cli_async(args: argparse.Namespace) -> None:
    models = load_model_specs(args.models_yaml)
    attempts = load_attempts_dir(args.runs_dir)
    selectors = load_selectors_dir(args.selectors_dir)
    labels_path = args.out_dir / "error_labels.jsonl"

    if args.offline_only:
        labels = await label_attempts_async(
            attempts,
            labels_path=labels_path,
            offline_only=True,
        )
    else:
        judge_spec = models.get(args.judge_model)
        if judge_spec is None:
            raise ValueError(f"Judge model {args.judge_model!r} not found in {args.models_yaml}")
        async with ProviderClient() as client:
            labels = await label_attempts_async(
                attempts,
                labels_path=labels_path,
                client=client,
                judge_model=judge_spec,
                judge_effort=args.judge_effort or judge_spec.max_effort,
                concurrency=args.concurrency,
                offline_only=False,
                judge_syntax=args.judge_syntax,
                max_judge=args.max_judge,
            )

    survival = compute_error_survival(attempts, labels, models)
    consensus = compute_confident_consensus(
        attempts, labels, selectors, n_resamples=args.bootstrap, seed=args.seed
    )
    paths = export_error_analysis(survival, consensus, labels, args.out_dir)

    print(
        f"Labeled {len(labels)} attempts -> {labels_path} | "
        f"Error analysis -> {paths['error_analysis_json']}"
    )
    by_lbl = consensus.get("by_layer2_label", {})
    for lbl in ("misunderstanding_specification", "incorrect_logic"):
        st = by_lbl.get(lbl, {})
        if st.get("n_groups", 0) > 0:
            print(
                f"  Confident Consensus [{lbl}] (n={st['n_groups']}): "
                f"max-cluster={st['consensus_fraction']:.3f}, "
                f"pairwise={st['pairwise_agreement']:.3f}, "
                f"norm-entropy={st['normalized_entropy']:.3f}"
            )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Layer 1 + Layer 2 (gpt-6.2-sol) error labeling and Confident Consensus analysis."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--selectors-dir", type=Path, default=Path("data/selectors"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis"))
    parser.add_argument("--judge-model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--judge-effort", type=str, default="xhigh")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--judge-syntax", action="store_true")
    parser.add_argument("--max-judge", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    asyncio.run(run_cli_async(args))


if __name__ == "__main__":
    main()
