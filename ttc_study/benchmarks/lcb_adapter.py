"""LiveCodeBench (`livecodebench/code_generation_lite`, v5+v6 medium/hard) adapter.

Directly loads `test5.jsonl` and `test6.jsonl` (2024-09 to 2025-04) via `hf_hub_download`
to stay compatible with `datasets>=4.0` (which deprecated custom Python dataset scripts).
Handles BOTH `stdin` (`stdin_stdout`) and `functional` (LeetCode `class Solution` / call-based)
problems and decodes base64+zlib+pickle+json private test cases cleanly.
"""
from __future__ import annotations

import base64
import json
import pickle
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ttc_study.sandbox import (
    extract_python_code,
    run_function_tests,
    run_stdin_stdout_tests,
)
from ttc_study.schemas import TaskItem, TestRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
CACHE_FILE = CACHE_DIR / "livecodebench_v6_mh_v1.json"

DEFAULT_LIMIT = 80
MAX_PRIVATE_TESTS = 50
MAX_SINGLE_TEST_BYTES = 1_500_000  # Skip pathological multi-MB inputs if any

# Standard implicit LeetCode imports for functional problems
LEETCODE_SETUP_CODE = (
    "from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union\n"
    "from collections import Counter, defaultdict, deque, OrderedDict\n"
    "from itertools import accumulate, combinations, combinations_with_replacement, groupby, permutations, product\n"
    "from functools import cache, cmp_to_key, lru_cache, reduce\n"
    "import bisect, heapq, math, operator, re, string, sys\n"
    "inf = float('inf')\n"
)


def _decode_private_tests(raw: str) -> List[Dict[str, Any]]:
    """Decode LiveCodeBench private_test_cases (plain JSON or b64+zlib+pickle+JSON)."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    data = base64.b64decode(raw.encode("utf-8"))
    data = zlib.decompress(data)
    obj = pickle.loads(data)
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, list):
        raise ValueError(f"Unexpected decoded private_test_cases type: {type(obj)}")
    return obj


def _parse_functional_case(tc: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    """Parse a LiveCodeBench functional test case into a sandbox `call` test dict."""
    raw_in = str(tc.get("input", ""))
    raw_out = str(tc.get("output", ""))
    try:
        lines = [ln for ln in raw_in.split("\n") if ln != ""]
        args = [json.loads(ln) for ln in lines]
        expected = json.loads(raw_out)
    except Exception:
        return None
    return {
        "kind": "call",
        "name": name,
        "args": args,
        "expected": expected,
        "atol": 1e-5 if isinstance(expected, float) else 0.0,
    }


def _select_private_subset(
    tests: List[Dict[str, Any]], max_tests: int = MAX_PRIVATE_TESTS
) -> List[Dict[str, Any]]:
    """Keep all compact tests up to `max_tests` via deterministic even stride."""
    filtered = [
        tc
        for tc in tests
        if len(str(tc.get("input", ""))) <= MAX_SINGLE_TEST_BYTES
        and len(str(tc.get("output", ""))) <= MAX_SINGLE_TEST_BYTES
    ]
    if not filtered:
        filtered = tests[:max_tests]
    if len(filtered) <= max_tests:
        return filtered
    # Evenly spaced indices including first and last
    idxs = sorted({int(round(i * (len(filtered) - 1) / (max_tests - 1))) for i in range(max_tests)})
    return [filtered[i] for i in idxs]


def _format_lcb_prompt(row: Dict[str, Any], is_functional: bool, func_name: Optional[str]) -> str:
    title = row.get("question_title", "").strip()
    content = row.get("question_content", "").strip()
    starter = (row.get("starter_code") or "").strip()
    parts = [f"# {title}\n\n{content}" if title else content]
    if is_functional:
        if starter:
            parts.append(f"Use the following starter code:\n```python\n{starter}\n```")
        if func_name:
            parts.append(f"Implement the method `{func_name}` inside `class Solution`.")
    else:
        parts.append("Read input from standard input (`sys.stdin`) and write output to standard output (`sys.stdout`).")
    return "\n\n".join(parts)


def _load_or_build_cache() -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        with CACHE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)

    from huggingface_hub import hf_hub_download

    raw_rows: List[Dict[str, Any]] = []
    seen_ids = set()
    for fname in ("test5.jsonl", "test6.jsonl"):
        path = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=fname,
            repo_type="dataset",
        )
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                qid = str(r.get("question_id", ""))
                if qid in seen_ids:
                    continue
                if r.get("difficulty") not in ("medium", "hard"):
                    continue
                seen_ids.add(qid)
                raw_rows.append(r)

    records: List[Dict[str, Any]] = []
    for row in raw_rows:
        try:
            pub_raw = json.loads(row.get("public_test_cases") or "[]")
            priv_raw = _decode_private_tests(row.get("private_test_cases") or "")
        except Exception:
            continue
        if not pub_raw or not priv_raw:
            continue

        meta = {}
        try:
            meta = json.loads(row.get("metadata") or "{}")
        except Exception:
            meta = {}

        testtype = str(pub_raw[0].get("testtype", "stdin")).lower()
        is_functional = testtype == "functional"
        func_name = meta.get("func_name") if is_functional else None

        priv_sel = _select_private_subset(priv_raw, MAX_PRIVATE_TESTS)

        if is_functional:
            if not func_name:
                continue
            vis_tests = []
            for i, tc in enumerate(pub_raw):
                parsed = _parse_functional_case(tc, f"pub_{i + 1}")
                if parsed is not None:
                    vis_tests.append(parsed)
            hid_tests = []
            for i, tc in enumerate(priv_sel):
                parsed = _parse_functional_case(tc, f"priv_{i + 1}")
                if parsed is not None:
                    hid_tests.append(parsed)
            if not vis_tests or not hid_tests:
                continue
            task_type = "function"
        else:
            vis_tests = [
                {
                    "name": f"pub_{i + 1}",
                    "input": str(tc.get("input", "")),
                    "output": str(tc.get("output", "")),
                }
                for i, tc in enumerate(pub_raw)
            ]
            hid_tests = [
                {
                    "name": f"priv_{i + 1}",
                    "input": str(tc.get("input", "")),
                    "output": str(tc.get("output", "")),
                }
                for i, tc in enumerate(priv_sel)
            ]
            task_type = "stdin_stdout"

        records.append(
            {
                "task_id": f"lcb/{row['platform']}/{row['question_id']}",
                "question_id": str(row["question_id"]),
                "question_title": row.get("question_title", ""),
                "platform": row.get("platform", ""),
                "contest_id": row.get("contest_id", ""),
                "contest_date": row.get("contest_date", ""),
                "difficulty": row.get("difficulty", ""),
                "testtype": testtype,
                "task_type": task_type,
                "entry_point": func_name,
                "starter_code": row.get("starter_code") or "",
                "prompt": _format_lcb_prompt(row, is_functional, func_name),
                "visible_tests": vis_tests,
                "hidden_tests": hid_tests,
                "total_private_available": len(priv_raw),
            }
        )

    # Sort deterministically by (contest_date, question_id) before saving
    records.sort(key=lambda r: (r["contest_date"], r["question_id"]))
    with CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    return records


def _stratified_order(records: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Stratify deterministically across (difficulty, testtype) so any prefix is balanced."""
    rng = random.Random(seed)
    strata_keys: List[Tuple[str, str]] = [
        ("medium", "stdin"),
        ("medium", "functional"),
        ("hard", "stdin"),
        ("hard", "functional"),
    ]
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {k: [] for k in strata_keys}
    for rec in records:
        key = (rec["difficulty"], rec["testtype"])
        buckets.setdefault(key, []).append(rec)
    for b in buckets.values():
        rng.shuffle(b)

    ordered: List[Dict[str, Any]] = []
    all_keys = list(buckets.keys())
    max_len = max((len(b) for b in buckets.values()), default=0)
    for idx in range(max_len):
        for k in all_keys:
            if idx < len(buckets[k]):
                ordered.append(buckets[k][idx])
    return ordered


def load_tasks(limit: Optional[int] = None, seed: int = 42) -> List[TaskItem]:
    """Load LiveCodeBench v5+v6 medium/hard tasks (`stdin` and `functional`).

    If `limit` is None, returns all 258 tasks in deterministic stratified order.
    Pass `limit=80` for the locked Stage-1 subset.
    """
    records = _load_or_build_cache()
    ordered = _stratified_order(records, seed=seed)
    if limit is not None:
        ordered = ordered[:limit]

    tasks: List[TaskItem] = []
    for rec in ordered:
        meta = {
            "source": "livecodebench/code_generation_lite",
            "version": "v5+v6",
            "platform": rec["platform"],
            "contest_id": rec["contest_id"],
            "contest_date": rec["contest_date"],
            "difficulty": rec["difficulty"],
            "testtype": rec["testtype"],
            "total_private_available": rec["total_private_available"],
        }
        if rec["task_type"] == "function":
            meta["setup_code"] = LEETCODE_SETUP_CODE

        tasks.append(
            TaskItem(
                task_id=rec["task_id"],
                benchmark="livecodebench",
                tier=1,
                prompt=rec["prompt"],
                task_type=rec["task_type"],
                entry_point=rec["entry_point"],
                starter_code=rec["starter_code"],
                visible_tests=rec["visible_tests"],
                hidden_tests=rec["hidden_tests"],
                reference_solution=None,
                metadata=meta,
            )
        )
    return tasks


def evaluate_task(
    task: TaskItem,
    code: str,
    split: str = "visible",
    visible_count: Optional[int] = None,
    timeout_s: float = 5.0,
    memory_limit_mb: int = 1024,
) -> TestRunResult:
    """Evaluate a candidate on LiveCodeBench public (visible) or private (hidden) tests."""
    clean_code = extract_python_code(
        code,
        starter_code=task.starter_code if task.task_type == "function" else None,
    )

    if split == "visible":
        tests = list(task.visible_tests)
        if visible_count is not None:
            tests = tests[:visible_count]
        if not tests:
            return TestRunResult(
                passed_all=True,
                pass_rate=1.0,
                per_test=[],
                per_test_durations_ms=[],
                per_test_errors=[],
                exec_tag="ok",
                outputs=[],
            )
        total_to = max(timeout_s * len(tests) + 5.0, 20.0)
        stop_to = None
    elif split == "hidden":
        tests = list(task.hidden_tests)
        total_to = 60.0
        stop_to = 3
    else:
        raise ValueError(f"Unsupported split: {split!r} (expected 'visible' or 'hidden')")

    if task.task_type == "stdin_stdout":
        return run_stdin_stdout_tests(
            code=clean_code,
            tests=tests,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            total_timeout_s=total_to,
            stop_after_consecutive_timeouts=stop_to,
        )

    return run_function_tests(
        code=clean_code,
        tests=tests,
        entry_point=task.entry_point,
        timeout_s=timeout_s,
        memory_limit_mb=memory_limit_mb,
        setup_code=str(task.metadata.get("setup_code", LEETCODE_SETUP_CODE)),
        total_timeout_s=total_to,
        isolate_per_test=False,
    )
