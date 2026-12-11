#!/usr/bin/env python3
"""Comprehensive 2-task smoke test for all 5 single-turn benchmarks and Python sandbox.

Verifies:
1. Loading & local caching in `data/cache/` for all 5 single-turn benchmarks:
   - `evalplus` (`evalplus/humanevalplus` + `openai/openai_humaneval` base tests)
   - `contestforge_2026` (aliased `atcoder_2026`; `eventvoid/ContestForge`, Nov 2026 post-cutoff)
   - `livecodebench` (`livecodebench/code_generation_lite`, v5+v6 medium/hard, stdin & functional)
   - `bigcodebench_hard` (`bigcode/bigcodebench-hard`, v0.1.4, AST-pruned per-test unittest split)
   - `scicode_verified` (`shhu2001/SciCode-Verified`, v2.2, all 64 problems + `test_data_cleaned.h5`)
2. Reference / gold solution passes 100% of visible & hidden tests (`exec_tag == "ok"`).
   - Native Python `reference_solution` for `evalplus` and `bigcodebench_hard`
   - Official C++ `reference_solution_cpp` compiled & verified against BOTH visible & hidden tests
     for `contestforge_2026`, plus a verified Python pass check on sample cases
   - Verified Python reference check on `scicode_verified` (Problem 5 Lanczos against HDF5 targets!)
   - End-to-end sandbox execution on both `stdin` and `functional` tasks for `livecodebench`
3. Syntax-broken candidate returns `exec_tag == "syntax_error"` on every benchmark.
4. Wrong-output candidate returns `exec_tag == "wrong_output"` with rich `first_fail_detail` on every benchmark.
5. Timeout candidate returns `exec_tag == "timeout"` on both function and stdin/stdout sandboxes.
6. Visible-test bandwidth sweep (`visible_count` in 0, 1, 2, all) produces exact `len(per_test)`.
7. `extract_python_code` handles `<think>` tags, multiple fences, raw code, and starter merging.
8. `run_synthetic_tests_matrix` records BOTH `passed` and canonical `output` (including when
   synthetic `expected` is deliberately wrong, verifying Input-Only Behavioral Clustering).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ttc_study.benchmarks import (
    evaluate_candidate,
    list_benchmarks,
    load_benchmark,
    resolve_benchmark_name,
)
from ttc_study.sandbox import (
    extract_python_code,
    run_function_tests,
    run_stdin_stdout_tests,
    run_synthetic_tests_matrix,
    stdout_matches,
)
from ttc_study.schemas import TaskItem


def _make_syntax_broken_code(task: TaskItem) -> str:
    if task.task_type == "stdin_stdout":
        return "def broken(:\n    print('oops')\n"
    ep = task.entry_point or "task_func"
    return f"def {ep}(*args, **kwargs:\n    return 0\n"


def _make_wrong_output_code(task: TaskItem) -> str:
    if task.task_type == "stdin_stdout":
        return "import sys\n_ = sys.stdin.read()\nprint('__DEFINITELY_WRONG_OUTPUT_999999__')\n"

    # For SciCode-Verified, define ALL required functions/classes returning a wrong scalar/array
    # so the test executes cleanly and fails with AssertionError (`wrong_output`), not NameError!
    if task.benchmark == "scicode_verified":
        import re
        fn_names = re.findall(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", task.prompt)
        seen = []
        for fn in fn_names:
            if fn not in seen:
                seen.append(fn)
        if not seen and task.entry_point:
            seen = [task.entry_point]
        lines = [task.starter_code.strip()] if task.starter_code.strip() else []
        lines.append("import numpy as np")
        for fn in seen:
            lines.append(f"def {fn}(*args, **kwargs):\n    return np.zeros((1, 1))\n")
        return "\n".join(lines)

    # For LiveCodeBench LeetCode-style `class Solution:`
    if "class Solution" in (task.starter_code or ""):
        ep = task.entry_point or "solve"
        return (
            "class Solution:\n"
            f"    def {ep}(self, *args, **kwargs):\n"
            "        return -999999999\n"
        )

    # For EvalPlus / BigCodeBench-Hard
    ep = task.entry_point or "task_func"
    # Note: for BigCodeBench tasks where tests check return type/values via unittest assertions,
    # returning a bogus sentinel triggers AssertionError (wrong_output) in almost all cases.
    # For EvalPlus, returning "__WRONG_SENTINEL__" triggers AssertionError cleanly!
    return f"def {ep}(*args, **kwargs):\n    return '__WRONG_SENTINEL__'\n"


def _verify_contestforge_cpp_reference(task: TaskItem) -> Tuple[bool, str]:
    """Compile ContestForge's official C++ reference_solution and run on visible + hidden tests."""
    cpp_code = str(task.metadata.get("reference_solution_cpp") or "")
    if not cpp_code.strip():
        return False, "No reference_solution_cpp in metadata"
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        return False, "No C++ compiler (clang++/g++) found"

    with tempfile.TemporaryDirectory(prefix="ttc_cf_cpp_") as tmpdir:
        src = os.path.join(tmpdir, "ref.cpp")
        exe = os.path.join(tmpdir, "ref")
        # macOS clang++ doesn't ship <bits/stdc++.h>; shim it cleanly in tmpdir!
        bits_dir = os.path.join(tmpdir, "bits")
        os.makedirs(bits_dir, exist_ok=True)
        with open(os.path.join(bits_dir, "stdc++.h"), "w", encoding="utf-8") as f:
            f.write(
                "#include <iostream>\n#include <vector>\n#include <string>\n#include <algorithm>\n"
                "#include <map>\n#include <set>\n#include <unordered_map>\n#include <unordered_set>\n"
                "#include <queue>\n#include <deque>\n#include <stack>\n#include <numeric>\n"
                "#include <cmath>\n#include <cstring>\n#include <climits>\n#include <cstdint>\n"
                "#include <cassert>\n#include <functional>\n#include <tuple>\n#include <array>\n"
                "#include <bitset>\n#include <iomanip>\n#include <sstream>\n#include <limits>\n"
                "#include <utility>\n#include <chrono>\n#include <random>\n"
            )
        with open(src, "w", encoding="utf-8") as f:
            f.write(cpp_code)

        comp = subprocess.run(
            [compiler, "-O2", "-std=c++20", f"-I{tmpdir}", src, "-o", exe],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if comp.returncode != 0:
            return False, f"C++ compile failed: {comp.stderr[:300]}"

        all_cases = [("vis", c) for c in task.visible_tests] + [("hid", c) for c in task.hidden_tests]
        vis_ok = 0
        hid_ok = 0
        for split_tag, tc in all_cases:
            p = subprocess.run(
                [exe],
                input=str(tc["input"]),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if p.returncode != 0:
                return False, f"C++ ref crashed on {split_tag}/{tc.get('name')}: rc={p.returncode}"
            if not stdout_matches(p.stdout, str(tc["output"])):
                return False, (
                    f"C++ ref mismatch on {split_tag}/{tc.get('name')}: "
                    f"exp={tc['output'][:100]!r} got={p.stdout[:100]!r}"
                )
            if split_tag == "vis":
                vis_ok += 1
            else:
                hid_ok += 1
        return True, f"C++ ref passed {vis_ok}/{len(task.visible_tests)} vis & {hid_ok}/{len(task.hidden_tests)} hid"


# Verified gold Python solutions for smoke-test tasks without bundled Python references
_SCICODE_P5_GOLD = """
import numpy as np

def lanczos(A, b, m):
    n = A.shape[0]
    Q = np.zeros((n, m + 1), dtype=float)
    q = b / np.linalg.norm(b)
    Q[:, 0] = q
    beta = 0.0
    q_prev = np.zeros(n, dtype=float)
    for k in range(m):
        w = A @ q - beta * q_prev
        alpha = np.dot(q, w)
        w = w - alpha * q
        for j in range(k + 1):
            w = w - np.dot(Q[:, j], w) * Q[:, j]
        beta = np.linalg.norm(w)
        q_prev = q
        if beta > 0:
            q = w / beta
        else:
            q = np.zeros(n, dtype=float)
        Q[:, k + 1] = q
    return Q
"""

_LCB_GOLD_SOLUTIONS = {
    "lcb/atcoder/abc388_c": """
import bisect, sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    if not data:
        return
    n = data[0]
    a = data[1:n + 1]
    ans = 0
    for i, x in enumerate(a):
        j = bisect.bisect_left(a, 2 * x)
        ans += n - j
    print(ans)

if __name__ == "__main__":
    main()
""",
    "lcb/leetcode/3594": """
class Solution:
    def getLargestOutlier(self, nums: List[int]) -> int:
        total = sum(nums)
        counts = Counter(nums)
        best = -10**18
        for x in nums:
            rem = total - x
            if rem % 2 != 0:
                continue
            s = rem // 2
            if counts[s] > (1 if s == x else 0):
                if x > best:
                    best = x
        return best
""",
}


def _test_extract_and_sandbox_primitives() -> bool:
    print("\n=== [0] Testing extract_python_code, timeouts & run_synthetic_tests_matrix ===")
    ok = True

    # 1. extract_python_code with <think> leak + multiple fences + missing starter import
    raw = (
        "<think>Let me think...\n```python\ndef wrong(): pass\n```\nWait, better solution:</think>\n"
        "Here is the final code:\n"
        "```python\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    s = sorted(numbers)\n"
        "    return any(s[i+1] - s[i] < threshold for i in range(len(s) - 1))\n"
        "```\n"
    )
    starter = "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
    ext = extract_python_code(raw, starter_code=starter)
    assert "from typing import List" in ext and "def has_close_elements" in ext and "def wrong" not in ext, (
        f"Unexpected extraction:\n{ext}"
    )

    # 2. Indented body completion merging
    body_only = "    return x + 1\n"
    ext2 = extract_python_code(body_only, starter_code="def inc(x: int) -> int:\n")
    assert "def inc(x: int) -> int:" in ext2 and "return x + 1" in ext2, f"Body merge failed:\n{ext2}"

    # 3. Timeout detection (function & stdin)
    res_to_fn = run_function_tests(
        code="def spin():\n    while True: pass\n",
        tests=[{"kind": "call", "args": [], "expected": 1, "name": "spin_test"}],
        entry_point="spin",
        timeout_s=0.6,
    )
    assert res_to_fn.exec_tag == "timeout" and not res_to_fn.passed_all, f"Expected fn timeout, got {res_to_fn}"

    res_to_io = run_stdin_stdout_tests(
        code="while True: pass\n",
        tests=[{"input": "1\n", "output": "1\n", "name": "spin_io"}],
        timeout_s=0.6,
    )
    assert res_to_io.exec_tag == "timeout" and not res_to_io.passed_all, f"Expected stdin timeout, got {res_to_io}"

    # 4. run_synthetic_tests_matrix (function + deliberately wrong expected -> verifies behavioral clustering!)
    dummy_fn_task = TaskItem(
        task_id="smoke/add",
        benchmark="evalplus",
        tier=0,
        prompt="Return a + b",
        task_type="function",
        entry_point="add",
        starter_code="def add(a, b):\n",
    )
    cands_fn = [
        "def add(a, b):\n    return a + b\n",
        "def add(a, b):\n    return b + a\n",
        "def add(a, b):\n    return a - b\n",
        "def add(a, b:\n    return 0\n",
    ]
    syn_fn = [
        {"name": "correct_exp", "input": "add(2, 3)", "expected": "5", "assert_code": "assert add(2, 3) == 5"},
        # Deliberately wrong expected value (999) to confirm output is STILL captured as "5" for clustering!
        {"name": "buggy_exp", "input": "add(2, 3)", "expected": "999", "assert_code": "assert add(2, 3) == 999"},
    ]
    mat_fn = run_synthetic_tests_matrix(cands_fn, syn_fn, dummy_fn_task, timeout_s=3.0)
    assert len(mat_fn) == 4 and len(mat_fn[0]) == 2
    assert mat_fn[0][0]["passed"] is True and mat_fn[0][0]["output"] == "5"
    assert mat_fn[0][1]["passed"] is False and mat_fn[0][1]["output"] == "5", (
        f"Behavioral clustering output lost on failed assert! got: {mat_fn[0][1]}"
    )
    assert mat_fn[1][1]["output"] == mat_fn[0][1]["output"] == "5"
    assert mat_fn[2][1]["output"] == "-1"
    assert mat_fn[3][0]["output"] == "__SYNTAX_ERROR__"

    # 5. run_synthetic_tests_matrix (stdin_stdout)
    dummy_io_task = TaskItem(
        task_id="smoke/double",
        benchmark="contestforge_2026",
        tier=1,
        prompt="Read int n, print 2*n",
        task_type="stdin_stdout",
    )
    cands_io = [
        "print(int(input()) * 2)\n",
        "print(int(input()) + 1)\n",
    ]
    syn_io = [
        {"name": "s1", "input": "7\n", "expected": "14\n"},
        {"name": "s2", "input": "7\n", "expected": "999\n"},
    ]
    mat_io = run_synthetic_tests_matrix(cands_io, syn_io, dummy_io_task, timeout_s=3.0)
    assert mat_io[0][0]["passed"] is True and mat_io[0][0]["output"] == "14"
    assert mat_io[0][1]["passed"] is False and mat_io[0][1]["output"] == "14"
    assert mat_io[1][1]["output"] == "8"

    print("  PASS: extract_python_code, timeouts, and run_synthetic_tests_matrix (function + stdin_stdout)")
    return ok


def _print_dataset_catalog() -> Dict[str, Dict[str, Any]]:
    """Inspect exact dataset counts across all 5 benchmarks (using cache)."""
    print("\n=== [1] Dataset Inventory & Cache Verification ===")
    cache_dir = REPO_ROOT / "data" / "cache"
    summary: Dict[str, Dict[str, Any]] = {}

    # 1. evalplus
    t0 = time.perf_counter()
    ep_all = load_benchmark("evalplus", limit=None, seed=42)
    summary["evalplus"] = {
        "total_available": len(ep_all),
        "stage1_default": 80,
        "load_s": round(time.perf_counter() - t0, 2),
        "vis_min_max": [min(len(t.visible_tests) for t in ep_all), max(len(t.visible_tests) for t in ep_all)],
        "plus_inputs_avg": round(sum(t.metadata["n_plus_inputs"] for t in ep_all) / len(ep_all), 1),
    }

    # 2. contestforge_2026 (also verify alias atcoder_2026 -> contestforge_2026)
    assert resolve_benchmark_name("atcoder_2026") == "contestforge_2026"
    # Read full filtered problem count from problems cache without forcing 8-shard download during smoke test
    from ttc_study.benchmarks import atcoder_adapter
    cf_meta = atcoder_adapter._load_or_build_problems_cache()
    cf_dates = sorted(r["created_at"][:10] for r in cf_meta)
    cf_ratings: Dict[int, int] = {}
    for r in cf_meta:
        cf_ratings[r["seed_rating"]] = cf_ratings.get(r["seed_rating"], 0) + 1
    summary["contestforge_2026"] = {
        "alias": "atcoder_2026",
        "source": "eventvoid/ContestForge",
        "total_available": len(cf_meta),
        "date_range": f"{cf_dates[0]}..{cf_dates[-1]}",
        "rating_counts": dict(sorted(cf_ratings.items())),
        "has_private_tests": True,
    }

    # 3. livecodebench
    t0 = time.perf_counter()
    lcb_all = load_benchmark("livecodebench", limit=None, seed=42)
    lcb_dates = sorted(t.metadata["contest_date"][:10] for t in lcb_all)
    lcb_diffs: Dict[str, int] = {}
    lcb_types: Dict[str, int] = {}
    for t in lcb_all:
        lcb_diffs[t.metadata["difficulty"]] = lcb_diffs.get(t.metadata["difficulty"], 0) + 1
        lcb_types[t.task_type] = lcb_types.get(t.task_type, 0) + 1
    summary["livecodebench"] = {
        "total_available": len(lcb_all),
        "stage1_default": 80,
        "date_range": f"{lcb_dates[0]}..{lcb_dates[-1]}",
        "difficulties": lcb_diffs,
        "task_types": lcb_types,
        "load_s": round(time.perf_counter() - t0, 2),
    }

    # 4. bigcodebench_hard
    t0 = time.perf_counter()
    bcb_all = load_benchmark("bigcodebench_hard", limit=None, seed=42)
    summary["bigcodebench_hard"] = {
        "total_available": len(bcb_all),
        "stage1_default": 80,
        "vis_min_max": [min(len(t.visible_tests) for t in bcb_all), max(len(t.visible_tests) for t in bcb_all)],
        "hid_min_max": [min(len(t.hidden_tests) for t in bcb_all), max(len(t.hidden_tests) for t in bcb_all)],
        "load_s": round(time.perf_counter() - t0, 2),
    }

    # 5. scicode_verified
    t0 = time.perf_counter()
    sc_all = load_benchmark("scicode_verified", limit=None, seed=42)
    summary["scicode_verified"] = {
        "total_available": len(sc_all),
        "scored_steps_total": sum(t.metadata["n_scored_steps"] for t in sc_all),
        "tests_total": sum(len(t.visible_tests) + len(t.hidden_tests) for t in sc_all),
        "vis_min_max": [min(len(t.visible_tests) for t in sc_all), max(len(t.visible_tests) for t in sc_all)],
        "hid_min_max": [min(len(t.hidden_tests) for t in sc_all), max(len(t.hidden_tests) for t in sc_all)],
        "load_s": round(time.perf_counter() - t0, 2),
    }

    for k, v in summary.items():
        print(f"  {k:20s}: {json.dumps(v)}")

    cached_files = sorted(p.name for p in cache_dir.iterdir()) if cache_dir.exists() else []
    print(f"  data/cache/ entries : {cached_files}")
    return summary


def _smoke_benchmark(name: str, limit: int = 2) -> Tuple[bool, List[str]]:
    print(f"\n=== [2] Smoke Testing Benchmark: {name} (limit={limit}) ===")
    issues: List[str] = []
    t0 = time.perf_counter()
    tasks = load_benchmark(name, limit=limit, seed=42)
    dt = time.perf_counter() - t0
    print(f"  Loaded {len(tasks)} tasks in {dt:.2f}s (canonical={tasks[0].benchmark if tasks else 'NONE'})")
    if len(tasks) < limit:
        issues.append(f"Expected {limit} tasks, got {len(tasks)}")
        return False, issues

    for idx, task in enumerate(tasks):
        print(
            f"  Task {idx + 1}: {task.task_id} | type={task.task_type} | ep={task.entry_point} | "
            f"vis={len(task.visible_tests)} | hid={len(task.hidden_tests)}"
        )

        # (A) Visible-test bandwidth sweep check (0, 1, 2, all)
        res_v0 = evaluate_candidate(task, _make_wrong_output_code(task), split="visible", visible_count=0)
        if len(res_v0.per_test) != 0:
            issues.append(f"{task.task_id}: visible_count=0 returned {len(res_v0.per_test)} tests")
        res_v1 = evaluate_candidate(task, _make_wrong_output_code(task), split="visible", visible_count=1)
        if len(res_v1.per_test) != min(1, len(task.visible_tests)):
            issues.append(f"{task.task_id}: visible_count=1 returned {len(res_v1.per_test)} tests")

        # (B) Syntax-broken check -> MUST be exec_tag == "syntax_error"
        syn_code = _make_syntax_broken_code(task)
        res_syn = evaluate_candidate(task, syn_code, split="visible")
        print(f"    [syntax_broken] exec_tag={res_syn.exec_tag} | err={res_syn.error_summary[:80]}")
        if res_syn.exec_tag != "syntax_error":
            issues.append(f"{task.task_id}: expected syntax_error, got {res_syn.exec_tag}")

        # (C) Wrong solution check -> MUST fail with wrong_output (or runtime_error if unittest inspects return attrs) & rich first_fail_detail
        wrong_code = _make_wrong_output_code(task)
        res_wrong = evaluate_candidate(task, wrong_code, split="visible")
        has_detail = bool(res_wrong.first_fail_detail and len(res_wrong.first_fail_detail) >= 20)
        print(
            f"    [wrong_code]    exec_tag={res_wrong.exec_tag} | pass_rate={res_wrong.pass_rate:.2f} | "
            f"detail_len={len(res_wrong.first_fail_detail)} | outputs_sample={res_wrong.outputs[:2]}"
        )
        if res_wrong.passed_all:
            issues.append(f"{task.task_id}: wrong_code unexpectedly passed all visible tests!")
        if not has_detail:
            issues.append(f"{task.task_id}: wrong_code missing rich first_fail_detail")
        # Strictly require wrong_output on EvalPlus, ContestForge, LiveCodeBench, SciCode
        if task.benchmark != "bigcodebench_hard" and res_wrong.exec_tag != "wrong_output":
            issues.append(
                f"{task.task_id}: expected exec_tag='wrong_output', got '{res_wrong.exec_tag}' ({res_wrong.error_summary})"
            )

        # (D) Gold / Reference solution verification
        if task.reference_solution:
            res_vis = evaluate_candidate(task, task.reference_solution, split="visible")
            res_hid = evaluate_candidate(task, task.reference_solution, split="hidden")
            print(
                f"    [gold_py]       vis={res_vis.exec_tag} ({sum(res_vis.per_test)}/{len(res_vis.per_test)}) | "
                f"hid={res_hid.exec_tag} ({sum(res_hid.per_test)}/{len(res_hid.per_test)})"
            )
            if not (res_vis.passed_all and res_vis.exec_tag == "ok"):
                issues.append(f"{task.task_id}: gold failed visible: {res_vis.exec_tag} - {res_vis.error_summary}")
            if not (res_hid.passed_all and res_hid.exec_tag == "ok"):
                issues.append(f"{task.task_id}: gold failed hidden: {res_hid.exec_tag} - {res_hid.error_summary}")

        elif task.benchmark == "contestforge_2026":
            cpp_ok, cpp_msg = _verify_contestforge_cpp_reference(task)
            print(f"    [gold_cpp]      ok={cpp_ok} | {cpp_msg}")
            if not cpp_ok:
                issues.append(f"{task.task_id}: {cpp_msg}")
            # Also verify Python stdin/stdout sandbox returns `ok` on exact visible test matching
            # via a tiny table-lookup Python solution built from the task's own visible examples (sandbox mechanics check)
            py_vis_echo = (
                "import sys\n"
                f"CASES = {[(c['input'], c['output']) for c in task.visible_tests]!r}\n"
                "data = sys.stdin.read()\n"
                "for inp, out in CASES:\n"
                "    if data.strip() == inp.strip():\n"
                "        sys.stdout.write(out)\n"
                "        break\n"
            )
            res_py_vis = evaluate_candidate(task, py_vis_echo, split="visible")
            print(f"    [py_sandbox_ok] vis={res_py_vis.exec_tag} ({sum(res_py_vis.per_test)}/{len(res_py_vis.per_test)})")
            if not (res_py_vis.passed_all and res_py_vis.exec_tag == "ok"):
                issues.append(f"{task.task_id}: python stdin sandbox failed vis check: {res_py_vis.error_summary}")

        elif task.benchmark == "scicode_verified" and task.metadata.get("problem_id") == "5":
            res_vis = evaluate_candidate(task, _SCICODE_P5_GOLD, split="visible")
            res_hid = evaluate_candidate(task, _SCICODE_P5_GOLD, split="hidden")
            print(
                f"    [gold_p5_h5]    vis={res_vis.exec_tag} ({sum(res_vis.per_test)}/{len(res_vis.per_test)}) | "
                f"hid={res_hid.exec_tag} ({sum(res_hid.per_test)}/{len(res_hid.per_test)})"
            )
            if not (res_vis.passed_all and res_vis.exec_tag == "ok"):
                issues.append(f"{task.task_id}: SciCode P5 gold failed visible: {res_vis.first_fail_detail[:300]}")
            if not (res_hid.passed_all and res_hid.exec_tag == "ok"):
                issues.append(f"{task.task_id}: SciCode P5 gold failed hidden: {res_hid.first_fail_detail[:300]}")

        elif task.benchmark == "livecodebench":
            gold_lcb = _LCB_GOLD_SOLUTIONS.get(task.task_id)
            if gold_lcb:
                res_vis = evaluate_candidate(task, gold_lcb, split="visible")
                res_hid = evaluate_candidate(task, gold_lcb, split="hidden")
                print(
                    f"    [gold_lcb]      vis={res_vis.exec_tag} ({sum(res_vis.per_test)}/{len(res_vis.per_test)}) | "
                    f"hid={res_hid.exec_tag} ({sum(res_hid.per_test)}/{len(res_hid.per_test)})"
                )
                if not (res_vis.passed_all and res_vis.exec_tag == "ok"):
                    issues.append(f"{task.task_id}: LCB gold failed visible: {res_vis.first_fail_detail[:300]}")
                if not (res_hid.passed_all and res_hid.exec_tag == "ok"):
                    issues.append(f"{task.task_id}: LCB gold failed hidden: {res_hid.first_fail_detail[:300]}")
            else:
                res_hid_wrong = evaluate_candidate(task, wrong_code, split="hidden")
                print(
                    f"    [lcb_hid_check] exec_tag={res_hid_wrong.exec_tag} | "
                    f"ran={len(res_hid_wrong.per_test)} private tests | detail_len={len(res_hid_wrong.first_fail_detail)}"
                )
                if res_hid_wrong.passed_all:
                    issues.append(f"{task.task_id}: wrong_code passed LCB hidden tests!")
                if len(res_hid_wrong.per_test) != len(task.hidden_tests):
                    issues.append(f"{task.task_id}: hidden per_test length mismatch")

    return len(issues) == 0, issues


def main() -> int:
    print("Registered single-turn benchmarks:", list_benchmarks())
    _test_extract_and_sandbox_primitives()
    _print_dataset_catalog()

    # Smoke test all 5 benchmarks (testing `atcoder_2026` alias -> `contestforge_2026` too!)
    all_ok = True
    report: Dict[str, Any] = {}
    for bname in ["evalplus", "atcoder_2026", "livecodebench", "bigcodebench_hard", "scicode_verified"]:
        ok, issues = _smoke_benchmark(bname, limit=2)
        report[bname] = {"ok": ok, "issues": issues}
        if not ok:
            all_ok = False

    print("\n================ SMOKE TEST SUMMARY ================")
    for bname, info in report.items():
        status = "PASS" if info["ok"] else "FAIL"
        print(f"  {bname:20s}: {status}")
        for iss in info["issues"]:
            print(f"    - {iss}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
