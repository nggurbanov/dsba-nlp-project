"""BigCodeBench-Hard (`bigcode/bigcodebench-hard`, v0.1.4) benchmark adapter.

Splits each task's unittest `TestCase` methods cleanly via AST so:
- First 1–2 `test_*` methods act as individually runnable `visible_tests` (pruned of all
  hidden `test_*` methods to guarantee zero leakage), enabling offline comparison of
  `0`, `1`, and `2` visible tests.
- All remaining `test_*` methods act as `hidden_tests`.
- Each test runs in an isolated subprocess & fresh temp directory (`isolate_per_test=True`)
  with headless `MPLBACKEND=Agg`.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ttc_study.sandbox import extract_python_code, run_function_tests
from ttc_study.schemas import TaskItem, TestRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
CACHE_FILE = CACHE_DIR / "bigcodebench_hard_v0.1.4_v1.json"

DEFAULT_LIMIT = 80


def _inspect_and_prune_unittest(test_code: str) -> Tuple[str, List[str], Dict[str, str]]:
    """Parse BigCodeBench unittest code, find all `test_*` methods, and build single-method pruned suites.

    Returns `(class_name, ordered_method_names, {method_name: pruned_test_code})`.
    Pruning removes all OTHER `test_*` methods while preserving imports, helper classes/functions,
    `setUp`, `tearDown`, `setUpClass`, `tearDownClass`, etc. — ensuring zero leakage between
    visible and hidden tests!
    """
    tree = ast.parse(test_code)
    target_cls_name: Optional[str] = None
    test_methods: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            cls_tests = [
                item.name
                for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test")
            ]
            if cls_tests:
                target_cls_name = node.name
                test_methods = cls_tests
                break

    if not target_cls_name or not test_methods:
        raise ValueError("No unittest TestCase class with test_* methods found in BigCodeBench test")

    pruned_map: Dict[str, str] = {}
    for keep_method in test_methods:
        cloned = copy.deepcopy(tree)
        for node in cloned.body:
            if isinstance(node, ast.ClassDef) and node.name == target_cls_name:
                new_body = []
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name.startswith("test"):
                        if item.name == keep_method:
                            new_body.append(item)
                    else:
                        new_body.append(item)
                node.body = new_body
            # Strip `if __name__ == '__main__': unittest.main()` blocks so exec doesn't exit
        cloned.body = [
            n
            for n in cloned.body
            if not (
                isinstance(n, ast.If)
                and "__name__" in ast.unparse(n.test)
                and "__main__" in ast.unparse(n.test)
            )
        ]
        pruned_map[keep_method] = ast.unparse(cloned)

    return target_cls_name, test_methods, pruned_map


def _format_bcb_prompt(row: Dict[str, Any]) -> str:
    instruct = (row.get("instruct_prompt") or "").strip()
    code_prompt = (row.get("code_prompt") or "").strip()
    if instruct:
        if code_prompt and code_prompt not in instruct:
            return (
                f"{instruct}\n\n"
                "Required imports and function signature:\n"
                f"```python\n{code_prompt}\n```"
            )
        return instruct
    return (row.get("complete_prompt") or code_prompt).strip()


def _load_or_build_cache() -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        with CACHE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset

    ds = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    records: List[Dict[str, Any]] = []

    for row in ds:
        cls_name, methods, pruned_map = _inspect_and_prune_unittest(row["test"])
        # 2 visible tests whenever >= 4 test methods exist; 1 visible test when 3 exist
        n_vis = 2 if len(methods) >= 4 else 1
        vis_methods = methods[:n_vis]
        hid_methods = methods[n_vis:]

        visible_tests = [
            {
                "kind": "unittest_method",
                "name": m,
                "class_name": cls_name,
                "method_name": m,
                "test_code": pruned_map[m],
            }
            for m in vis_methods
        ]
        hidden_tests = [
            {
                "kind": "unittest_method",
                "name": m,
                "class_name": cls_name,
                "method_name": m,
                "test_code": pruned_map[m],
            }
            for m in hid_methods
        ]

        code_prompt = row["code_prompt"]
        canonical = code_prompt.rstrip("\n") + "\n" + row["canonical_solution"].lstrip("\n")

        try:
            libs = list(ast.literal_eval(row["libs"])) if isinstance(row["libs"], str) else list(row["libs"])
        except Exception:
            libs = []

        records.append(
            {
                "task_id": row["task_id"],
                "prompt": _format_bcb_prompt(row),
                "starter_code": code_prompt,
                "entry_point": row["entry_point"],
                "reference_solution": canonical,
                "visible_tests": visible_tests,
                "hidden_tests": hidden_tests,
                "libs": libs,
                "n_total_methods": len(methods),
            }
        )

    with CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    return records


def _task_imports_available(rec: Dict[str, Any]) -> bool:
    """Return True if all top-level imports used by starter/reference/tests exist in current env."""
    mods = set()
    blobs = [rec.get("starter_code", ""), rec.get("reference_solution", "")]
    for tc in rec.get("visible_tests", []) + rec.get("hidden_tests", []):
        blobs.append(tc.get("test_code", ""))
    for blob in blobs:
        try:
            tree = ast.parse(blob)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        mods.add(a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module.split(".")[0])
        except SyntaxError:
            pass
    for m in mods:
        if importlib.util.find_spec(m) is None:
            return False
    return True


def _stratified_order(records: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically stratify across primary library families, placing runnable tasks first.

    Guarantees that any Stage-1 prefix (`limit=80`) consists 100% of tasks whose dependencies
    are installed in the current environment, while `limit=None` still exposes all 148 tasks.
    """
    rng = random.Random(seed)

    def _family(libs: List[str]) -> str:
        s = set(libs)
        if "pandas" in s:
            return "pandas"
        if "matplotlib" in s or "seaborn" in s:
            return "viz"
        if "sklearn" in s or "scipy" in s or "numpy" in s:
            return "sci_ml"
        if "requests" in s or "urllib" in s or "bs4" in s:
            return "web"
        return "sys_std"

    def _interleave(subset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for rec in subset:
            buckets.setdefault(_family(rec.get("libs", [])), []).append(rec)
        keys = sorted(buckets.keys())
        for k in keys:
            rng.shuffle(buckets[k])
        out: List[Dict[str, Any]] = []
        max_len = max((len(b) for b in buckets.values()), default=0)
        for i in range(max_len):
            for k in keys:
                if i < len(buckets[k]):
                    out.append(buckets[k][i])
        return out

    runnable = [r for r in records if _task_imports_available(r)]
    missing_dep = [r for r in records if not _task_imports_available(r)]
    return _interleave(runnable) + _interleave(missing_dep)


def load_tasks(limit: Optional[int] = None, seed: int = 42) -> List[TaskItem]:
    """Load BigCodeBench-Hard (`v0.1.4`) tasks (up to 148; pass `limit=80` for Stage-1)."""
    records = _load_or_build_cache()
    ordered = _stratified_order(records, seed=seed)
    if limit is not None:
        ordered = ordered[:limit]

    tasks: List[TaskItem] = []
    for rec in ordered:
        tasks.append(
            TaskItem(
                task_id=rec["task_id"],
                benchmark="bigcodebench_hard",
                tier=2,
                prompt=rec["prompt"],
                task_type="function",
                entry_point=rec["entry_point"],
                starter_code=rec["starter_code"],
                visible_tests=rec["visible_tests"],
                hidden_tests=rec["hidden_tests"],
                reference_solution=rec["reference_solution"],
                metadata={
                    "source": "bigcode/bigcodebench-hard",
                    "split": "v0.1.4",
                    "libs": rec["libs"],
                    "n_total_methods": rec["n_total_methods"],
                },
            )
        )
    return tasks


def evaluate_task(
    task: TaskItem,
    code: str,
    split: str = "visible",
    visible_count: Optional[int] = None,
    timeout_s: float = 20.0,
    memory_limit_mb: int = 2048,
) -> TestRunResult:
    """Evaluate a candidate on BigCodeBench-Hard visible (1-2 methods) or hidden unittest methods."""
    clean_code = extract_python_code(code, starter_code=task.starter_code)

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
        total_to = max(timeout_s * len(tests) + 10.0, 40.0)
    elif split == "hidden":
        tests = list(task.hidden_tests)
        total_to = 120.0
    else:
        raise ValueError(f"Unsupported split: {split!r} (expected 'visible' or 'hidden')")

    return run_function_tests(
        code=clean_code,
        tests=tests,
        entry_point=task.entry_point,
        timeout_s=timeout_s,
        memory_limit_mb=memory_limit_mb,
        setup_code="",
        total_timeout_s=total_to,
        isolate_per_test=True,
    )
