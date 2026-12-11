"""EvalPlus (HumanEval+) benchmark adapter.

Loads `evalplus/humanevalplus` (full 80x plus hidden tests) paired with native
`openai/openai_humaneval` base tests as individually runnable visible tests so
offline visible-test bandwidth sweeps (0, 1, 2, all) work cleanly.
"""
from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from ttc_study.sandbox import extract_python_code, run_function_tests
from ttc_study.schemas import TaskItem, TestRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
CACHE_FILE = CACHE_DIR / "evalplus_humanevalplus_v1.json"

DEFAULT_LIMIT = 80


def _extract_base_visible_tests(base_test_code: str) -> List[Dict[str, Any]]:
    """Split HumanEval `check(candidate)` into individually runnable base tests."""
    tree = ast.parse(base_test_code)
    module_preamble: List[str] = []
    check_fn: Optional[ast.FunctionDef] = None

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            check_fn = node
        elif isinstance(node, ast.Assign):
            # Skip METADATA = {...}
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if targets == ["METADATA"]:
                continue
            module_preamble.append(ast.unparse(node))
        else:
            module_preamble.append(ast.unparse(node))

    if check_fn is None:
        return [
            {
                "kind": "assert_code",
                "name": "base_1",
                "code": base_test_code.strip() + "\ncheck(candidate)",
            }
        ]

    # Separate leading setup statements inside check(candidate) from top-level asserts
    inner_preamble: List[str] = []
    assert_stmts: List[str] = []
    seen_assert = False
    has_non_assert_after_assert = False

    for stmt in check_fn.body:
        if isinstance(stmt, ast.Assert):
            seen_assert = True
            assert_stmts.append(ast.unparse(stmt))
        elif not seen_assert:
            inner_preamble.append(ast.unparse(stmt))
        else:
            # Some tests interleave e.g. `assert ...` with helper var assignments or `print`
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "print":
                    continue
            has_non_assert_after_assert = True
            break

    # If there are no top-level asserts (e.g. loop-based RNG tests in HumanEval/32,38,50)
    # or complex interleaved statements, run check(candidate) verbatim.
    if not assert_stmts or has_non_assert_after_assert:
        return [
            {
                "kind": "assert_code",
                "name": "base_1",
                "code": base_test_code.strip() + "\ncheck(candidate)",
            }
        ]

    setup_lines = module_preamble + inner_preamble
    setup_str = "\n".join(setup_lines).strip()

    tests: List[Dict[str, Any]] = []
    for i, a_src in enumerate(assert_stmts):
        code = f"{setup_str}\n{a_src}" if setup_str else a_src
        tests.append(
            {
                "kind": "assert_code",
                "name": f"base_{i + 1}",
                "code": code,
            }
        )
    return tests


def _build_plus_hidden_chunks(plus_test_code: str, max_chunks: int = 20) -> Dict[str, Any]:
    """Inspect EvalPlus `test` script and build chunked hidden tests covering 100% of plus inputs.

    Returns `{"setup_code": str, "tests": list[dict], "n_plus_inputs": int}`.
    """
    tree = ast.parse(plus_test_code)
    check_fn: Optional[ast.FunctionDef] = None
    helper_nodes: List[ast.stmt] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            check_fn = node
        else:
            helper_nodes.append(node)

    if check_fn is None:
        return {
            "setup_code": "",
            "tests": [{"kind": "assert_code", "name": "plus_all", "code": plus_test_code + "\ncheck(candidate)"}],
            "n_plus_inputs": 1,
        }

    # Check if check(candidate) has `inputs = [...]` and `results = [...]` with standard loop
    has_inputs = False
    has_results = False
    inputs_len = 0
    atol_expr = "0"

    for stmt in check_fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == "inputs" and isinstance(stmt.value, ast.List):
                has_inputs = True
                inputs_len = len(stmt.value.elts)
            elif stmt.targets[0].id == "results" and isinstance(stmt.value, ast.List):
                has_results = True
        elif isinstance(stmt, ast.For):
            # Look for `assertion(candidate(*inp), exp, <atol>)`
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "assertion":
                    if len(sub.args) >= 3:
                        atol_expr = ast.unparse(sub.args[2])

    if not (has_inputs and has_results and inputs_len > 0):
        # Fallback for custom check(candidate) (e.g. tasks computing expected dynamically)
        return {
            "setup_code": "",
            "tests": [
                {
                    "kind": "assert_code",
                    "name": "plus_all",
                    "code": plus_test_code.strip() + "\ncheck(candidate)",
                }
            ],
            "n_plus_inputs": 1,
        }

    # Extract only the `inputs = ...` and `results = ...` definitions + helper defs into hidden-only setup
    data_nodes: List[str] = [ast.unparse(n) for n in helper_nodes]
    for stmt in check_fn.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id in ("inputs", "results"):
                data_nodes.append(f"__ep_{stmt.targets[0].id} = {ast.unparse(stmt.value)}")

    helper_setup = "\n".join(data_nodes) + f"\n__ep_atol = {atol_expr}\n"

    n_chunks = min(max_chunks, inputs_len)
    chunk_size = (inputs_len + n_chunks - 1) // n_chunks
    tests: List[Dict[str, Any]] = []
    for c_idx in range(n_chunks):
        lo = c_idx * chunk_size
        hi = min(inputs_len, lo + chunk_size)
        if lo >= hi:
            break
        chunk_code = (
            f"for __i in range({lo}, {hi}):\n"
            f"    __inp = __ep_inputs[__i]\n"
            f"    __exp = __ep_results[__i]\n"
            f"    __out = candidate(*__inp)\n"
            f"    try:\n"
            f"        assertion(__out, __exp, __ep_atol)\n"
            f"    except AssertionError as __ae:\n"
            f"        raise AssertionError(\n"
            f"            f'Plus test #{{__i}} failed: input={{__inp!r}}, expected={{__exp!r}}, actual={{__out!r}}'\n"
            f"        ) from __ae\n"
        )
        tests.append(
            {
                "kind": "assert_code",
                "name": f"plus_chunk_{c_idx + 1}_{lo}_{hi - 1}",
                "code": chunk_code,
            }
        )

    return {
        "setup_code": helper_setup,
        "tests": tests,
        "n_plus_inputs": inputs_len,
    }


def _load_or_build_cache() -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        with CACHE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset

    plus_ds = load_dataset("evalplus/humanevalplus", split="test")
    base_ds = load_dataset("openai/openai_humaneval", split="test")
    base_by_id = {row["task_id"]: row for row in base_ds}

    records: List[Dict[str, Any]] = []
    for row in plus_ds:
        tid = row["task_id"]
        base_row = base_by_id[tid]
        visible_tests = _extract_base_visible_tests(base_row["test"])
        plus_pack = _build_plus_hidden_chunks(row["test"])

        # Prompt asks for complete Python function matching signature & docstring
        prompt = row["prompt"]
        canonical = row["prompt"].rstrip("\n") + "\n" + row["canonical_solution"].lstrip("\n")

        records.append(
            {
                "task_id": tid,
                "prompt": prompt,
                "starter_code": prompt,
                "entry_point": row["entry_point"],
                "reference_solution": canonical,
                "visible_tests": visible_tests,
                "hidden_tests": plus_pack["tests"],
                "hidden_setup_code": plus_pack["setup_code"],
                "n_plus_inputs": plus_pack["n_plus_inputs"],
                "n_base_tests": len(visible_tests),
            }
        )

    with CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    return records


def _stratified_order(records: List[Dict[str, Any]], seed: int = 42, n_strata: int = 8) -> List[Dict[str, Any]]:
    """Deterministically interleave across HumanEval index strata so any prefix `[:limit]` is stratified."""
    rng = random.Random(seed)
    n = len(records)
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n_strata)]
    for i, rec in enumerate(records):
        b = min(n_strata - 1, (i * n_strata) // max(n, 1))
        buckets[b].append(rec)
    for b in buckets:
        rng.shuffle(b)

    ordered: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in buckets), default=0)
    for k in range(max_len):
        for b in buckets:
            if k < len(b):
                ordered.append(b[k])
    return ordered


def load_tasks(limit: Optional[int] = None, seed: int = 42) -> List[TaskItem]:
    """Load EvalPlus (HumanEval+) tasks with native base visible vs 80x plus hidden tests.

    If `limit` is None, returns all 164 tasks in deterministic stratified order.
    Pass `limit=80` for the locked Stage-1 stratified subset.
    """
    records = _load_or_build_cache()
    ordered = _stratified_order(records, seed=seed)
    if limit is not None:
        ordered = ordered[:limit]

    tasks: List[TaskItem] = []
    for rec in ordered:
        tasks.append(
            TaskItem(
                task_id=rec["task_id"],
                benchmark="evalplus",
                tier=0,
                prompt=rec["prompt"],
                task_type="function",
                entry_point=rec["entry_point"],
                starter_code=rec["starter_code"],
                visible_tests=rec["visible_tests"],
                hidden_tests=rec["hidden_tests"],
                reference_solution=rec["reference_solution"],
                metadata={
                    "source": "evalplus/humanevalplus",
                    "n_base_tests": rec["n_base_tests"],
                    "n_plus_inputs": rec["n_plus_inputs"],
                    # Kept internal to hidden evaluation only — never exposed to visible/synthetic runs
                    "_hidden_setup_code": rec["hidden_setup_code"],
                },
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
    """Evaluate a candidate on EvalPlus visible (`base`) or hidden (`plus`) tests in complete isolation."""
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
        return run_function_tests(
            code=clean_code,
            tests=tests,
            entry_point=task.entry_point,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            setup_code="",
            total_timeout_s=max(timeout_s * len(tests) + 5.0, 20.0),
            isolate_per_test=False,
        )

    if split == "hidden":
        hidden_setup = str(task.metadata.get("_hidden_setup_code", ""))
        return run_function_tests(
            code=clean_code,
            tests=list(task.hidden_tests),
            entry_point=task.entry_point,
            timeout_s=max(timeout_s, 10.0),
            memory_limit_mb=memory_limit_mb,
            setup_code=hidden_setup,
            total_timeout_s=60.0,
            isolate_per_test=False,
        )

    raise ValueError(f"Unsupported split: {split!r} (expected 'visible' or 'hidden')")
