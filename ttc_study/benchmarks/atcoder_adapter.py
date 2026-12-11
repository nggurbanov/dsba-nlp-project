"""Tier-1 strictly post-cutoff algorithmic benchmark adapter (`contestforge_2026`, aliased `atcoder_2026`).

Background:
  `Nan-Do/atcoder_abc_contests` is strictly private/restricted (HTTP 401; non-public per README)
  and only contained submission metadata without problem statements or test cases.
  Per coordinator approval, Tier-1 post-cutoff algorithmic evaluation is backed by
  `eventvoid/ContestForge` (MIT license, published Nov 19, 2026; `created_at` 2026-11-14..2026-11-18):
  mechanically verified original competitive programming problems with exact stdin/stdout
  public `examples` (visible tests) and full private judge `tests` (`small`, `small_edge`,
  `medium`, `max` -> hidden tests).

Filter criteria (exact):
  - `solves == 4` (verified solvable)
  - `seed.rating <= 2000` (ratings 1600, 1800, 1900, 2000)
  - Exact-output format (no special-judge / "any valid" multi-answer problems)
  -> Yields all 89 verified Nov 2026 post-cutoff algorithmic problems.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ttc_study.sandbox import extract_python_code, run_stdin_stdout_tests
from ttc_study.schemas import TaskItem, TestRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
PROBLEMS_CACHE_FILE = CACHE_DIR / "contestforge_2026_problems_v1.json"
TESTS_CACHE_DIR = CACHE_DIR / "contestforge_2026_tests_v2"

DATASET_REPO = "eventvoid/ContestForge"
MAX_RATING = 2000
MAX_SINGLE_TEST_BYTES = 2_500_000  # Keep Python stdin sandbox snappy (skip 5-8MB C++ max-I/O files)
# Balanced hidden-test budget per problem (total ~20-22 across small/small_edge/medium/max)
CATEGORY_CAPS: Dict[str, int] = {
    "small": 6,
    "small_edge": 6,
    "medium": 8,
    "max": 2,
}

_NON_EXACT_PHRASES = (
    "any valid",
    "any such",
    "any order",
    "if there are multiple",
    "absolute or relative error",
)


def _is_exact_output_format(output_format: Optional[str]) -> bool:
    of = (output_format or "").lower()
    return not any(p in of for p in _NON_EXACT_PHRASES)


def _format_contestforge_prompt(row: Dict[str, Any]) -> str:
    statement = (row.get("statement") or "").strip()
    if statement:
        # Statement already includes title, legend, input/output format, and examples
        return (
            f"{statement}\n\n"
            "Write a complete standalone Python 3 program that reads from standard input (`sys.stdin`) "
            "and writes the exact required output to standard output (`sys.stdout`)."
        )
    parts = [
        f"# {row.get('title', '').strip()}",
        (row.get("legend") or "").strip(),
        f"## Input Format\n{(row.get('input_format') or '').strip()}",
        f"## Output Format\n{(row.get('output_format') or '').strip()}",
    ]
    examples = row.get("examples") or []
    if examples:
        ex_lines = ["## Examples"]
        for i, ex in enumerate(examples, 1):
            ex_lines.append(
                f"### Example {i}\nInput:\n```\n{ex.get('input', '')}\n```\nOutput:\n```\n{ex.get('output', '')}\n```"
            )
        parts.append("\n\n".join(ex_lines))
    parts.append(
        "Write a complete standalone Python 3 program that reads from standard input (`sys.stdin`) "
        "and writes the exact required output to standard output (`sys.stdout`)."
    )
    return "\n\n".join(p for p in parts if p)


def _load_or_build_problems_cache() -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if PROBLEMS_CACHE_FILE.exists():
        with PROBLEMS_CACHE_FILE.open("r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset

    ds = load_dataset(DATASET_REPO, "problems", split="train")
    records: List[Dict[str, Any]] = []

    for orig_idx, row in enumerate(ds):
        if row.get("solves") != 4:
            continue
        try:
            seed_meta = json.loads(row.get("seed") or "{}")
        except Exception:
            seed_meta = {}
        seed_rating = seed_meta.get("rating")
        if seed_rating is None or int(seed_rating) > MAX_RATING:
            continue
        if not _is_exact_output_format(row.get("output_format")):
            continue

        examples = row.get("examples") or []
        if not examples:
            continue

        vis_tests = [
            {
                "name": f"example_{i + 1}",
                "input": str(ex.get("input", "")),
                "output": str(ex.get("output", "")),
            }
            for i, ex in enumerate(examples)
        ]

        records.append(
            {
                "problem_id": str(row["id"]),
                "task_id": f"contestforge/{row['id']}",
                "orig_idx": orig_idx,
                "title": str(row.get("title") or ""),
                "created_at": str(row.get("created_at") or ""),
                "seed_rating": int(seed_rating),
                "estimated_rating": row.get("estimated_rating"),
                "tags": list(row.get("tags") or []),
                "time_limit_s": float(row.get("time_limit_s") or 2.0),
                "memory_limit_mb": int(row.get("memory_limit_mb") or 256),
                "prompt": _format_contestforge_prompt(row),
                "visible_tests": vis_tests,
                "reference_solution_cpp": row.get("reference_solution") or "",
                "total_tests_reported": len(row.get("tests") or []),
            }
        )

    with PROBLEMS_CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    return records


def _stratified_order(records: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically stratify across rating bands while favoring lower shard indices first.

    Preserving ascending `orig_idx` within each rating band guarantees:
    1. Every prefix `[:limit]` (including `limit=2`, `limit=40`, `limit=89`) is rating-stratified.
    2. Small `limit` smoke runs hit problems in shard 0 immediately without streaming all 8 shards.
    """
    _ = seed  # Ordering is 100% deterministic by (rating band, orig_idx)
    ratings = sorted({int(r["seed_rating"]) for r in records})
    buckets: Dict[int, List[Dict[str, Any]]] = {rt: [] for rt in ratings}
    for rec in sorted(records, key=lambda r: r["orig_idx"]):
        buckets[int(rec["seed_rating"])].append(rec)

    ordered: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in buckets.values()), default=0)
    for idx in range(max_len):
        for rt in ratings:
            if idx < len(buckets[rt]):
                ordered.append(buckets[rt][idx])
    return ordered


def _select_hidden_cases_from_raw(raw_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select up to ~22 balanced non-example hidden tests across small/small_edge/medium/max."""
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for row in raw_rows:
        cat = str(row.get("category") or "other").lower()
        if cat == "example":
            continue
        tname = str(row.get("test") or "")
        # ContestForge tags edge tests as category="small" with "edge" in the test name
        if cat == "small" and "edge" in tname.lower():
            cat = "small_edge"
        inp = str(row.get("input", ""))
        out = str(row.get("output", ""))
        if len(inp) > MAX_SINGLE_TEST_BYTES or len(out) > MAX_SINGLE_TEST_BYTES:
            continue
        by_cat.setdefault(cat, []).append(
            {
                "name": tname or f"{cat}_{len(by_cat.get(cat, [])) + 1}",
                "category": cat,
                "input": inp,
                "output": out,
            }
        )

    selected: List[Dict[str, Any]] = []
    # Fixed priority order: small, small_edge, medium, max, then any remaining categories
    cat_order = ["small", "small_edge", "medium", "max"] + sorted(
        c for c in by_cat if c not in CATEGORY_CAPS
    )
    for cat in cat_order:
        items = by_cat.get(cat, [])
        if not items:
            continue
        cap = CATEGORY_CAPS.get(cat, 4)
        if len(items) <= cap:
            selected.extend(items)
        else:
            idxs = sorted({int(round(i * (len(items) - 1) / (cap - 1))) for i in range(cap)})
            selected.extend(items[i] for i in idxs)
    return selected


def _ensure_hidden_tests_cached(needed_pids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Load cached hidden tests per problem_id, streaming HF `tests` only for missing IDs."""
    TESTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    loaded: Dict[str, List[Dict[str, Any]]] = {}
    missing: Set[str] = set()

    for pid in needed_pids:
        pfile = TESTS_CACHE_DIR / f"{pid}.json"
        if pfile.exists():
            with pfile.open("r", encoding="utf-8") as f:
                loaded[pid] = json.load(f)
        else:
            missing.add(pid)

    if not missing:
        return loaded

    from datasets import load_dataset

    stream = load_dataset(DATASET_REPO, "tests", split="train", streaming=True)
    current_pid: Optional[str] = None
    current_rows: List[Dict[str, Any]] = []

    def _flush(pid: str, rows: List[Dict[str, Any]]) -> None:
        selected = _select_hidden_cases_from_raw(rows)
        pfile = TESTS_CACHE_DIR / f"{pid}.json"
        with pfile.open("w", encoding="utf-8") as f:
            json.dump(selected, f, ensure_ascii=False)
        loaded[pid] = selected
        missing.discard(pid)

    for row in stream:
        pid = str(row.get("problem_id", ""))
        if current_pid is not None and pid != current_pid:
            if current_pid in missing:
                _flush(current_pid, current_rows)
                if not missing:
                    break
            current_pid = None
            current_rows = []

        if pid in missing:
            current_pid = pid
            current_rows.append(
                {
                    "test": row.get("test"),
                    "category": row.get("category"),
                    "input": row.get("input"),
                    "output": row.get("output"),
                }
            )

    if current_pid is not None and current_pid in missing:
        _flush(current_pid, current_rows)

    return loaded


def load_tasks(
    limit: Optional[int] = None,
    seed: int = 42,
    benchmark_name: str = "contestforge_2026",
) -> List[TaskItem]:
    """Load strictly post-cutoff Nov 2026 ContestForge algorithmic tasks.

    Default `limit=None` loads all 89 verified solvable problems (`solves == 4`, `seed.rating <= 2000`).
    """
    records = _load_or_build_problems_cache()
    ordered = _stratified_order(records, seed=seed)
    if limit is not None:
        ordered = ordered[:limit]

    needed_pids = [r["problem_id"] for r in ordered]
    hidden_map = _ensure_hidden_tests_cached(needed_pids)

    tasks: List[TaskItem] = []
    for rec in ordered:
        pid = rec["problem_id"]
        hidden_tests = hidden_map.get(pid, [])
        if not hidden_tests:
            continue
        tasks.append(
            TaskItem(
                task_id=rec["task_id"],
                benchmark=benchmark_name,
                tier=1,
                prompt=rec["prompt"],
                task_type="stdin_stdout",
                entry_point=None,
                starter_code="",
                visible_tests=rec["visible_tests"],
                hidden_tests=hidden_tests,
                reference_solution=None,
                metadata={
                    "source": DATASET_REPO,
                    "title": rec["title"],
                    "created_at": rec["created_at"],
                    "seed_rating": rec["seed_rating"],
                    "tags": rec["tags"],
                    "time_limit_s": rec["time_limit_s"],
                    "memory_limit_mb": rec["memory_limit_mb"],
                    "total_tests_reported": rec["total_tests_reported"],
                    "reference_solution_cpp": rec["reference_solution_cpp"],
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
    """Evaluate a Python candidate on ContestForge public examples or hidden judge tests."""
    clean_code = extract_python_code(code, starter_code=None)
    # Give Python slightly more headroom than C++ time limit (at least timeout_s)
    eff_timeout = max(float(timeout_s), float(task.metadata.get("time_limit_s", 2.0)) * 2.5)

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
        return run_stdin_stdout_tests(
            code=clean_code,
            tests=tests,
            timeout_s=eff_timeout,
            memory_limit_mb=memory_limit_mb,
            total_timeout_s=max(eff_timeout * len(tests) + 5.0, 20.0),
        )

    if split == "hidden":
        return run_stdin_stdout_tests(
            code=clean_code,
            tests=list(task.hidden_tests),
            timeout_s=eff_timeout,
            memory_limit_mb=memory_limit_mb,
            total_timeout_s=60.0,
            stop_after_consecutive_timeouts=3,
        )

    raise ValueError(f"Unsupported split: {split!r} (expected 'visible' or 'hidden')")
