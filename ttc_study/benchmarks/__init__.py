"""Unified single-turn benchmark registry and evaluation dispatcher.

Exposes:
- `load_benchmark(name: str, limit: int | None = None, seed: int = 42) -> list[TaskItem]`
- `evaluate_candidate(task: TaskItem, code: str, split: str = "visible", visible_count: int | None = None) -> TestRunResult`
- `list_benchmarks() -> list[str]`
- `resolve_benchmark_name(name: str) -> str`
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from ttc_study.benchmarks import (
    atcoder_adapter,
    bigcodebench_adapter,
    evalplus_adapter,
    lcb_adapter,
    scicode_adapter,
)
from ttc_study.schemas import TaskItem, TestRunResult

# Canonical single-turn benchmark names -> adapter modules
_REGISTRY: Dict[str, object] = {
    "evalplus": evalplus_adapter,
    "contestforge_2026": atcoder_adapter,
    "livecodebench": lcb_adapter,
    "bigcodebench_hard": bigcodebench_adapter,
    "scicode_verified": scicode_adapter,
}

# Friendly aliases -> canonical names
BENCHMARK_ALIASES: Dict[str, str] = {
    "evalplus": "evalplus",
    "humanevalplus": "evalplus",
    "humaneval_plus": "evalplus",
    "humaneval+": "evalplus",
    "contestforge_2026": "contestforge_2026",
    "contestforge": "contestforge_2026",
    "atcoder_2026": "contestforge_2026",
    "atcoder": "contestforge_2026",
    "livecodebench": "livecodebench",
    "lcb": "livecodebench",
    "lcb_v6": "livecodebench",
    "bigcodebench_hard": "bigcodebench_hard",
    "bigcodebench": "bigcodebench_hard",
    "bcb_hard": "bigcodebench_hard",
    "bcb": "bigcodebench_hard",
    "scicode_verified": "scicode_verified",
    "scicode": "scicode_verified",
}


def resolve_benchmark_name(name: str) -> str:
    """Normalize a benchmark name or alias to its canonical registry key."""
    key = name.strip().lower().replace("-", "_")
    if key in BENCHMARK_ALIASES:
        return BENCHMARK_ALIASES[key]
    raise KeyError(
        f"Unknown single-turn benchmark {name!r}. "
        f"Available: {sorted(_REGISTRY.keys())} (aliases: {sorted(BENCHMARK_ALIASES.keys())})"
    )


def list_benchmarks() -> List[str]:
    """Return canonical names of all registered single-turn benchmarks."""
    return list(_REGISTRY.keys())


def load_benchmark(
    name: str,
    limit: Optional[int] = None,
    seed: int = 42,
) -> List[TaskItem]:
    """Load `TaskItem` objects for a registered single-turn benchmark.

    Args:
        name: Canonical benchmark ID (`evalplus`, `contestforge_2026`, `livecodebench`,
              `bigcodebench_hard`, `scicode_verified`) or alias (e.g. `atcoder_2026`, `lcb`).
        limit: Optional maximum number of tasks to return. When `None`, returns all
               available tasks in deterministic stratified/canonical order.
        seed: Deterministic sampling seed (default 42).
    """
    canonical = resolve_benchmark_name(name)
    adapter = _REGISTRY[canonical]
    return adapter.load_tasks(limit=limit, seed=seed)  # type: ignore[attr-defined]


def evaluate_candidate(
    task: TaskItem,
    code: str,
    split: str = "visible",
    visible_count: Optional[int] = None,
    timeout_s: Optional[float] = None,
    memory_limit_mb: Optional[int] = None,
) -> TestRunResult:
    """Evaluate a candidate solution on a task's `visible` or `hidden` tests in an isolated sandbox.

    Visible and hidden evaluations always execute in completely separate subprocesses
    and temporary directories (zero test leakage).
    """
    canonical = resolve_benchmark_name(task.benchmark)
    adapter = _REGISTRY[canonical]
    kwargs = {
        "split": split,
        "visible_count": visible_count,
    }
    if timeout_s is not None:
        kwargs["timeout_s"] = timeout_s
    if memory_limit_mb is not None:
        kwargs["memory_limit_mb"] = memory_limit_mb
    return adapter.evaluate_task(task, code, **kwargs)  # type: ignore[attr-defined]


__all__ = [
    "BENCHMARK_ALIASES",
    "evaluate_candidate",
    "list_benchmarks",
    "load_benchmark",
    "resolve_benchmark_name",
]
