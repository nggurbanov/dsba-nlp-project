"""Resumable JSONL I/O and schema helpers compatible with ttc_study.io_utils."""
from __future__ import annotations

import dataclasses
import datetime
import fcntl
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from ttc_study.schemas import AttemptRecord, SelectorRecord, TestRunResult, UsageStats

logger = logging.getLogger(__name__)

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: Dict[str, threading.Lock] = {}

try:
    from ttc_study import io_utils as _ext_io_utils  # type: ignore
except ImportError:
    _ext_io_utils = None


def _get_thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_filename_part(value: str) -> str:
    """Convert an arbitrary identifier into a filename-safe token without double underscores."""
    cleaned = re.sub(r"[^A-Za-z0-9.\-]+", "_", value.strip())
    cleaned = re.sub(r"_{2,}", "_", cleaned).strip("_")
    return cleaned or "unknown"


def run_jsonl_path(
    runs_dir: Path,
    benchmark: str,
    model_id: str,
    effort: str,
    mode: str,
) -> Path:
    fname = (
        f"{sanitize_filename_part(benchmark)}"
        f"__{sanitize_filename_part(model_id)}"
        f"__{sanitize_filename_part(effort)}"
        f"__{sanitize_filename_part(mode)}.jsonl"
    )
    return Path(runs_dir) / fname


def selector_jsonl_path(
    selectors_dir: Path,
    benchmark: str,
    generator_model_id: str,
    effort: str,
    verifier_model_id: str,
    selector_type: str,
) -> Path:
    fname = (
        f"{sanitize_filename_part(benchmark)}"
        f"__{sanitize_filename_part(generator_model_id)}"
        f"__{sanitize_filename_part(effort)}"
        f"__{sanitize_filename_part(verifier_model_id)}"
        f"__{sanitize_filename_part(selector_type)}.jsonl"
    )
    return Path(selectors_dir) / fname


def append_jsonl(path: Path | str, record: Any) -> None:
    """Append a single JSON object line atomically (thread- and process-safe)."""
    p = Path(path)
    if hasattr(record, "to_dict"):
        payload = record.to_dict()
    elif dataclasses.is_dataclass(record):
        payload = dataclasses.asdict(record)
    else:
        payload = record

    if _ext_io_utils is not None and hasattr(_ext_io_utils, "append_jsonl"):
        _ext_io_utils.append_jsonl(p, payload)
        return

    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    tlock = _get_thread_lock(p)
    with tlock:
        with p.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Load all valid JSON object lines from a JSONL file."""
    p = Path(path)
    if not p.exists():
        return []
    if _ext_io_utils is not None and hasattr(_ext_io_utils, "load_jsonl"):
        return list(_ext_io_utils.load_jsonl(p))
    if _ext_io_utils is not None and hasattr(_ext_io_utils, "read_jsonl"):
        return list(_ext_io_utils.read_jsonl(p))

    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping corrupt JSONL line %s:%d (%s)", p, lineno, exc)
    return rows


def _filter_dataclass_kwargs(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    valid_fields = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in data.items() if k in valid_fields}


def usage_from_dict(d: Optional[Dict[str, Any]]) -> UsageStats:
    if isinstance(d, UsageStats):
        return d
    if not isinstance(d, dict):
        return UsageStats()
    return UsageStats(**_filter_dataclass_kwargs(UsageStats, d))


def test_result_from_dict(d: Optional[Dict[str, Any]]) -> TestRunResult:
    if isinstance(d, TestRunResult):
        return d
    if not isinstance(d, dict):
        return TestRunResult()
    return TestRunResult(**_filter_dataclass_kwargs(TestRunResult, d))


def attempt_from_dict(d: Dict[str, Any]) -> AttemptRecord:
    raw = dict(d)
    raw["usage"] = usage_from_dict(raw.get("usage"))
    raw["visible"] = test_result_from_dict(raw.get("visible"))
    raw["hidden"] = test_result_from_dict(raw.get("hidden"))
    return AttemptRecord(**_filter_dataclass_kwargs(AttemptRecord, raw))


def selector_from_dict(d: Dict[str, Any]) -> SelectorRecord:
    raw = dict(d)
    raw["usage"] = usage_from_dict(raw.get("usage"))
    return SelectorRecord(**_filter_dataclass_kwargs(SelectorRecord, raw))


AttemptKey = Tuple[str, str, str, str, int, int]
SelectorKey = Tuple[str, str, str, str, str, str]


def attempt_key(rec: AttemptRecord | Dict[str, Any]) -> AttemptKey:
    if isinstance(rec, AttemptRecord):
        return (
            str(rec.task_id),
            str(rec.model_id),
            str(rec.reasoning_effort),
            str(rec.mode),
            int(rec.attempt_idx),
            int(rec.turn_idx),
        )
    return (
        str(rec["task_id"]),
        str(rec["model_id"]),
        str(rec["reasoning_effort"]),
        str(rec["mode"]),
        int(rec["attempt_idx"]),
        int(rec["turn_idx"]),
    )


def selector_key(rec: SelectorRecord | Dict[str, Any]) -> SelectorKey:
    if isinstance(rec, SelectorRecord):
        return (
            str(rec.task_id),
            str(rec.benchmark),
            str(rec.generator_model_id),
            str(rec.generator_effort),
            str(rec.verifier_model_id),
            str(rec.selector_type),
        )
    return (
        str(rec["task_id"]),
        str(rec["benchmark"]),
        str(rec["generator_model_id"]),
        str(rec["generator_effort"]),
        str(rec["verifier_model_id"]),
        str(rec["selector_type"]),
    )


def load_existing_attempt_keys(paths: Iterable[Path | str]) -> Set[AttemptKey]:
    keys: Set[AttemptKey] = set()
    for path in paths:
        for row in load_jsonl(path):
            try:
                keys.add(attempt_key(row))
            except KeyError:
                continue
    return keys


def load_attempts_dir(runs_dir: Path | str) -> List[AttemptRecord]:
    """Load and deduplicate (latest wins) all AttemptRecord files under runs_dir."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    dedup: Dict[Tuple[str, str, str, str, str, int, int], AttemptRecord] = {}
    for p in sorted(root.rglob("*.jsonl")):
        for row in load_jsonl(p):
            try:
                rec = attempt_from_dict(row)
            except Exception as exc:
                logger.warning("Skipping malformed AttemptRecord in %s: %s", p, exc)
                continue
            full_key = (
                rec.benchmark,
                rec.task_id,
                rec.model_id,
                rec.reasoning_effort,
                rec.mode,
                rec.attempt_idx,
                rec.turn_idx,
            )
            dedup[full_key] = rec
    return list(dedup.values())


def load_selectors_dir(selectors_dir: Path | str) -> List[SelectorRecord]:
    """Load and deduplicate (latest wins) all SelectorRecord files under selectors_dir."""
    root = Path(selectors_dir)
    if not root.exists():
        return []
    dedup: Dict[Tuple[str, str, str, str, str, str, str], SelectorRecord] = {}
    for p in sorted(root.rglob("*.jsonl")):
        for row in load_jsonl(p):
            try:
                rec = selector_from_dict(row)
            except Exception as exc:
                logger.warning("Skipping malformed SelectorRecord in %s: %s", p, exc)
                continue
            mode_tag = str(rec.extra.get("mode", "parallel"))
            full_key = (
                rec.benchmark,
                rec.task_id,
                rec.generator_model_id,
                rec.generator_effort,
                rec.verifier_model_id,
                rec.selector_type,
                mode_tag,
            )
            dedup[full_key] = rec
    return list(dedup.values())
