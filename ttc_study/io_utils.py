"""Resumable append-only JSONL I/O, deduplication keys, and raw artifact helpers."""
from __future__ import annotations

import dataclasses
import fcntl
import json
import logging
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple, Union

from ttc_study.schemas import AttemptRecord, SelectorRecord, UsageStats

logger = logging.getLogger(__name__)

AttemptKey = Tuple[str, str, str, str, int, int]
SelectorKey = Tuple[str, str, str, str, str]

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def utc_now_iso() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_filename(value: str) -> str:
    """Sanitize arbitrary IDs (e.g. model/task IDs with slashes or colons) for paths."""
    cleaned = _SAFE_NAME_RE.sub("_", str(value).strip())
    return cleaned.strip("._") or "item"


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def record_to_dict(record: Any) -> Dict[str, Any]:
    """Convert a dataclass or mapping record to a plain dictionary."""
    if isinstance(record, Mapping):
        return dict(record)
    if hasattr(record, "to_dict") and callable(record.to_dict):
        return dict(record.to_dict())
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        return dataclasses.asdict(record)
    raise TypeError(f"Unsupported record type: {type(record).__name__}")


def make_attempt_key(
    task_id: str,
    model_id: str,
    reasoning_effort: Optional[str],
    mode: str,
    attempt_idx: int,
    turn_idx: int = 0,
) -> AttemptKey:
    """Build the canonical 6-tuple deduplication key for an AttemptRecord."""
    return (
        str(task_id),
        str(model_id),
        "" if reasoning_effort is None else str(reasoning_effort),
        str(mode),
        int(attempt_idx),
        int(turn_idx),
    )


def attempt_dedup_key(record: Union[AttemptRecord, Mapping[str, Any]]) -> AttemptKey:
    """Extract canonical deduplication key from an AttemptRecord or raw dict."""
    if isinstance(record, AttemptRecord):
        return make_attempt_key(
            task_id=record.task_id,
            model_id=record.model_id,
            reasoning_effort=record.reasoning_effort,
            mode=record.mode,
            attempt_idx=record.attempt_idx,
            turn_idx=record.turn_idx,
        )
    return make_attempt_key(
        task_id=record["task_id"],
        model_id=record["model_id"],
        reasoning_effort=record.get("reasoning_effort", ""),
        mode=record["mode"],
        attempt_idx=record["attempt_idx"],
        turn_idx=record.get("turn_idx", 0),
    )


def make_selector_key(
    task_id: str,
    generator_model_id: str,
    generator_effort: Optional[str],
    verifier_model_id: str,
    selector_type: str,
) -> SelectorKey:
    """Build the canonical 5-tuple deduplication key for a SelectorRecord."""
    return (
        str(task_id),
        str(generator_model_id),
        "" if generator_effort is None else str(generator_effort),
        str(verifier_model_id),
        str(selector_type),
    )


def selector_dedup_key(record: Union[SelectorRecord, Mapping[str, Any]]) -> SelectorKey:
    """Extract canonical deduplication key from a SelectorRecord or raw dict."""
    if isinstance(record, SelectorRecord):
        return make_selector_key(
            task_id=record.task_id,
            generator_model_id=record.generator_model_id,
            generator_effort=record.generator_effort,
            verifier_model_id=record.verifier_model_id,
            selector_type=record.selector_type,
        )
    return make_selector_key(
        task_id=record["task_id"],
        generator_model_id=record["generator_model_id"],
        generator_effort=record.get("generator_effort", ""),
        verifier_model_id=record["verifier_model_id"],
        selector_type=record["selector_type"],
    )


def default_log_path(
    data_dir: Union[str, Path],
    stage: int,
    benchmark: str,
    model_id: str,
    reasoning_effort: Optional[str],
    mode: str,
) -> Path:
    """Canonical append-only JSONL path per (stage, benchmark, model, effort, mode)."""
    effort_tag = sanitize_filename(reasoning_effort or "default")
    fname = f"{sanitize_filename(model_id)}__{effort_tag}__{sanitize_filename(mode)}.jsonl"
    return Path(data_dir) / f"stage{stage}" / sanitize_filename(benchmark) / fname


def append_jsonl(
    path: Union[str, Path],
    record: Any,
    *,
    fsync: bool = False,
) -> None:
    """Append a single JSON record to a JSONL file under an exclusive flock."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = record_to_dict(record)
    line = json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n"

    with target.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            fh.write(line)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def append_jsonl_batch(
    path: Union[str, Path],
    records: Iterable[Any],
    *,
    fsync: bool = False,
) -> int:
    """Append multiple JSON records to a JSONL file under a single exclusive flock."""
    lines = [
        json.dumps(record_to_dict(r), ensure_ascii=False, default=_json_default) + "\n"
        for r in records
    ]
    if not lines:
        return 0

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            fh.writelines(lines)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return len(lines)


def iter_jsonl(
    path: Union[str, Path],
    *,
    skip_corrupt: bool = True,
) -> Iterator[Dict[str, Any]]:
    """Yield parsed JSON objects from a JSONL file under a shared flock."""
    target = Path(path)
    if not target.exists():
        return

    with target.open("r", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            for lineno, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    if skip_corrupt:
                        logger.warning(
                            "Skipping corrupt JSONL line %d in %s: %s",
                            lineno,
                            target,
                            exc,
                        )
                        continue
                    raise
                if isinstance(obj, dict):
                    yield obj
                elif not skip_corrupt:
                    raise ValueError(
                        f"Expected JSON object at line {lineno} in {target}, got {type(obj).__name__}"
                    )
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_jsonl(
    path: Union[str, Path],
    *,
    skip_corrupt: bool = True,
) -> List[Dict[str, Any]]:
    """Read all valid JSON objects from a JSONL file."""
    return list(iter_jsonl(path, skip_corrupt=skip_corrupt))


def load_completed_attempt_keys(
    path: Union[str, Path],
    *,
    skip_corrupt: bool = True,
) -> Set[AttemptKey]:
    """Load the set of completed AttemptKeys from an existing JSONL log."""
    keys: Set[AttemptKey] = set()
    for row in iter_jsonl(path, skip_corrupt=skip_corrupt):
        try:
            keys.add(attempt_dedup_key(row))
        except KeyError as exc:
            if skip_corrupt:
                logger.warning("Skipping record missing key %s in %s", exc, path)
                continue
            raise
    return keys


# Convenient alias
load_completed_keys = load_completed_attempt_keys


def load_completed_selector_keys(
    path: Union[str, Path],
    *,
    skip_corrupt: bool = True,
) -> Set[SelectorKey]:
    """Load the set of completed SelectorKeys from an existing selector JSONL log."""
    keys: Set[SelectorKey] = set()
    for row in iter_jsonl(path, skip_corrupt=skip_corrupt):
        try:
            keys.add(selector_dedup_key(row))
        except KeyError as exc:
            if skip_corrupt:
                logger.warning("Skipping selector record missing key %s in %s", exc, path)
                continue
            raise
    return keys


def load_attempts(
    path: Union[str, Path],
    *,
    dedup: bool = True,
    skip_corrupt: bool = True,
) -> List[AttemptRecord]:
    """Load AttemptRecord objects from a JSONL file, optionally deduplicating (latest wins)."""
    records: List[AttemptRecord] = []
    by_key: Dict[AttemptKey, AttemptRecord] = {}
    for row in iter_jsonl(path, skip_corrupt=skip_corrupt):
        try:
            rec = AttemptRecord.from_dict(row)
        except Exception as exc:
            if skip_corrupt:
                logger.warning("Skipping invalid AttemptRecord in %s: %s", path, exc)
                continue
            raise
        if dedup:
            by_key[attempt_dedup_key(rec)] = rec
        else:
            records.append(rec)
    return list(by_key.values()) if dedup else records


def load_attempts_from_dir(
    directory: Union[str, Path],
    *,
    pattern: str = "*.jsonl",
    dedup: bool = True,
    skip_corrupt: bool = True,
) -> List[AttemptRecord]:
    """Recursively load AttemptRecord objects from all matching JSONL files under a directory."""
    root = Path(directory)
    if not root.exists():
        return []
    records: List[AttemptRecord] = []
    by_key: Dict[AttemptKey, AttemptRecord] = {}
    for jsonl_file in sorted(root.rglob(pattern)):
        for rec in load_attempts(jsonl_file, dedup=False, skip_corrupt=skip_corrupt):
            if dedup:
                by_key[attempt_dedup_key(rec)] = rec
            else:
                records.append(rec)
    return list(by_key.values()) if dedup else records


def _selector_from_dict(d: Dict[str, Any]) -> SelectorRecord:
    d = dict(d)
    if isinstance(d.get("usage"), dict):
        d["usage"] = UsageStats(**d["usage"])
    return SelectorRecord(**d)


def load_selectors(
    path: Union[str, Path],
    *,
    dedup: bool = True,
    skip_corrupt: bool = True,
) -> List[SelectorRecord]:
    """Load SelectorRecord objects from a JSONL file, optionally deduplicating (latest wins)."""
    records: List[SelectorRecord] = []
    by_key: Dict[SelectorKey, SelectorRecord] = {}
    for row in iter_jsonl(path, skip_corrupt=skip_corrupt):
        try:
            rec = _selector_from_dict(row)
        except Exception as exc:
            if skip_corrupt:
                logger.warning("Skipping invalid SelectorRecord in %s: %s", path, exc)
                continue
            raise
        if dedup:
            by_key[selector_dedup_key(rec)] = rec
        else:
            records.append(rec)
    return list(by_key.values()) if dedup else records


class ResumableJsonlWriter:
    """Thread-safe & process-safe resumable append-only JSONL writer with dedup index."""

    def __init__(
        self,
        path: Union[str, Path],
        *,
        key_fn: Callable[[Any], Tuple[Any, ...]] = attempt_dedup_key,
        fsync: bool = False,
    ) -> None:
        self.path = Path(path)
        self.key_fn = key_fn
        self.fsync = fsync
        self._lock = threading.Lock()
        self._completed_keys: Set[Tuple[Any, ...]] = set()
        self.reload_keys()

    @property
    def completed_keys(self) -> Set[Tuple[Any, ...]]:
        with self._lock:
            return set(self._completed_keys)

    def __len__(self) -> int:
        with self._lock:
            return len(self._completed_keys)

    def reload_keys(self) -> int:
        """Scan the JSONL file from disk and rebuild the in-memory completed key set."""
        keys: Set[Tuple[Any, ...]] = set()
        for row in iter_jsonl(self.path, skip_corrupt=True):
            try:
                keys.add(self.key_fn(row))
            except KeyError:
                continue
        with self._lock:
            self._completed_keys = keys
            return len(self._completed_keys)

    def has_key(self, key: Tuple[Any, ...]) -> bool:
        with self._lock:
            return key in self._completed_keys

    def has_attempt(
        self,
        task_id: str,
        model_id: str,
        reasoning_effort: Optional[str],
        mode: str,
        attempt_idx: int,
        turn_idx: int = 0,
    ) -> bool:
        key = make_attempt_key(
            task_id=task_id,
            model_id=model_id,
            reasoning_effort=reasoning_effort,
            mode=mode,
            attempt_idx=attempt_idx,
            turn_idx=turn_idx,
        )
        return self.has_key(key)

    def write(
        self,
        record: Any,
        *,
        skip_if_duplicate: bool = False,
        fsync: Optional[bool] = None,
    ) -> bool:
        """Append record to JSONL and update the dedup index. Returns False if skipped."""
        key = self.key_fn(record)
        use_fsync = self.fsync if fsync is None else fsync
        with self._lock:
            if skip_if_duplicate and key in self._completed_keys:
                return False
            append_jsonl(self.path, record, fsync=use_fsync)
            self._completed_keys.add(key)
            return True

    def write_batch(
        self,
        records: Iterable[Any],
        *,
        skip_if_duplicate: bool = False,
        fsync: Optional[bool] = None,
    ) -> int:
        """Append a batch of records atomically under lock. Returns number written."""
        use_fsync = self.fsync if fsync is None else fsync
        with self._lock:
            to_write: List[Any] = []
            new_keys: List[Tuple[Any, ...]] = []
            for rec in records:
                key = self.key_fn(rec)
                if skip_if_duplicate and (key in self._completed_keys or key in new_keys):
                    continue
                to_write.append(rec)
                new_keys.append(key)
            if not to_write:
                return 0
            count = append_jsonl_batch(self.path, to_write, fsync=use_fsync)
            self._completed_keys.update(new_keys)
            return count


def save_raw_artifact(
    artifact_dir: Union[str, Path],
    name: str,
    content: Union[str, bytes, Mapping[str, Any], List[Any]],
    *,
    subdir: Optional[Union[str, Path]] = None,
    overwrite: bool = True,
    indent: Optional[int] = 2,
) -> Path:
    """Atomically save a raw rich artifact (JSON, text, diff, or bytes) to disk."""
    base = Path(artifact_dir)
    if subdir is not None:
        base = base / Path(subdir)
    base.mkdir(parents=True, exist_ok=True)

    target = base / name
    if target.exists() and not overwrite:
        return target

    if isinstance(content, bytes):
        raw_bytes = content
    elif isinstance(content, str):
        raw_bytes = content.encode("utf-8")
    else:
        raw_bytes = (
            json.dumps(content, ensure_ascii=False, indent=indent, default=_json_default)
            + "\n"
        ).encode("utf-8")

    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=str(base))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_bytes)
            fh.flush()
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return target


def save_attempt_artifact(
    artifact_dir: Union[str, Path],
    benchmark: str,
    model_id: str,
    task_id: str,
    attempt_idx: int,
    payload: Union[str, bytes, Mapping[str, Any], List[Any]],
    *,
    turn_idx: int = 0,
    suffix: str = ".json",
    overwrite: bool = True,
) -> Path:
    """Save a per-attempt rich artifact under a clean benchmark/model/task hierarchy."""
    subdir = (
        Path(sanitize_filename(benchmark))
        / sanitize_filename(model_id)
        / sanitize_filename(task_id)
    )
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    filename = f"attempt_{int(attempt_idx)}_turn_{int(turn_idx)}{ext}"
    return save_raw_artifact(
        artifact_dir=artifact_dir,
        name=filename,
        content=payload,
        subdir=subdir,
        overwrite=overwrite,
    )
