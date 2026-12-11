#!/usr/bin/env python3
"""Modal Sandbox runner for Stage 1 Docker benchmarks (MaxxBench, TB3, TB-Science).

Architecture:
  - Runs the multi-turn LLM coding agent locally on this host talking directly to
    https://ai.redivo.ru/v1 (zero secrets inside containers, full network isolation).
  - Executes all agent tools inside per-rollout Modal Sandboxes built from each
    task's `environment/Dockerfile` (cached remotely by Modal across rollouts).
  - Captures per-turn git diff snapshots, exact token/cache/reasoning/list_cost_usd
    telemetry, and objective visible self-test outcomes.
  - Transfers ONLY declared artifacts (or `[[verifier.collect]]` outputs such as
    `/logs/artifacts/model.patch`) into a fresh, network-isolated (`block_network=True`)
    verifier Modal Sandbox to run hidden `tests/test.sh` (zero leakage).
  - Writes exact `ttc_study.schemas.AttemptRecord` JSONL files into `data/runs/`
    matching `<benchmark>__<model_id>__<effort>__parallel.jsonl` 1-to-1.
  - Tracks estimated Modal CPU+RAM spend persistently and enforces a hard $ cap.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import fcntl
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import modal

# Import canonical study schemas & I/O directly to guarantee 1-to-1 compatibility
PROJECT_ROOT = Path(os.environ.get("TTC_PROJECT_ROOT", "/Users/tyrell/Projects/hse/ttc-coding-study"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dataclasses  # noqa: E402
import yaml  # noqa: E402

from ttc_study.io_utils import (  # noqa: E402
    append_jsonl,
    load_completed_attempt_keys,
    make_attempt_key,
    sanitize_filename,
    utc_now_iso,
)
from ttc_study.schemas import AttemptRecord, ModelSpec, TestRunResult, UsageStats  # noqa: E402


def load_models_from_yaml(path: Optional[Path] = None) -> Dict[str, ModelSpec]:
    target = path or (PROJECT_ROOT / "configs" / "models.yaml")
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    items = raw.get("models", raw) if isinstance(raw, dict) else raw
    valid = {f.name for f in dataclasses.fields(ModelSpec)}
    models: Dict[str, ModelSpec] = {}
    for entry in items:
        spec = ModelSpec(**{k: v for k, v in entry.items() if k in valid})
        models[spec.id] = spec
    return models


def resolve_redivo_key() -> str:
    for name in ("REDIVO_AI_API_KEY", "REDIVO_API_KEY"):
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError("REDIVO_AI_API_KEY is not set in environment.")


HARBOR_ROOT = Path(os.environ.get("TTC_HARBOR_ROOT", str(PROJECT_ROOT / "harbor_modal")))
DEFAULT_MODAL_SPEND_PATH = HARBOR_ROOT / "modal_spend.json"
MODAL_APP_NAME = "ttc-coding-study-harbor"

# Modal approximate pricing per sandbox-second
MODAL_CPU_USD_PER_SEC = 0.0000131
MODAL_MEM_GIB_USD_PER_SEC = 0.00000222

RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}

SYSTEM_PROMPT = """You are an expert software engineer and scientist solving a real-world engineering task inside a Linux container.

Workspace & Environment:
- Your default working directory is `/app` (unless otherwise stated in the task prompt).
- You have tools to explore and modify files and execute shell commands:
  - `bash`: run bash commands in the container.
  - `read_file`: read line ranges of a file with line numbers.
  - `write_file`: create or overwrite a file cleanly.
  - `str_replace`: perform an exact single-match string replacement in a file.
  - `finish`: call this when your solution is complete and verified.

Guidelines:
1. Carefully read the full task specification and inspect `/app` efficiently. Batch independent `read_file` or `bash` inspections into parallel tool calls in a single turn whenever possible.
2. Aim to finish initial exploration within 3–6 turns and begin implementing your edits early — do not spend most of your turn or time budget purely reading files without writing code.
3. Make clean, well-scoped changes that satisfy every requirement and edge case in the specification.
4. ALWAYS verify your work before calling `finish`:
   - If the repository already has a test suite (e.g., `pytest`, `go test`, `npm test`, `cargo test`, `bun test`), run the relevant tests and make sure they pass.
   - If the task asks you to build a script/CLI/model/output file, run thorough self-checks on edge cases and verify the exact required file paths and output formats.
   - If any test or check fails, inspect the error, fix the root cause, and re-run until green.
5. Keep your changes clean (avoid leaving stray junk files in git repos) and ensure all requested deliverable files exist at their exact target paths.
6. Respect pacing notices (remaining turns & wall-clock seconds) and call `finish` once your solution is written and verified.
"""

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside the container (default cwd: /app). Returns exit_code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (default 120, max 300).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range of a text file with line numbers (1-indexed, inclusive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to /app or absolute)."},
                    "start_line": {"type": "integer", "description": "Start line (1-indexed, default 1)."},
                    "end_line": {"type": "integer", "description": "End line (inclusive, default start_line + 249)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file, creating parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to /app or absolute)."},
                    "content": {"type": "string", "description": "Complete file contents to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": "Replace an exact unique substring in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path (relative to /app or absolute)."},
                    "old_str": {"type": "string", "description": "Exact existing text to replace (must occur exactly once)."},
                    "new_str": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Declare that you have completed and verified the task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of changes and verification."},
                    "self_test_passed": {
                        "type": "boolean",
                        "description": "Whether your final test/self-check suite passed.",
                    },
                    "self_test_command": {
                        "type": "string",
                        "description": "The test or verification command you ran.",
                    },
                },
                "required": ["summary", "self_test_passed"],
            },
        },
    },
]


class ModalBudgetExceeded(RuntimeError):
    """Raised when estimated cumulative Modal spend hits the configured safety cap."""


class ModalSpendTracker:
    """Thread/process-safe cumulative Modal spend tracker with hard dollar cap."""

    def __init__(self, path: Path, max_spend_usd: float) -> None:
        self.path = path
        self.lock_path = path.with_suffix(".json.lock")
        self.max_spend_usd = float(max_spend_usd)
        self._async_lock = asyncio.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cached_total = self._read_total_unlocked()

    def _read_state_unlocked(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {
                "total_usd": 0.0,
                "total_sandbox_seconds": 0.0,
                "sandboxes_launched": 0,
                "by_benchmark": {},
                "updated_at": utc_now_iso(),
            }
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {
            "total_usd": 0.0,
            "total_sandbox_seconds": 0.0,
            "sandboxes_launched": 0,
            "by_benchmark": {},
            "updated_at": utc_now_iso(),
        }

    def _read_total_unlocked(self) -> float:
        return float(self._read_state_unlocked().get("total_usd", 0.0))

    def total_usd(self) -> float:
        return self._cached_total

    def check_budget(self, reserve_usd: float = 0.0) -> None:
        if self._cached_total + reserve_usd >= self.max_spend_usd:
            raise ModalBudgetExceeded(
                f"Modal spend safety cap reached: ${self._cached_total:.4f} >= ${self.max_spend_usd:.2f}"
            )

    @staticmethod
    def estimate_cost(duration_s: float, cpu: float, memory_mb: int) -> float:
        mem_gib = float(memory_mb) / 1024.0
        return max(0.0, float(duration_s)) * (
            float(cpu) * MODAL_CPU_USD_PER_SEC + mem_gib * MODAL_MEM_GIB_USD_PER_SEC
        )

    async def record(
        self,
        *,
        benchmark: str,
        kind: str,
        duration_s: float,
        cpu: float,
        memory_mb: int,
    ) -> float:
        cost = self.estimate_cost(duration_s, cpu, memory_mb)
        async with self._async_lock:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_path.open("a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    state = self._read_state_unlocked()
                    state["total_usd"] = float(state.get("total_usd", 0.0)) + cost
                    state["total_sandbox_seconds"] = (
                        float(state.get("total_sandbox_seconds", 0.0)) + max(0.0, duration_s)
                    )
                    state["sandboxes_launched"] = int(state.get("sandboxes_launched", 0)) + 1
                    by_b = state.setdefault("by_benchmark", {})
                    b_entry = by_b.setdefault(benchmark, {"usd": 0.0, "seconds": 0.0, "count": 0})
                    b_entry["usd"] = float(b_entry.get("usd", 0.0)) + cost
                    b_entry["seconds"] = float(b_entry.get("seconds", 0.0)) + max(0.0, duration_s)
                    b_entry["count"] = int(b_entry.get("count", 0)) + 1
                    state["updated_at"] = utc_now_iso()
                    tmp = self.path.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                    tmp.replace(self.path)
                    self._cached_total = float(state["total_usd"])
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return cost


def truncate_middle(text: str, max_chars: int = 12000) -> str:
    if not text or len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _extract_reasoning(message: Dict[str, Any]) -> str:
    parts: List[str] = []
    rc = message.get("reasoning_content")
    if isinstance(rc, str) and rc.strip():
        parts.append(rc.strip())
    r = message.get("reasoning")
    if isinstance(r, str) and r.strip() and r.strip() not in parts:
        parts.append(r.strip())
    elif isinstance(r, dict):
        for k in ("text", "summary", "content"):
            v = r.get(k)
            if isinstance(v, str) and v.strip() and v.strip() not in parts:
                parts.append(v.strip())
                break
    return "\n\n".join(parts)


def _as_int(v: Any) -> int:
    try:
        return int(v) if v is not None else 0
    except (TypeError, ValueError):
        return 0


def _parse_turn_usage(
    model: ModelSpec,
    data: Dict[str, Any],
    latency_s: float,
) -> Dict[str, Any]:
    raw_u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    p_det = raw_u.get("prompt_tokens_details") or raw_u.get("input_tokens_details") or {}
    c_det = raw_u.get("completion_tokens_details") or raw_u.get("output_tokens_details") or {}
    if not isinstance(p_det, dict):
        p_det = {}
    if not isinstance(c_det, dict):
        c_det = {}

    prompt_tokens = _as_int(raw_u.get("prompt_tokens") or raw_u.get("input_tokens"))
    cached_tokens = _as_int(
        p_det.get("cached_tokens")
        or raw_u.get("cache_read_input_tokens")
        or raw_u.get("prompt_cache_hit_tokens")
        or raw_u.get("cached_tokens")
    )
    cache_creation_tokens = _as_int(
        raw_u.get("cache_creation_input_tokens")
        or p_det.get("cache_write_tokens")
        or p_det.get("cache_creation_tokens")
    )
    if prompt_tokens < cached_tokens:
        prompt_tokens = prompt_tokens + cached_tokens + cache_creation_tokens

    completion_tokens = _as_int(raw_u.get("completion_tokens") or raw_u.get("output_tokens"))
    reasoning_tokens = _as_int(
        c_det.get("reasoning_tokens") or raw_u.get("reasoning_tokens")
    )
    # Also check opencode nested token telemetry if reasoning_tokens is 0
    if reasoning_tokens == 0 and isinstance(raw_u.get("opencode"), dict):
        oc_tok = raw_u["opencode"].get("tokens")
        if isinstance(oc_tok, dict):
            reasoning_tokens = _as_int(oc_tok.get("reasoning"))
            if cached_tokens == 0:
                cached_tokens = _as_int(oc_tok.get("cache_read"))
            if cache_creation_tokens == 0:
                cache_creation_tokens = _as_int(oc_tok.get("cache_write_5m")) + _as_int(
                    oc_tok.get("cache_write_1h")
                )

    total_tokens = _as_int(raw_u.get("total_tokens"))
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens

    list_cost_usd = model.compute_list_cost(prompt_tokens, cached_tokens, completion_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "latency_s": latency_s,
        "list_cost_usd": list_cost_usd,
        "raw_usage": raw_u,
    }


class RedivoToolClient:
    """Async OpenAI-compatible client for Redivo AI with tool calling & retry backoff."""

    def __init__(self, concurrency: int = 24, timeout_s: float = 420.0) -> None:
        self.api_key = resolve_redivo_key()
        self.base_url = os.environ.get("REDIVO_AI_BASE_URL", "https://ai.redivo.ru/v1").rstrip("/")
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=timeout_s, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=32),
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    async def chat(
        self,
        *,
        model: ModelSpec,
        messages: List[Dict[str, Any]],
        reasoning_effort: str,
        temperature: float,
        tools: List[Dict[str, Any]],
        seed: Optional[int] = None,
        max_retries: int = 6,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model.api_model,
            "messages": messages,
            "temperature": temperature,
            "tools": tools,
            "tool_choice": "auto",
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if seed is not None:
            payload["seed"] = seed

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "ttc-coding-study-modal/1.0",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            t0 = time.monotonic()
            retry_delay: Optional[float] = None
            try:
                async with self.sem:
                    resp = await self.client.post(url, headers=headers, json=payload)
                latency_s = time.monotonic() - t0
                if resp.status_code == 200:
                    data = resp.json()
                    if "error" in data and "choices" not in data:
                        raise RuntimeError(f"API error payload: {str(data['error'])[:300]}")
                    return {"data": data, "latency_s": latency_s, "retries": attempt}
                if resp.status_code in RETRYABLE_HTTP_STATUS and attempt < max_retries:
                    ra = resp.headers.get("retry-after")
                    if ra:
                        try:
                            retry_delay = min(60.0, max(1.0, float(ra)))
                        except ValueError:
                            retry_delay = None
                    if retry_delay is None:
                        retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:250]}")
                else:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < max_retries:
                    retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                else:
                    raise RuntimeError(f"LLM transport error after retries: {exc}") from exc

            if retry_delay is not None:
                await asyncio.sleep(retry_delay)

        raise RuntimeError(f"LLM request failed: {last_err}")


# ---------------------------------------------------------------------------
# Modal Sandbox Helper Utilities
# ---------------------------------------------------------------------------

async def sb_exec_text(
    sb: modal.Sandbox,
    cmd: str,
    *,
    timeout_s: int = 120,
    workdir: Optional[str] = None,
) -> Tuple[int, str, str, bool]:
    """Run bash command in Modal sandbox; returns (exit_code, stdout, stderr, timed_out)."""
    kwargs: Dict[str, Any] = {"timeout": timeout_s + 10, "text": True}
    if workdir:
        kwargs["workdir"] = workdir
    try:
        proc = await sb.exec.aio("bash", "-lc", cmd, **kwargs)
        try:
            # Close stdin immediately so commands like bare `cat` never hang waiting for EOF
            try:
                proc.stdin.write_eof()
                await proc.stdin.drain.aio()
            except Exception:
                pass
            stdout_t = asyncio.create_task(proc.stdout.read.aio())
            stderr_t = asyncio.create_task(proc.stderr.read.aio())
            rc = await asyncio.wait_for(proc.wait.aio(), timeout=timeout_s)
            out = await asyncio.wait_for(stdout_t, timeout=15)
            err = await asyncio.wait_for(stderr_t, timeout=15)
            return int(rc), out or "", err or "", False
        except asyncio.TimeoutError:
            return 124, "", f"Command timed out after {timeout_s}s", True
    except Exception as exc:
        return 1, "", f"Sandbox exec error: {exc}", False


async def sb_upload_tar(sb: modal.Sandbox, tar_bytes: bytes, dest_dir: str) -> Tuple[int, str]:
    """Upload tar archive bytes into dest_dir inside sandbox via chunked stdin."""
    proc = await sb.exec.aio(
        "bash",
        "-lc",
        f"mkdir -p {dest_dir} && tar -xf - -C {dest_dir}",
        text=False,
        timeout=180,
    )
    chunk_size = 262144
    for i in range(0, len(tar_bytes), chunk_size):
        proc.stdin.write(tar_bytes[i : i + chunk_size])
        await proc.stdin.drain.aio()
    proc.stdin.write_eof()
    await proc.stdin.drain.aio()
    err = await proc.stderr.read.aio()
    rc = await proc.wait.aio()
    return int(rc), (err.decode("utf-8", errors="replace") if isinstance(err, bytes) else str(err))


def make_tar_from_local_dir(src_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.name == ".DS_Store":
                continue
            rel = p.relative_to(src_dir)
            tf.add(p, arcname=str(rel), recursive=False)
    return buf.getvalue()


def normalize_artifact_paths(artifacts: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for a in artifacts:
        if isinstance(a, dict):
            src = a.get("source") or a.get("path") or ""
            if isinstance(src, str) and src.strip():
                out.append(src.strip())
        elif isinstance(a, str) and a.strip():
            out.append(a.strip())
    return out


async def sb_collect_artifacts_tar(
    sb: modal.Sandbox,
    artifacts: Sequence[Any],
    collect_cmds: List[Dict[str, Any]],
) -> Tuple[bytes, List[str], List[str]]:
    """Run any verifier.collect commands and tar all existing artifact paths from `/`."""
    collect_logs: List[str] = []
    # Many MaxxBench tasks collect via `git diff --binary <BASE_SHA> HEAD`, which ignores
    # uncommitted working-tree edits. Auto-commit any dirty working tree first (--no-verify).
    if any("git diff" in str(c.get("command", "")) for c in collect_cmds):
        commit_cmd = (
            'cd /app && if [ -d .git ]; then '
            'git config --global --add safe.directory /app && '
            'if [ -n "$(git status --porcelain)" ]; then '
            'git add -A && '
            'git -c user.name="agent" -c user.email="agent@local" '
            'commit -q --no-verify -m "agent solution" || true; '
            'fi; fi'
        )
        c_rc, c_out, c_err, _ = await sb_exec_text(sb, commit_cmd, timeout_s=60)
        collect_logs.append(f"auto_commit rc={c_rc} out={c_out[:200]} err={c_err[:200]}")

    for item in collect_cmds:
        cmd = item.get("command", "")
        if not cmd:
            continue
        t_sec = min(180, int(item.get("timeout_sec", 120)))
        rc, out, err, timed_out = await sb_exec_text(sb, cmd, timeout_s=t_sec)
        collect_logs.append(f"collect rc={rc} timeout={timed_out} out={out[:400]} err={err[:400]}")

    # Check which declared artifact paths exist inside the container
    rel_paths = [a.lstrip("/") for a in normalize_artifact_paths(artifacts)]
    if not rel_paths:
        return b"", [], collect_logs

    quoted = " ".join(f'"{p}"' for p in rel_paths)
    check_cmd = f"cd / && for p in {quoted}; do [ -e \"$p\" ] && echo \"$p\"; done"
    _, found_out, _, _ = await sb_exec_text(sb, check_cmd, timeout_s=30)
    existing = [ln.strip() for ln in found_out.splitlines() if ln.strip()]
    if not existing:
        return b"", [], collect_logs

    quoted_existing = " ".join(f'"{p}"' for p in existing)
    proc = await sb.exec.aio(
        "bash",
        "-lc",
        f"cd / && tar -cf - {quoted_existing}",
        text=False,
        timeout=180,
    )
    tar_bytes = await proc.stdout.read.aio()
    await proc.wait.aio()
    return (tar_bytes if isinstance(tar_bytes, bytes) else tar_bytes.encode()), existing, collect_logs


def extract_code_or_patch_from_tar(tar_bytes: bytes, benchmark: str, max_chars: int = 256000) -> str:
    """Build compact human/judge-readable code_or_patch string from collected artifact tar."""
    if not tar_bytes:
        return ""
    try:
        chunks: List[str] = []
        total = 0
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            # For maxxbench, prioritize model.patch verbatim
            members.sort(key=lambda m: (0 if m.name.endswith("model.patch") else 1, m.name))
            for m in members:
                if total >= max_chars:
                    break
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read(max_chars - total + 1024)
                # Detect binary files cleanly
                if b"\x00" in raw[:4096] and not m.name.endswith(".patch"):
                    snippet = f"<<<FILE /{m.name} (binary, {m.size} bytes)>>>\n"
                else:
                    text = raw.decode("utf-8", errors="replace")
                    if m.name.endswith("model.patch") and len(members) == 1:
                        snippet = text
                    else:
                        snippet = f"<<<FILE /{m.name}>>>\n{text}\n"
                if total + len(snippet) > max_chars:
                    snippet = snippet[: max_chars - total] + "\n... [truncated]"
                chunks.append(snippet)
                total += len(snippet)
        return "\n".join(chunks)
    except Exception as exc:
        return f"[artifact extraction error: {exc}]"


# ---------------------------------------------------------------------------
# Visible Check Classifier (Objective, Zero-Leakage)
# ---------------------------------------------------------------------------

_TEST_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:"
    r"pytest|python3?\s+-m\s+(?:pytest|unittest)|go\s+test|"
    r"(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test|vitest|jest|mocha|"
    r"cargo\s+test|make\s+test|\./test\.sh|./run_tests"
    r")\b",
    re.IGNORECASE,
)

_VERIFY_RUN_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:"
    r"python3?\s+|node\s+|bun\s+|go\s+(?:run|build)|cargo\s+(?:check|build|run)|"
    r"npm\s+run\s+(?:build|lint|typecheck|check)|tsc\b|\./\S+|lp_solve\b"
    r")",
    re.IGNORECASE,
)

_READONLY_CMD_RE = re.compile(
    r"^\s*(?:ls|ll|cat|head|tail|sed\s+-n|grep|rg|find|wc|pwd|which|env|git\s+(?:status|diff|log|show)|stat|file|tree|echo)\b"
)


def classify_bash_command(cmd: str) -> str:
    s = (cmd or "").strip()
    if _TEST_CMD_RE.search(s):
        return "test_runner"
    if _READONLY_CMD_RE.match(s) and ">" not in s and ">>" not in s and "tee " not in s:
        return "readonly"
    if _VERIFY_RUN_RE.search(s):
        return "exec_check"
    return "other"


def likely_mutated_via_bash(cmd: str) -> bool:
    s = (cmd or "").strip()
    if _READONLY_CMD_RE.match(s) and ">" not in s and ">>" not in s and "tee " not in s:
        return False
    if _TEST_CMD_RE.search(s) and ">" not in s and "sed -i" not in s:
        return False
    mut_tokens = (">", "tee ", "sed -i", "mv ", "cp ", "rm ", "mkdir ", "touch ", "chmod ", "patch ", "git apply", "git checkout", "git reset", "cat <<")
    return any(tok in s for tok in mut_tokens)


# ---------------------------------------------------------------------------
# Tool Execution Inside Agent Sandbox
# ---------------------------------------------------------------------------

async def execute_tool_call(
    sb: modal.Sandbox,
    name: str,
    args: Dict[str, Any],
    *,
    default_workdir: str = "/app",
) -> Tuple[str, Dict[str, Any]]:
    """Execute one agent tool call inside the Modal sandbox."""
    t0 = time.monotonic()

    if name == "bash":
        cmd = str(args.get("command", ""))
        timeout_s = max(5, min(300, int(args.get("timeout_s") or 120)))
        rc, out, err, timed_out = await sb_exec_text(sb, cmd, timeout_s=timeout_s, workdir=default_workdir)
        dur_ms = (time.monotonic() - t0) * 1000.0
        combined = []
        if out:
            combined.append(f"STDOUT:\n{truncate_middle(out, 10000)}")
        if err:
            combined.append(f"STDERR:\n{truncate_middle(err, 4000)}")
        body = "\n".join(combined) if combined else "(no output)"
        result_text = f"exit_code: {rc}\n{body}"
        meta = {
            "tool": "bash",
            "command": cmd[:1000],
            "exit_code": rc,
            "timed_out": timed_out,
            "duration_ms": round(dur_ms, 1),
            "cmd_kind": classify_bash_command(cmd),
            "mutated": likely_mutated_via_bash(cmd),
            "stdout_tail": out[-1200:] if out else "",
            "stderr_tail": err[-1200:] if err else "",
        }
        return result_text, meta

    if name == "read_file":
        path = str(args.get("path", "")).strip()
        start_line = max(1, int(args.get("start_line") or 1))
        end_line = int(args.get("end_line") or (start_line + 249))
        if end_line < start_line:
            end_line = start_line + 249
        if end_line - start_line > 400:
            end_line = start_line + 400
        b64_path = base64.b64encode(path.encode("utf-8")).decode("ascii")
        script = (
            f'P=$(printf %s "{b64_path}" | base64 -d); '
            f'if [ ! -f "$P" ]; then echo "ERROR: File not found: $P"; exit 1; fi; '
            f'TOTAL=$(wc -l < "$P"); '
            f'echo "FILE: $P (total lines: $TOTAL, showing {start_line}-{end_line})"; '
            f'nl -ba "$P" | sed -n "{start_line},{end_line}p"'
        )
        rc, out, err, timed_out = await sb_exec_text(sb, script, timeout_s=30, workdir=default_workdir)
        dur_ms = (time.monotonic() - t0) * 1000.0
        txt = truncate_middle(out if out else err, 16000)
        return txt, {
            "tool": "read_file",
            "path": path,
            "exit_code": rc,
            "duration_ms": round(dur_ms, 1),
            "mutated": False,
        }

    if name == "write_file":
        path = str(args.get("path", "")).strip()
        content = str(args.get("content", ""))
        b64_path = base64.b64encode(path.encode("utf-8")).decode("ascii")
        raw_bytes = content.encode("utf-8")
        # Pipe raw content via stdin to avoid any argv size limits!
        cmd = (
            f'P=$(printf %s "{b64_path}" | base64 -d); '
            f'mkdir -p "$(dirname "$P")" && cat > "$P" && wc -c "$P"'
        )
        try:
            proc = await sb.exec.aio("bash", "-lc", cmd, workdir=default_workdir, text=False, timeout=60)
            chunk_size = 262144
            for i in range(0, len(raw_bytes), chunk_size):
                proc.stdin.write(raw_bytes[i : i + chunk_size])
                await proc.stdin.drain.aio()
            proc.stdin.write_eof()
            await proc.stdin.drain.aio()
            out_b = await proc.stdout.read.aio()
            err_b = await proc.stderr.read.aio()
            rc = int(await proc.wait.aio())
            out = out_b.decode("utf-8", errors="replace") if isinstance(out_b, bytes) else str(out_b)
            err = err_b.decode("utf-8", errors="replace") if isinstance(err_b, bytes) else str(err_b)
        except Exception as exc:
            rc, out, err = 1, "", str(exc)
        dur_ms = (time.monotonic() - t0) * 1000.0
        res = f"Wrote {len(raw_bytes)} bytes to {path} ({out.strip()})" if rc == 0 else f"ERROR writing {path}: {err}"
        return res, {
            "tool": "write_file",
            "path": path,
            "bytes": len(raw_bytes),
            "exit_code": rc,
            "duration_ms": round(dur_ms, 1),
            "mutated": rc == 0,
        }

    if name == "str_replace":
        path = str(args.get("path", "")).strip()
        old_str = str(args.get("old_str", ""))
        new_str = str(args.get("new_str", ""))
        payload_json = json.dumps({"path": path, "old": old_str, "new": new_str}).encode("utf-8")
        py_code = (
            "import json, sys, pathlib; "
            "d = json.loads(sys.stdin.read()); "
            "p = pathlib.Path(d['path']); "
            "assert p.is_file(), f'File not found: {p}'; "
            "s = p.read_text(encoding='utf-8'); "
            "cnt = s.count(d['old']); "
            "assert cnt == 1, f'Expected exactly 1 occurrence of old_str in {p}, found {cnt}'; "
            "p.write_text(s.replace(d['old'], d['new'], 1), encoding='utf-8'); "
            "print(f'Replaced 1 occurrence in {p}')"
        )
        node_code = (
            "const fs = require('fs'); "
            "const d = JSON.parse(fs.readFileSync(0, 'utf8')); "
            "if (!fs.existsSync(d.path)) { console.error('File not found: ' + d.path); process.exit(1); } "
            "const s = fs.readFileSync(d.path, 'utf8'); "
            "const parts = s.split(d.old); "
            "if (parts.length !== 2) { console.error('Expected exactly 1 occurrence, found ' + (parts.length - 1)); process.exit(1); } "
            "fs.writeFileSync(d.path, parts[0] + d.new + parts[1], 'utf8'); "
            "console.log('Replaced 1 occurrence in ' + d.path);"
        )
        cmd = (
            f"if command -v python3 >/dev/null 2>&1; then python3 -c {json.dumps(py_code)}; "
            f"elif command -v node >/dev/null 2>&1; then node -e {json.dumps(node_code)}; "
            f"else echo 'ERROR: neither python3 nor node available for str_replace; use write_file' >&2; exit 1; fi"
        )
        try:
            proc = await sb.exec.aio("bash", "-lc", cmd, workdir=default_workdir, text=False, timeout=60)
            proc.stdin.write(payload_json)
            proc.stdin.write_eof()
            await proc.stdin.drain.aio()
            out_b = await proc.stdout.read.aio()
            err_b = await proc.stderr.read.aio()
            rc = int(await proc.wait.aio())
            out = out_b.decode("utf-8", errors="replace") if isinstance(out_b, bytes) else str(out_b)
            err = err_b.decode("utf-8", errors="replace") if isinstance(err_b, bytes) else str(err_b)
        except Exception as exc:
            rc, out, err = 1, "", str(exc)
        dur_ms = (time.monotonic() - t0) * 1000.0
        res = out.strip() if rc == 0 else f"ERROR str_replace({path}): {(err or out).strip()}"
        return res, {
            "tool": "str_replace",
            "path": path,
            "exit_code": rc,
            "duration_ms": round(dur_ms, 1),
            "mutated": rc == 0,
        }

    return f"ERROR: Unknown tool '{name}'", {
        "tool": name,
        "exit_code": 1,
        "duration_ms": 0.0,
        "mutated": False,
        "format_error": True,
    }


async def capture_git_diff_snapshot(sb: modal.Sandbox, is_git_repo: bool, artifacts: Sequence[Any]) -> str:
    if is_git_repo:
        rc, out, _, _ = await sb_exec_text(
            sb,
            "git status --short && echo '---DIFF---' && git diff --no-color",
            timeout_s=20,
            workdir="/app",
        )
        return truncate_middle(out, 16000) if rc == 0 else ""
    # Non-git repo: lightweight ls -la snapshot of declared artifacts
    art_paths = normalize_artifact_paths(artifacts)
    if art_paths:
        quoted = " ".join(f'"{a}"' for a in art_paths)
        _, out, _, _ = await sb_exec_text(
            sb,
            f"ls -ld {quoted} 2>/dev/null || true",
            timeout_s=15,
            workdir="/app",
        )
        return out.strip()[:2000]
    return ""


# ---------------------------------------------------------------------------
# Verifier Execution & Hidden Reward Parsing
# ---------------------------------------------------------------------------

def parse_verifier_outputs(
    *,
    reward_json_str: str,
    reward_txt_str: str,
    ctrf_json_str: str,
    test_rc: int,
    test_stdout: str,
    test_stderr: str,
    timed_out: bool,
    artifacts_found: List[str],
) -> Tuple[TestRunResult, Dict[str, Any]]:
    extra_ver: Dict[str, Any] = {
        "test_sh_rc": test_rc,
        "artifacts_found": artifacts_found,
        "reward_json": None,
        "reward_txt": reward_txt_str.strip() if reward_txt_str else "",
    }

    reward_val: Optional[float] = None
    apply_failed = False

    if reward_json_str and reward_json_str.strip():
        try:
            rj = json.loads(reward_json_str)
            extra_ver["reward_json"] = rj
            if isinstance(rj, dict):
                if "reward" in rj:
                    reward_val = float(rj["reward"])
                elif "score" in rj:
                    reward_val = float(rj["score"])
                if rj.get("apply_failed"):
                    apply_failed = True
        except Exception as exc:
            extra_ver["reward_json_parse_error"] = str(exc)

    if reward_val is None and reward_txt_str and reward_txt_str.strip():
        try:
            reward_val = float(reward_txt_str.strip().splitlines()[-1].strip())
        except Exception:
            pass

    per_test: List[bool] = []
    per_test_durations_ms: List[float] = []
    per_test_errors: List[str] = []
    first_fail_detail = ""

    if ctrf_json_str and ctrf_json_str.strip():
        try:
            ctrf = json.loads(ctrf_json_str)
            tests = ctrf.get("results", {}).get("tests", [])
            if isinstance(tests, list) and tests:
                for t in tests:
                    st = str(t.get("status", "")).lower()
                    passed = st == "passed"
                    per_test.append(passed)
                    per_test_durations_ms.append(float(t.get("duration") or 0.0))
                    if not passed:
                        msg = str(t.get("message") or t.get("trace") or t.get("name") or st)[:400]
                        per_test_errors.append(f"{t.get('name', '?')}: {msg}")
                        if not first_fail_detail:
                            first_fail_detail = f"{t.get('name', '?')}: {msg}"
                    else:
                        per_test_errors.append("")
        except Exception as exc:
            extra_ver["ctrf_parse_error"] = str(exc)

    passed_all = bool(reward_val is not None and reward_val >= 0.999)
    if reward_val is not None and reward_val < 0:
        # Sentinel -1 from MaxxBench/Harbor indicates verifier crash
        passed_all = False
        extra_ver["verifier_crash_sentinel"] = reward_val

    if per_test:
        pass_rate = sum(1 for x in per_test if x) / len(per_test)
        # Keep passed_all authoritative from reward_val when available
        if reward_val is None:
            passed_all = all(per_test)
    elif reward_val is not None and reward_val >= 0.0:
        pass_rate = min(1.0, max(0.0, reward_val))
        per_test = [passed_all]
    else:
        pass_rate = 1.0 if passed_all else 0.0
        per_test = [passed_all]

    combined_out = (test_stdout or "") + "\n" + (test_stderr or "")
    low = combined_out.lower()
    if passed_all:
        exec_tag = "ok"
    elif timed_out:
        exec_tag = "timeout"
    elif apply_failed or not artifacts_found:
        exec_tag = "tool_format_error"
    elif "syntaxerror" in low or "indentationerror" in low or "cannot compile" in low or "syntax error" in low:
        exec_tag = "syntax_error"
    elif reward_val is not None and reward_val < 0:
        exec_tag = "runtime_error"
    elif "traceback (most recent call last)" in low or "panic:" in low or "segfault" in low:
        exec_tag = "runtime_error"
    else:
        exec_tag = "wrong_output"

    if not first_fail_detail and not passed_all:
        first_fail_detail = truncate_middle(combined_out.strip(), 1500)

    error_summary = ""
    if not passed_all:
        if apply_failed:
            error_summary = "model.patch failed to apply"
        elif not artifacts_found:
            error_summary = "no required artifacts produced"
        elif timed_out:
            error_summary = "verifier test.sh timed out"
        elif reward_val is not None and reward_val < 0:
            error_summary = f"verifier crash sentinel ({reward_val})"
        elif per_test:
            passed_cnt = sum(1 for x in per_test if x)
            error_summary = f"{passed_cnt}/{len(per_test)} verifier tests passed (reward={reward_val})"
        else:
            error_summary = f"verifier failed (reward={reward_val}, rc={test_rc})"

    return (
        TestRunResult(
            passed_all=passed_all,
            pass_rate=pass_rate,
            per_test=per_test,
            per_test_durations_ms=per_test_durations_ms,
            per_test_errors=per_test_errors,
            exec_tag=exec_tag,
            error_summary=error_summary,
            first_fail_detail=first_fail_detail,
            stdout=truncate_middle(test_stdout or "", 12000),
            stderr=truncate_middle(test_stderr or "", 6000),
            outputs=[],
        ),
        extra_ver,
    )


# ---------------------------------------------------------------------------
# Single Rollout Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class TaskBundle:
    meta: Dict[str, Any]
    task_dir: Path
    instruction: str
    task_toml: Dict[str, Any]
    agent_image: modal.Image
    verifier_image: modal.Image
    verifier_needs_tests_upload: bool
    tests_tar_bytes: bytes = b""
    build_ok: bool = True
    build_error: str = ""


async def build_task_bundle(
    item: Dict[str, Any],
    app: modal.App,
    build_sem: asyncio.Semaphore,
) -> TaskBundle:
    task_dir = Path(item["task_dir"])
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    task_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))

    env_df = task_dir / "environment" / "Dockerfile"
    tests_df = task_dir / "tests" / "Dockerfile"

    agent_image = modal.Image.from_dockerfile(
        env_df,
        context_dir=task_dir / "environment",
        ignore=[],
    )

    tdf_text = tests_df.read_text(encoding="utf-8") if tests_df.is_file() else ""
    uses_base_image_arg = bool(re.search(r"(?m)^\s*ARG\s+BASE_IMAGE\b", tdf_text))
    if item["benchmark"] == "maxxbench" or uses_base_image_arg or not tests_df.is_file():
        verifier_image = agent_image
        verifier_needs_tests_upload = True
        tests_tar_bytes = make_tar_from_local_dir(task_dir / "tests")
    else:
        verifier_image = modal.Image.from_dockerfile(
            tests_df,
            context_dir=task_dir / "tests",
            ignore=[],
        )
        verifier_needs_tests_upload = False
        tests_tar_bytes = b""

    bundle = TaskBundle(
        meta=item,
        task_dir=task_dir,
        instruction=instruction,
        task_toml=task_toml,
        agent_image=agent_image,
        verifier_image=verifier_image,
        verifier_needs_tests_upload=verifier_needs_tests_upload,
        tests_tar_bytes=tests_tar_bytes,
    )

    async with build_sem:
        t0 = time.monotonic()
        try:
            await agent_image.build.aio(app)
            if not verifier_needs_tests_upload:
                await verifier_image.build.aio(app)
            dt = time.monotonic() - t0
            print(f"[BUILD OK] {item['benchmark']}/{item['task_id']} ({dt:.1f}s)", flush=True)
        except Exception as exc:
            dt = time.monotonic() - t0
            bundle.build_ok = False
            bundle.build_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[BUILD FAIL] {item['benchmark']}/{item['task_id']} ({dt:.1f}s): {bundle.build_error[:200]}",
                flush=True,
            )
    return bundle


async def run_single_rollout(
    *,
    bundle: TaskBundle,
    app: modal.App,
    llm_client: RedivoToolClient,
    spend_tracker: ModalSpendTracker,
    model: ModelSpec,
    reasoning_effort: str,
    attempt_idx: int,
    temperature: float,
    max_turns: int,
    agent_timeout_s: int,
    verifier_timeout_s: int,
    sandbox_sem: asyncio.Semaphore,
) -> AttemptRecord:
    item = bundle.meta
    benchmark = item["benchmark"]
    task_id = item["task_id"]
    tier = int(item["tier"])
    # Use cost-efficient CPU/RAM sizing for smaller/faster models so all 450 rollouts stay comfortably under $7
    eff_low = (reasoning_effort or "").lower()
    if model.id == "gpt-6-luna":
        cpu = 1.0
        mem_mb = int(min(4096, max(2048, int(item.get("memory_mb", 4096)))))
    else:
        cpu = float(min(2, max(1, int(item.get("cpus", 2)))))
        mem_mb = int(min(6144, max(2048, int(item.get("memory_mb", 4096)))))
    artifacts = list(bundle.task_toml.get("artifacts") or item.get("artifacts") or [])
    collect_cmds = list(bundle.task_toml.get("verifier", {}).get("collect") or item.get("verifier_collect") or [])
    agent_net_mode = str(bundle.task_toml.get("agent", {}).get("network_mode", "no-network")).lower()
    block_agent_net = agent_net_mode in ("no-network", "none", "disabled", "false")

    # Effort-calibrated timeouts and turn limits so deep-reasoning anchors never get cut off mid-thought
    if eff_low == "xhigh":
        eff_agent_timeout = max(agent_timeout_s, 1200)
        eff_max_turns = max(max_turns, 34)
    elif eff_low == "max":
        eff_agent_timeout = max(agent_timeout_s, 540)
        eff_max_turns = max(max_turns, 30)
    else:
        eff_agent_timeout = min(agent_timeout_s, 360)
        eff_max_turns = max_turns

    rollout_t0 = time.monotonic()
    seed = (abs(hash((benchmark, task_id, model.id, reasoning_effort, attempt_idx))) % 2_000_000) + 1

    if not bundle.build_ok:
        return AttemptRecord(
            task_id=task_id,
            benchmark=benchmark,
            tier=tier,
            model_id=model.id,
            provider=model.provider,
            reasoning_effort=reasoning_effort,
            mode="parallel",
            attempt_idx=attempt_idx,
            turn_idx=0,
            temperature=temperature,
            code_or_patch="",
            raw_response="",
            reasoning_text="",
            usage=UsageStats(latency_s=0.0),
            visible=TestRunResult(passed_all=False, pass_rate=0.0, exec_tag="runtime_error", error_summary="image build failed"),
            hidden=TestRunResult(passed_all=False, pass_rate=0.0, exec_tag="runtime_error", error_summary=bundle.build_error[:300]),
            timestamp=utc_now_iso(),
            prompt_template_id="modal_harbor_v1",
            finish_reason="image_build_failed",
            seed=seed,
            extra={"build_error": bundle.build_error[:1000]},
        )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": bundle.instruction},
    ]
    turn_history: List[Dict[str, Any]] = []
    reasoning_chunks: List[str] = []
    all_raw_assistant_texts: List[str] = []

    tot_prompt = 0
    tot_cached = 0
    tot_cache_write = 0
    tot_completion = 0
    tot_reasoning = 0
    tot_list_cost = 0.0
    tot_llm_latency = 0.0
    last_finish_reason = ""
    last_api_model = model.api_model
    last_request_id = ""
    raw_usages_last: Dict[str, Any] = {}

    tool_format_errors = 0
    last_mutation_turn = -1
    bash_runs: List[Tuple[int, Dict[str, Any]]] = []
    agent_finished_tool_args: Optional[Dict[str, Any]] = None
    agent_stop_reason = "max_turns"

    artifact_tar_bytes = b""
    artifacts_found: List[str] = []
    collect_logs: List[str] = []
    agent_sb_cost = 0.0
    agent_sb_duration = 0.0
    verifier_sb_cost = 0.0
    verifier_sb_duration = 0.0

    # --- PHASE 1: Agent Sandbox ---
    async with sandbox_sem:
        spend_tracker.check_budget()
        agent_sb: Optional[modal.Sandbox] = None
        sb_t0 = time.monotonic()
        try:
            agent_sb = await modal.Sandbox.create.aio(
                "sh",
                "-c",
                "while true; do sleep 3600; done",
                app=app,
                image=bundle.agent_image,
                cpu=cpu,
                memory=mem_mb,
                timeout=eff_agent_timeout + 150,
                block_network=block_agent_net,
            )
            # Detect workdir & git repo status
            _, probe_out, _, _ = await sb_exec_text(
                agent_sb,
                "if [ -d /app ]; then echo WORKDIR=/app; cd /app; else echo WORKDIR=$(pwd); fi; "
                "if [ -d .git ]; then echo IS_GIT=1; else echo IS_GIT=0; fi",
                timeout_s=20,
            )
            workdir = "/app" if "WORKDIR=/app" in probe_out else "/"
            is_git_repo = "IS_GIT=1" in probe_out

            no_tool_nudges = 0
            for turn_idx in range(eff_max_turns):
                elapsed_agent = time.monotonic() - sb_t0
                if elapsed_agent >= eff_agent_timeout - 45:
                    agent_stop_reason = "agent_timeout"
                    break

                try:
                    resp_pack = await llm_client.chat(
                        model=model,
                        messages=messages,
                        reasoning_effort=reasoning_effort,
                        temperature=temperature,
                        tools=AGENT_TOOLS,
                        seed=seed + turn_idx,
                    )
                except Exception as exc:
                    agent_stop_reason = f"llm_error: {str(exc)[:180]}"
                    turn_history.append({"turn_idx": turn_idx, "error": str(exc)[:500]})
                    break

                data = resp_pack["data"]
                turn_lat = float(resp_pack["latency_s"])
                tot_llm_latency += turn_lat
                last_api_model = str(data.get("model") or last_api_model)
                last_request_id = str(data.get("id") or last_request_id)

                tu = _parse_turn_usage(model, data, turn_lat)
                tot_prompt += tu["prompt_tokens"]
                tot_cached += tu["cached_tokens"]
                tot_cache_write += tu["cache_creation_tokens"]
                tot_completion += tu["completion_tokens"]
                tot_reasoning += tu["reasoning_tokens"]
                tot_list_cost += tu["list_cost_usd"]
                raw_usages_last = tu["raw_usage"]

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                last_finish_reason = str(choice.get("finish_reason") or "")
                assistant_content = msg.get("content") or ""
                if not isinstance(assistant_content, str):
                    assistant_content = str(assistant_content)
                reasoning_txt = _extract_reasoning(msg)
                if reasoning_txt:
                    reasoning_chunks.append(f"[turn {turn_idx}]\n{reasoning_txt}")
                if assistant_content.strip():
                    all_raw_assistant_texts.append(f"[turn {turn_idx}]\n{assistant_content.strip()}")

                tool_calls = msg.get("tool_calls") or []

                # Append assistant message to conversation history cleanly
                asst_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_content}
                if tool_calls:
                    asst_msg["tool_calls"] = tool_calls
                messages.append(asst_msg)

                turn_entry: Dict[str, Any] = {
                    "turn_idx": turn_idx,
                    "latency_s": round(turn_lat, 3),
                    "finish_reason": last_finish_reason,
                    "usage": {k: v for k, v in tu.items() if k != "raw_usage"},
                    "assistant_text": assistant_content[:2000],
                    "reasoning_preview": reasoning_txt[:1500] if reasoning_txt else "",
                    "tool_calls": [],
                    "git_diff_snapshot": "",
                }

                if not tool_calls:
                    # If model stopped before running any tool, nudge once; else finish cleanly
                    if turn_idx == 0 and no_tool_nudges == 0:
                        no_tool_nudges += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": "Please use the provided tools (`bash`, `read_file`, `write_file`, `str_replace`) to inspect `/app`, implement the solution, verify it, and call `finish`.",
                            }
                        )
                        turn_history.append(turn_entry)
                        continue
                    agent_stop_reason = "assistant_stop"
                    turn_history.append(turn_entry)
                    break

                turn_mutated = False
                called_finish = False
                for tc in tool_calls:
                    tc_id = str(tc.get("id") or f"call_{turn_idx}_{len(turn_entry['tool_calls'])}")
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict):
                        parsed_args = raw_args
                    elif isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError as exc:
                            tool_format_errors += 1
                            err_msg = f"ERROR: Invalid JSON arguments for tool '{fn_name}': {exc}"
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_msg})
                            turn_entry["tool_calls"].append(
                                {"name": fn_name, "error": err_msg, "format_error": True}
                            )
                            continue
                    else:
                        parsed_args = {}

                    if fn_name == "finish":
                        called_finish = True
                        agent_finished_tool_args = parsed_args
                        agent_stop_reason = "finish_tool"
                        messages.append(
                            {"role": "tool", "tool_call_id": tc_id, "content": "Acknowledged. Finalizing."}
                        )
                        turn_entry["tool_calls"].append(
                            {"name": "finish", "args": parsed_args, "exit_code": 0}
                        )
                        break

                    result_text, meta = await execute_tool_call(
                        agent_sb, fn_name, parsed_args, default_workdir=workdir
                    )
                    if meta.get("format_error"):
                        tool_format_errors += 1
                    if meta.get("mutated"):
                        turn_mutated = True
                        last_mutation_turn = turn_idx
                    if fn_name == "bash":
                        bash_runs.append((turn_idx, meta))

                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_text})
                    turn_entry["tool_calls"].append(
                        {
                            **meta,
                            "output_preview": truncate_middle(result_text, 2500),
                        }
                    )

                if turn_mutated:
                    turn_entry["git_diff_snapshot"] = await capture_git_diff_snapshot(
                        agent_sb, is_git_repo, artifacts
                    )

                # Append a concise pacing hint on the last tool output once past 45% of turn or time budget
                if not called_finish and messages and messages[-1].get("role") == "tool":
                    elapsed_now = time.monotonic() - sb_t0
                    rem_s = max(0, int(eff_agent_timeout - elapsed_now))
                    if (turn_idx + 1) >= (eff_max_turns // 2) or elapsed_now >= (eff_agent_timeout * 0.45):
                        messages[-1]["content"] = (
                            str(messages[-1].get("content") or "")
                            + f"\n[Pacing: turn {turn_idx + 1}/{eff_max_turns}, ~{rem_s}s left — write/finalize your changes, verify tests, and call `finish`.]"
                        )

                turn_history.append(turn_entry)
                if called_finish:
                    break

            # Collect artifacts inside agent sandbox BEFORE terminating it!
            artifact_tar_bytes, artifacts_found, collect_logs = await sb_collect_artifacts_tar(
                agent_sb, artifacts, collect_cmds
            )
        finally:
            if agent_sb is not None:
                try:
                    await asyncio.wait_for(agent_sb.terminate.aio(), timeout=30)
                except Exception:
                    pass
            agent_sb_duration = time.monotonic() - sb_t0
            agent_sb_cost = await spend_tracker.record(
                benchmark=benchmark,
                kind="agent",
                duration_s=agent_sb_duration,
                cpu=cpu,
                memory_mb=mem_mb,
            )

    code_or_patch = extract_code_or_patch_from_tar(artifact_tar_bytes, benchmark)

    # --- Compute objective VISIBLE test result (zero hidden leakage) ---
    post_edit_tests = [
        m for t_i, m in bash_runs if t_i >= last_mutation_turn and m.get("cmd_kind") == "test_runner"
    ]
    post_edit_checks = [
        m
        for t_i, m in bash_runs
        if t_i >= last_mutation_turn and m.get("cmd_kind") in ("test_runner", "exec_check")
    ]
    chosen_checks = post_edit_tests if post_edit_tests else post_edit_checks
    has_nonempty_output = bool(artifacts_found) and bool(code_or_patch.strip())

    if chosen_checks and has_nonempty_output:
        # Use the final few distinct post-edit verification runs (deduped in order, up to last 5)
        recent = chosen_checks[-5:]
        vis_per_test = [int(m.get("exit_code", 1)) == 0 for m in recent]
        vis_durs = [float(m.get("duration_ms", 0.0)) for m in recent]
        vis_errs = [
            "" if int(m.get("exit_code", 1)) == 0 else (m.get("stderr_tail") or m.get("stdout_tail") or "")[:400]
            for m in recent
        ]
        vis_passed_all = all(vis_per_test)
        vis_pass_rate = sum(1 for x in vis_per_test if x) / len(vis_per_test)
        any_timeout = any(bool(m.get("timed_out")) for m in recent)
        vis_exec_tag = "ok" if vis_passed_all else ("timeout" if any_timeout else "wrong_output")
        vis_stdout = "\n---\n".join(m.get("stdout_tail", "") for m in recent)[-6000:]
        vis_stderr = "\n---\n".join(m.get("stderr_tail", "") for m in recent)[-4000:]
        visible_res = TestRunResult(
            passed_all=vis_passed_all,
            pass_rate=vis_pass_rate,
            per_test=vis_per_test,
            per_test_durations_ms=vis_durs,
            per_test_errors=vis_errs,
            exec_tag=vis_exec_tag,
            error_summary="" if vis_passed_all else f"{sum(vis_per_test)}/{len(vis_per_test)} post-edit checks passed",
            first_fail_detail=next((e for e in vis_errs if e), ""),
            stdout=vis_stdout,
            stderr=vis_stderr,
            outputs=[],
        )
    elif not has_nonempty_output:
        visible_res = TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            per_test=[False],
            exec_tag="tool_format_error",
            error_summary="no non-empty artifact or patch produced",
        )
    else:
        visible_res = TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            per_test=[False],
            exec_tag="unverified" if agent_stop_reason != "agent_timeout" else "timeout",
            error_summary=f"no post-edit self-check executed (stop={agent_stop_reason})",
        )

    # --- PHASE 2: Separate Network-Isolated Verifier Sandbox ---
    reward_json_str = ""
    reward_txt_str = ""
    ctrf_json_str = ""
    test_rc = -1
    test_stdout = ""
    test_stderr = ""
    ver_timed_out = False

    async with sandbox_sem:
        spend_tracker.check_budget()
        ver_sb: Optional[modal.Sandbox] = None
        vsb_t0 = time.monotonic()
        try:
            ver_sb = await modal.Sandbox.create.aio(
                "sh",
                "-c",
                "while true; do sleep 3600; done",
                app=app,
                image=bundle.verifier_image,
                cpu=cpu,
                memory=mem_mb,
                timeout=verifier_timeout_s + 120,
                block_network=True,
            )
            await sb_exec_text(ver_sb, "mkdir -p /logs/verifier /logs/artifacts", timeout_s=20)

            if bundle.verifier_needs_tests_upload and bundle.tests_tar_bytes:
                up_rc, up_err = await sb_upload_tar(ver_sb, bundle.tests_tar_bytes, "/tests")
                if up_rc != 0:
                    test_stderr += f"\nFailed uploading /tests: {up_err}"
                await sb_exec_text(ver_sb, "chmod +x /tests/test.sh", timeout_s=15)

            if artifact_tar_bytes:
                art_rc, art_err = await sb_upload_tar(ver_sb, artifact_tar_bytes, "/")
                if art_rc != 0:
                    test_stderr += f"\nFailed uploading artifacts: {art_err}"

            test_rc, test_stdout, v_err, ver_timed_out = await sb_exec_text(
                ver_sb,
                "bash /tests/test.sh",
                timeout_s=verifier_timeout_s,
            )
            if v_err:
                test_stderr = (test_stderr + "\n" + v_err).strip()

            # Read reward artifacts cleanly
            _, reward_json_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/reward.json 2>/dev/null || true", timeout_s=15
            )
            _, reward_txt_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout_s=15
            )
            _, ctrf_json_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/ctrf.json 2>/dev/null || true", timeout_s=20
            )
        finally:
            if ver_sb is not None:
                try:
                    await asyncio.wait_for(ver_sb.terminate.aio(), timeout=30)
                except Exception:
                    pass
            verifier_sb_duration = time.monotonic() - vsb_t0
            verifier_sb_cost = await spend_tracker.record(
                benchmark=benchmark,
                kind="verifier",
                duration_s=verifier_sb_duration,
                cpu=cpu,
                memory_mb=mem_mb,
            )

    hidden_res, extra_ver = parse_verifier_outputs(
        reward_json_str=reward_json_str,
        reward_txt_str=reward_txt_str,
        ctrf_json_str=ctrf_json_str,
        test_rc=test_rc,
        test_stdout=test_stdout,
        test_stderr=test_stderr,
        timed_out=ver_timed_out,
        artifacts_found=artifacts_found,
    )

    total_wall_s = time.monotonic() - rollout_t0
    tot_tokens = tot_prompt + tot_completion
    cache_rate = min(1.0, max(0.0, tot_cached / tot_prompt)) if tot_prompt > 0 else 0.0

    usage = UsageStats(
        prompt_tokens=tot_prompt,
        cached_tokens=tot_cached,
        cache_creation_tokens=tot_cache_write,
        completion_tokens=tot_completion,
        reasoning_tokens=tot_reasoning,
        total_tokens=tot_tokens,
        prefix_cache_hit_rate=cache_rate,
        latency_s=round(total_wall_s, 3),
        list_cost_usd=tot_list_cost,
        actual_spend_usd=0.0,
        provider_reported_cost_usd=0.0,
        active_flops=model.compute_active_flops(tot_prompt, tot_completion),
        raw_usage={
            "num_llm_turns": len(turn_history),
            "llm_latency_s": round(tot_llm_latency, 3),
            "last_turn_raw_usage": raw_usages_last,
        },
    )

    # Compact stored messages so JSONL stays reasonable while preserving complete trace
    compact_messages = []
    for m in messages:
        cm = dict(m)
        if isinstance(cm.get("content"), str) and len(cm["content"]) > 4000:
            cm["content"] = truncate_middle(cm["content"], 4000)
        compact_messages.append(cm)

    record = AttemptRecord(
        task_id=task_id,
        benchmark=benchmark,
        tier=tier,
        model_id=model.id,
        provider=model.provider,
        reasoning_effort=reasoning_effort,
        mode="parallel",
        attempt_idx=attempt_idx,
        turn_idx=0,
        temperature=temperature,
        code_or_patch=code_or_patch,
        raw_response=truncate_middle("\n\n".join(all_raw_assistant_texts), 32000),
        reasoning_text=truncate_middle("\n\n".join(reasoning_chunks), 64000),
        usage=usage,
        visible=visible_res,
        hidden=hidden_res,
        timestamp=utc_now_iso(),
        prompt_template_id="modal_harbor_v1",
        messages=compact_messages,
        finish_reason=last_finish_reason or agent_stop_reason,
        api_model_returned=last_api_model,
        request_id=last_request_id,
        seed=seed,
        turn_history=turn_history,
        extra={
            "agent_stop_reason": agent_stop_reason,
            "num_turns": len(turn_history),
            "tool_format_errors": tool_format_errors,
            "finish_tool_args": agent_finished_tool_args,
            "collect_logs": collect_logs,
            "verifier_meta": extra_ver,
            "modal_telemetry": {
                "cpu": cpu,
                "memory_mb": mem_mb,
                "agent_sandbox_s": round(agent_sb_duration, 2),
                "verifier_sandbox_s": round(verifier_sb_duration, 2),
                "agent_modal_usd": round(agent_sb_cost, 6),
                "verifier_modal_usd": round(verifier_sb_cost, 6),
                "total_modal_usd": round(agent_sb_cost + verifier_sb_cost, 6),
            },
            "task_meta": {
                "language": item.get("language"),
                "category": item.get("category"),
                "domain": item.get("domain"),
            },
        },
    )
    return record


# ---------------------------------------------------------------------------
# Main Runner Entrypoint
# ---------------------------------------------------------------------------

def parse_run_specs(spec_str: str) -> List[Tuple[str, str, int, float]]:
    """Parse specs like 'gpt-6.2-sol:xhigh:1:0.0,gpt-6-luna:none:4:0.7'."""
    out: List[Tuple[str, str, int, float]] = []
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        fields = part.split(":")
        if len(fields) != 4:
            raise ValueError(f"Invalid run spec '{part}'; expected model:effort:n:temp")
        out.append((fields[0], fields[1], int(fields[2]), float(fields[3])))
    return out


def jsonl_path_for(output_dir: Path, benchmark: str, model_id: str, effort: str) -> Path:
    return output_dir / f"{sanitize_filename(benchmark)}__{sanitize_filename(model_id)}__{sanitize_filename(effort)}__parallel.jsonl"


async def async_main(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Optional remapping of task_dir when running inside Modal (/vol/datasets)
    if args.datasets_root:
        ds_root = Path(args.datasets_root)
        for m in manifest:
            bench = m["benchmark"]
            if bench == "maxxbench":
                m["task_dir"] = str(ds_root / "maxxbench" / "tasks" / m["task_id"])
            elif bench == "terminal_bench_3":
                m["task_dir"] = str(ds_root / "terminal_bench_3" / m["rel_path"])
            elif bench == "terminal_bench_science":
                m["task_dir"] = str(ds_root / "terminal_bench_science" / m["rel_path"])

    if args.benchmarks:
        allowed_b = {b.strip() for b in args.benchmarks.split(",") if b.strip()}
        manifest = [m for m in manifest if m["benchmark"] in allowed_b]
    if args.tasks:
        allowed_t = {t.strip() for t in args.tasks.split(",") if t.strip()}
        manifest = [m for m in manifest if m["task_id"] in allowed_t]

    if not manifest:
        print("ERROR: No tasks matched filters.", flush=True)
        return 1

    models = load_models_from_yaml()
    run_specs = parse_run_specs(args.runs)
    for model_id, _, _, _ in run_specs:
        if model_id not in models:
            raise ValueError(f"Unknown model_id {model_id!r} in configs/models.yaml")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load completed attempt keys per output file for seamless resume
    completed_by_file: Dict[Path, set] = {}
    queues_by_spec: List[List[Tuple[Dict[str, Any], str, str, int, float, Path]]] = []

    for model_id, effort, n_attempts, temp in run_specs:
        q: List[Tuple[Dict[str, Any], str, str, int, float, Path]] = []
        for attempt_idx in range(n_attempts):
            for item in manifest:
                out_path = jsonl_path_for(output_dir, item["benchmark"], model_id, effort)
                if out_path not in completed_by_file:
                    completed_by_file[out_path] = load_completed_attempt_keys(out_path)
                done_keys = completed_by_file[out_path]
                key = make_attempt_key(item["task_id"], model_id, effort, "parallel", attempt_idx, 0)
                if key not in done_keys:
                    q.append((item, model_id, effort, attempt_idx, temp, out_path))
        queues_by_spec.append(q)

    # Round-robin interleave across run configs so gpt-6.2-sol and gpt-6-luna run concurrently
    # without saturating a single upstream model queue!
    pending_jobs: List[Tuple[Dict[str, Any], str, str, int, float, Path]] = []
    max_q = max((len(q) for q in queues_by_spec), default=0)
    for idx in range(max_q):
        for q in queues_by_spec:
            if idx < len(q):
                pending_jobs.append(q[idx])

    total_target = sum(n for _, _, n, _ in run_specs) * len(manifest)
    already_done = total_target - len(pending_jobs)
    print(
        f"=== Modal Harbor/Pier Eval ===\n"
        f"Tasks: {len(manifest)} | Run configs: {run_specs}\n"
        f"Total rollouts: {total_target} | Already done: {already_done} | Pending: {len(pending_jobs)}\n"
        f"Concurrency: {args.concurrency} sandboxes, {args.llm_concurrency} LLM, {args.build_concurrency} builds\n"
        f"Max turns: {args.max_turns} | Max Modal spend cap: ${args.max_modal_spend:.2f}\n"
        f"Output dir: {output_dir}",
        flush=True,
    )

    if not pending_jobs:
        print("All requested rollouts are already complete!", flush=True)
        return 0

    spend_tracker = ModalSpendTracker(Path(args.spend_file), max_spend_usd=args.max_modal_spend)
    print(f"Current cumulative estimated Modal spend: ${spend_tracker.total_usd():.4f}", flush=True)
    spend_tracker.check_budget()

    app = await modal.App.lookup.aio(MODAL_APP_NAME, create_if_missing=True)

    # Pre-build Modal images ONCE per unique needed task
    needed_task_keys = {(item["benchmark"], item["task_id"]): item for item, *_ in pending_jobs}
    print(f"Pre-building Modal images for {len(needed_task_keys)} tasks...", flush=True)
    build_sem = asyncio.Semaphore(args.build_concurrency)
    bundles_list = await asyncio.gather(
        *[build_task_bundle(item, app, build_sem) for item in needed_task_keys.values()]
    )
    bundles: Dict[Tuple[str, str], TaskBundle] = {
        (b.meta["benchmark"], b.meta["task_id"]): b for b in bundles_list
    }
    ok_builds = sum(1 for b in bundles.values() if b.build_ok)
    print(f"Image pre-build complete: {ok_builds}/{len(bundles)} succeeded.", flush=True)

    llm_client = RedivoToolClient(concurrency=args.llm_concurrency)
    sandbox_sem = asyncio.Semaphore(args.concurrency)

    completed_cnt = 0
    passed_cnt = 0
    vis_passed_cnt = 0
    total_list_cost = 0.0
    budget_hit = False
    stats_lock = asyncio.Lock()
    t_start = time.monotonic()

    status_path = Path(args.status_file) if args.status_file else None
    orch_t0 = time.monotonic()

    def write_status(phase: str) -> None:
        if not status_path:
            return
        try:
            orch_elapsed = time.monotonic() - orch_t0
            orch_est = ModalSpendTracker.estimate_cost(orch_elapsed, 2.0, 4096)
            payload = {
                "phase": phase,
                "updated_at": utc_now_iso(),
                "completed": completed_cnt,
                "pending_total": len(pending_jobs),
                "already_done": already_done,
                "total_target": total_target,
                "hidden_passed": passed_cnt,
                "visible_passed": vis_passed_cnt,
                "llm_list_cost_usd": round(total_list_cost, 6),
                "modal_sandboxes_usd": round(spend_tracker.total_usd(), 6),
                "modal_orchestrator_est_usd": round(orch_est, 6),
                "modal_total_est_usd": round(spend_tracker.total_usd() + orch_est, 6),
                "max_modal_spend_usd": args.max_modal_spend,
                "budget_hit": budget_hit,
                "ok_builds": ok_builds,
                "total_builds": len(bundles),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(status_path)
        except Exception:
            pass

    write_status("running")

    # Interleave jobs nicely across tasks so no single task's rollouts all stall together
    async def worker(job: Tuple[Dict[str, Any], str, str, int, float, Path]) -> None:
        nonlocal completed_cnt, passed_cnt, vis_passed_cnt, total_list_cost, budget_hit
        item, model_id, effort, attempt_idx, temp, out_path = job
        if budget_hit:
            return
        # Reserve orchestrator runtime against the global Modal budget cap
        orch_est = ModalSpendTracker.estimate_cost(time.monotonic() - orch_t0, 2.0, 4096)
        bundle = bundles[(item["benchmark"], item["task_id"])]
        model = models[model_id]
        ver_timeout = 240 if item["benchmark"] == "maxxbench" else 180
        try:
            spend_tracker.check_budget(reserve_usd=orch_est)
            rec = await run_single_rollout(
                bundle=bundle,
                app=app,
                llm_client=llm_client,
                spend_tracker=spend_tracker,
                model=model,
                reasoning_effort=effort,
                attempt_idx=attempt_idx,
                temperature=temp,
                max_turns=args.max_turns,
                agent_timeout_s=args.agent_timeout,
                verifier_timeout_s=ver_timeout,
                sandbox_sem=sandbox_sem,
            )
            append_jsonl(out_path, rec)
            async with stats_lock:
                completed_cnt += 1
                if rec.hidden.passed_all:
                    passed_cnt += 1
                if rec.visible.passed_all:
                    vis_passed_cnt += 1
                total_list_cost += rec.usage.list_cost_usd
                elapsed = time.monotonic() - t_start
                write_status("running")
                print(
                    f"[{completed_cnt}/{len(pending_jobs)}] "
                    f"{rec.benchmark}/{rec.task_id} | {model_id}@{effort} #{attempt_idx} | "
                    f"turns={rec.extra.get('num_turns', 0)} "
                    f"vis={'PASS' if rec.visible.passed_all else 'FAIL'}({rec.visible.exec_tag}) "
                    f"hid={'PASS' if rec.hidden.passed_all else 'FAIL'}({rec.hidden.exec_tag}) | "
                    f"tok={rec.usage.total_tokens}(cache={rec.usage.cached_tokens},reas={rec.usage.reasoning_tokens}) "
                    f"list=${rec.usage.list_cost_usd:.4f} | "
                    f"modal=${spend_tracker.total_usd()+orch_est:.4f}/${args.max_modal_spend:.2f} | "
                    f"cum_hid={passed_cnt}/{completed_cnt} ({elapsed:.0f}s)",
                    flush=True,
                )
        except ModalBudgetExceeded as exc:
            async with stats_lock:
                if not budget_hit:
                    budget_hit = True
                    write_status("budget_hit")
                    print(f"[HARD STOP] {exc}", flush=True)
        except Exception as exc:
            print(
                f"[ROLLOUT ERROR] {item['benchmark']}/{item['task_id']} {model_id}@{effort} #{attempt_idx}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    try:
        # Launch with bounded outer concurrency so pending coroutines don't pile up
        outer_sem = asyncio.Semaphore(args.concurrency + 4)

        async def bounded_worker(job: Tuple[Dict[str, Any], str, str, int, float, Path]) -> None:
            async with outer_sem:
                await worker(job)

        await asyncio.gather(*[bounded_worker(j) for j in pending_jobs])
    finally:
        await llm_client.aclose()
        # Record final orchestrator sandbox runtime into persistent spend tracker
        await spend_tracker.record(
            benchmark="_orchestrator",
            kind="orchestrator",
            duration_s=time.monotonic() - orch_t0,
            cpu=2.0,
            memory_mb=4096,
        )
        write_status("budget_hit" if budget_hit else "done")

    elapsed_all = time.monotonic() - t_start
    print(
        f"\n=== FINISHED ===\n"
        f"Completed this run: {completed_cnt}/{len(pending_jobs)} | "
        f"Hidden PASS: {passed_cnt}/{completed_cnt} | Visible PASS: {vis_passed_cnt}/{completed_cnt}\n"
        f"LLM list cost (this run): ${total_list_cost:.4f} | "
        f"Cumulative est Modal spend: ${spend_tracker.total_usd():.4f} / ${args.max_modal_spend:.2f}\n"
        f"Elapsed: {elapsed_all:.1f}s | Budget cap hit: {budget_hit}",
        flush=True,
    )
    return 2 if budget_hit else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Modal Harbor/Pier Stage 1 Eval Runner")
    parser.add_argument(
        "--manifest",
        default=str(HARBOR_ROOT / "manifests" / "stage1_docker_50.json"),
        help="Path to task manifest JSON.",
    )
    parser.add_argument("--benchmarks", default="", help="Comma-separated benchmark filter.")
    parser.add_argument("--tasks", default="", help="Comma-separated task_id filter.")
    parser.add_argument(
        "--runs",
        default="gpt-6.2-sol:xhigh:1:0.0,gpt-6-luna:none:4:0.7,gpt-6-luna:max:4:0.7",
        help="Comma-separated model:effort:n:temp specs.",
    )
    parser.add_argument("--concurrency", type=int, default=28, help="Max concurrent Modal sandboxes.")
    parser.add_argument("--llm-concurrency", type=int, default=24, help="Max concurrent Redivo API requests.")
    parser.add_argument("--build-concurrency", type=int, default=12, help="Max concurrent Modal image builds.")
    parser.add_argument("--max-turns", type=int, default=28, help="Max agent turns per rollout.")
    parser.add_argument("--agent-timeout", type=int, default=540, help="Agent wall-clock budget in seconds.")
    parser.add_argument("--max-modal-spend", type=float, default=7.0, help="Hard USD cap for estimated Modal spend.")
    parser.add_argument(
        "--spend-file",
        default=str(DEFAULT_MODAL_SPEND_PATH),
        help="Persistent JSON path for Modal spend tracking.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "runs"),
        help="Output directory for AttemptRecord JSONL files.",
    )
    parser.add_argument(
        "--datasets-root",
        default="",
        help="Optional override root for datasets (e.g. /vol/datasets inside Modal).",
    )
    parser.add_argument(
        "--status-file",
        default="",
        help="Optional JSON status file path updated after every rollout.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
