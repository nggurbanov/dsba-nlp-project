#!/usr/bin/env python3
"""Native Local Docker runner for Stage 1 & Stage 2 benchmarks (MaxxBench, TB3, TB-Science).

Architecture:
  - Runs the multi-turn LLM coding agent locally on this host talking directly to
    Redivo AI (`https://ai.redivo.ru/v1`), OpenRouter (`https://openrouter.ai/api/v1`),
    or OpenCode Go (zero secrets inside containers, full verifier network isolation).
  - Executes all agent tools inside per-rollout local Docker containers built from each
    task's `environment/Dockerfile` (cached locally as `ttc-eval:<benchmark>-<task_id>-agent`).
  - Captures per-turn git diff snapshots, exact token/cache/reasoning/list_cost_usd/active_flops
    telemetry, and objective visible self-test outcomes.
  - Transfers ONLY declared artifacts (or `[[verifier.collect]]` outputs such as
    `/logs/artifacts/model.patch`) into a fresh, network-isolated (`--network none`)
    verifier Docker container to run hidden `/tests/test.sh` (zero leakage).
  - Writes exact `ttc_study.schemas.AttemptRecord` JSONL files into `--output-dir`
    named `<benchmark>__<model_id>__<effort>__parallel.jsonl`, seamlessly resuming over
    existing records synced from Modal or previous Docker runs.
  - ZERO `modal` dependency; supports both `docker` and `sudo -n docker` via `--docker-cmd`.
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
import dataclasses
import io
import json
import os
import random
import re
import shlex
import socket
import subprocess
import sys
import tarfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import httpx
import yaml

# Resolve project root portably (works locally on macOS and on remote Linux servers)
PROJECT_ROOT = Path(
    os.environ.get("TTC_PROJECT_ROOT", str(Path(__file__).resolve().parent.parent))
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ttc_study.io_utils import (  # noqa: E402
    append_jsonl,
    load_completed_attempt_keys,
    make_attempt_key,
    sanitize_filename,
    utc_now_iso,
)
from ttc_study.providers import (  # noqa: E402
    BudgetExceededError,
    DEFAULT_SPEND_TRACKER_PATH,
    SpendTracker,
    resolve_api_key,
)
from ttc_study.schemas import (  # noqa: E402
    AttemptRecord,
    ModelSpec,
    TestRunResult,
    UsageStats,
)

HARBOR_DOCKER_ROOT = Path(__file__).resolve().parent
HARBOR_MODAL_ROOT = PROJECT_ROOT / "harbor_modal"
DEFAULT_MANIFEST_PATH = (
    HARBOR_DOCKER_ROOT / "manifests" / "stage1_docker_50.json"
    if (HARBOR_DOCKER_ROOT / "manifests" / "stage1_docker_50.json").is_file()
    else HARBOR_MODAL_ROOT / "manifests" / "stage1_docker_50.json"
)
DEFAULT_MODELS_YAML = PROJECT_ROOT / "configs" / "models.yaml"

DEFAULT_BASE_URLS: Dict[str, str] = {
    "redivo": "https://ai.redivo.ru/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "opencode_go": "https://opencode.ai/inference/go/openai/v1",
    "local_mlx": "http://127.0.0.1:18090/v1",
    "local_llama": "http://100.82.7.6:18091/v1",
    "modal_vllm": "http://127.0.0.1:8000/v1",
}

RETRYABLE_HTTP_STATUS = {
    408,
    429,
    500,
    502,
    503,
    504,
    520,
    521,
    522,
    523,
    524,
    525,
    526,
    529,
}
FALLBACK_TRIGGER_STATUS = {402, 404, 429, 500, 502, 503, 504}
_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)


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


# ---------------------------------------------------------------------------
# Model Loading, Telemetry Parsing & Multi-Provider LLM Client
# ---------------------------------------------------------------------------


def load_models_from_yaml(path: Optional[Path] = None) -> Dict[str, ModelSpec]:
    target = path or DEFAULT_MODELS_YAML
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    items = raw.get("models", raw) if isinstance(raw, dict) else raw
    valid = {f.name for f in dataclasses.fields(ModelSpec)}
    models: Dict[str, ModelSpec] = {}
    for entry in items:
        spec = ModelSpec(**{k: v for k, v in entry.items() if k in valid})
        models[spec.id] = spec
    if "lfm-3-1.7b" in models:
        lfm_prov = os.environ.get("LFM3_PROVIDER", "").strip()
        lfm_api = os.environ.get("LFM3_API_MODEL", "").strip()
        if lfm_prov:
            models["lfm-3-1.7b"].provider = lfm_prov
        if lfm_api:
            models["lfm-3-1.7b"].api_model = lfm_api
    return models


def resolve_provider_base_url(provider: str) -> str:
    env_map = {
        "redivo": "REDIVO_AI_BASE_URL",
        "openrouter": "OPENROUTER_BASE_URL",
        "opencode_go": "OPENCODE_GO_BASE_URL",
        "local_mlx": "LOCAL_MLX_BASE_URL",
        "local_llama": "LOCAL_LLAMA_BASE_URL",
        "modal_vllm": "MODAL_VLLM_BASE_URL",
    }
    if provider not in DEFAULT_BASE_URLS:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {sorted(DEFAULT_BASE_URLS)}")
    env_name = env_map[provider]
    return os.environ.get(env_name, DEFAULT_BASE_URLS[provider]).rstrip("/")


def resolve_model_endpoint(model: ModelSpec) -> str:
    return f"{resolve_provider_base_url(model.provider)}/chat/completions"


def is_openrouter_paid_model(model: ModelSpec, api_model_used: str, is_fallback: bool = False) -> bool:
    if model.provider != "openrouter":
        return False
    if is_fallback:
        return not api_model_used.endswith(":free")
    if model.actual_paid_openrouter:
        return True
    return not api_model_used.endswith(":free")


def compute_effort_budgets(
    reasoning_effort: str,
    base_agent_timeout_s: int,
    base_max_turns: int,
) -> Tuple[int, int]:
    """Calibrate per-effort wall-clock timeouts (1200s xhigh, 660s max/high, 420s min/none) & turn limits."""
    eff_low = (reasoning_effort or "").strip().lower()
    if eff_low == "xhigh":
        return max(base_agent_timeout_s, 1200), max(base_max_turns, 34)
    if eff_low in ("max", "high"):
        return max(base_agent_timeout_s, 660), max(base_max_turns, 30)
    return min(base_agent_timeout_s, 420) if base_agent_timeout_s > 0 else 420, base_max_turns


def build_chat_payload(
    *,
    model: ModelSpec,
    api_model: str,
    provider_used: str,
    messages: List[Dict[str, Any]],
    reasoning_effort: str,
    temperature: float,
    tools: List[Dict[str, Any]],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Build provider-aware OpenAI-compatible tool-calling chat completions payload."""
    payload: Dict[str, Any] = {
        "model": api_model,
        "messages": messages,
        "temperature": temperature,
        "tools": tools,
        "tool_choice": "auto",
    }
    if seed is not None:
        payload["seed"] = seed

    effort = (reasoning_effort or "").strip()
    if effort and model.effort_style != "none":
        if provider_used in ("local_llama", "modal_vllm"):
            enable_think = effort.lower() not in ("none", "off", "false", "disabled")
            payload["chat_template_kwargs"] = {"enable_thinking": enable_think}
            payload.setdefault("repetition_penalty", 1.08)
            payload.setdefault("top_k", 50)
        elif model.effort_style == "mlx_thinking" or provider_used == "local_mlx":
            enable_think = effort.lower() not in ("none", "off", "false", "disabled")
            payload["enable_thinking"] = enable_think
            payload["reasoning_effort"] = "none" if not enable_think else effort
            payload.setdefault("repetition_penalty", 1.08)
            payload.setdefault("top_k", 50)
        elif model.effort_style == "openrouter_reasoning" and provider_used == "openrouter":
            if effort.lower() == "none":
                payload["reasoning"] = {"enabled": False}
            else:
                payload["reasoning"] = {"effort": effort}
        else:
            payload["reasoning_effort"] = effort

    if provider_used == "openrouter":
        payload["usage"] = {"include": True}

    return payload


def truncate_middle(text: str, max_chars: int = 12000) -> str:
    if not text or len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _as_int(v: Any) -> int:
    if v is None or isinstance(v, bool):
        return 0
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _first_float(*values: Any) -> Optional[float]:
    for v in values:
        if v is not None and not isinstance(v, bool):
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None


def _extract_reasoning_from_details(details: Any) -> str:
    if not isinstance(details, list):
        return ""
    parts: List[str] = []
    for item in details:
        if isinstance(item, str) and item.strip():
            parts.append(item.strip())
        elif isinstance(item, dict):
            for k in ("text", "summary", "content", "thinking"):
                val = item.get(k)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
                    break
    return "\n\n".join(parts)


def _extract_content_and_reasoning(message: Mapping[str, Any]) -> Tuple[str, str]:
    raw_content = message.get("content")
    content_parts: List[str] = []
    inline_reasoning_parts: List[str] = []

    if isinstance(raw_content, str):
        content_parts.append(raw_content)
    elif isinstance(raw_content, list):
        for block in raw_content:
            if isinstance(block, str):
                content_parts.append(block)
            elif isinstance(block, dict):
                btype = str(block.get("type") or "").lower()
                if btype in ("thinking", "reasoning", "reasoning_text", "reasoning.text"):
                    txt = block.get("thinking") or block.get("text") or block.get("content") or ""
                    if isinstance(txt, str) and txt:
                        inline_reasoning_parts.append(txt)
                else:
                    txt = block.get("text") or block.get("content") or ""
                    if isinstance(txt, str) and txt:
                        content_parts.append(txt)
    elif raw_content is not None:
        content_parts.append(str(raw_content))

    content = "".join(content_parts)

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
    rd = _extract_reasoning_from_details(message.get("reasoning_details"))
    if rd and rd not in parts:
        parts.append(rd)
    for ir in inline_reasoning_parts:
        if ir.strip() and ir.strip() not in parts:
            parts.append(ir.strip())

    reasoning_text = "\n\n".join(parts)
    if not reasoning_text and content:
        m = _THINK_BLOCK_RE.match(content)
        if m:
            think_inner, remainder = m.group(1).strip(), m.group(2)
            if think_inner:
                reasoning_text = think_inner
                if remainder.strip():
                    content = remainder

    return content, reasoning_text


def _parse_turn_usage(
    model: ModelSpec,
    data: Dict[str, Any],
    headers: Mapping[str, str],
    latency_s: float,
    provider_used: str,
    is_paid_openrouter_call: bool,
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
        or p_det.get("cached_creation_tokens")
        or raw_u.get("cache_creation_tokens")
    )
    if prompt_tokens < cached_tokens:
        prompt_tokens = prompt_tokens + cached_tokens + cache_creation_tokens

    completion_tokens = _as_int(raw_u.get("completion_tokens") or raw_u.get("output_tokens"))
    reasoning_tokens = _as_int(
        c_det.get("reasoning_tokens") or raw_u.get("reasoning_tokens")
    )

    # Check opencode nested token telemetry when routed via Redivo opencode-go/*
    if isinstance(raw_u.get("opencode"), dict):
        oc_tok = raw_u["opencode"].get("tokens")
        if isinstance(oc_tok, dict):
            if reasoning_tokens == 0:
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
    provider_reported_cost = _first_float(
        raw_u.get("cost"),
        raw_u.get("total_cost"),
        data.get("cost"),
        headers.get("x-openrouter-cost"),
    )

    if provider_used == "openrouter":
        if is_paid_openrouter_call:
            actual_spend_usd = (
                provider_reported_cost
                if (provider_reported_cost is not None and provider_reported_cost >= 0.0)
                else list_cost_usd
            )
        else:
            actual_spend_usd = (
                provider_reported_cost
                if (provider_reported_cost is not None and provider_reported_cost > 0.0)
                else 0.0
            )
    else:
        actual_spend_usd = 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "latency_s": latency_s,
        "list_cost_usd": list_cost_usd,
        "actual_spend_usd": actual_spend_usd,
        "provider_reported_cost_usd": provider_reported_cost,
        "raw_usage": raw_u,
    }


class MultiProviderToolClient:
    """Async OpenAI-compatible multi-provider client (Redivo AI, OpenRouter, OpenCode Go)."""

    def __init__(
        self,
        *,
        llm_concurrency: int = 24,
        openrouter_concurrency: int = 6,
        timeout_s: float = 420.0,
        stream_redivo: bool = False,
        no_paid_fallback: bool = False,
        max_openrouter_spend_usd: Optional[float] = 10.0,
        spend_tracker_path: Path = DEFAULT_SPEND_TRACKER_PATH,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.stream_redivo = bool(stream_redivo)
        self.no_paid_fallback = bool(no_paid_fallback)
        self.max_openrouter_spend_usd = max_openrouter_spend_usd
        self.spend_tracker = SpendTracker(spend_tracker_path)
        self._api_keys: Dict[str, str] = {}
        self._sems: Dict[str, asyncio.Semaphore] = {
            "redivo": asyncio.Semaphore(max(1, llm_concurrency)),
            "openrouter": asyncio.Semaphore(max(1, openrouter_concurrency)),
            "opencode_go": asyncio.Semaphore(max(1, min(llm_concurrency, 8))),
            "local_mlx": asyncio.Semaphore(max(1, min(llm_concurrency, 8))),
            "local_llama": asyncio.Semaphore(max(1, min(llm_concurrency, 8))),
            "modal_vllm": asyncio.Semaphore(max(1, llm_concurrency)),
        }
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=30.0, read=self.timeout_s, write=60.0, pool=60.0),
            limits=httpx.Limits(max_connections=120, max_keepalive_connections=32),
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        await self.client.aclose()

    def _get_api_key(self, provider: str) -> str:
        cached = self._api_keys.get(provider)
        if cached:
            return cached
        key = resolve_api_key(provider)
        if not key:
            env_hint = {
                "redivo": "REDIVO_AI_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
                "opencode_go": "OPENCODE_GO_API_KEY",
            }.get(provider, provider.upper())
            raise RuntimeError(
                f"No API key configured for provider {provider!r} "
                f"(checked {env_hint}, .env, and ~/.local/share/opencode/auth.json)."
            )
        self._api_keys[provider] = key
        return key

    def verify_credentials_for(self, models: Sequence[ModelSpec]) -> None:
        """Fail fast before building images if any required provider credential is missing."""
        seen: Set[str] = set()
        for m in models:
            if m.provider not in seen:
                self._get_api_key(m.provider)
                seen.add(m.provider)

    def _build_headers(self, provider: str) -> Dict[str, str]:
        api_key = self._get_api_key(provider)
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "ttc-coding-study-docker/1.0",
        }
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/ttc-coding-study"
            headers["X-Title"] = "ttc-coding-study"
        return headers

    async def _post_stream_sse(
        self,
        *,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        provider_used: str,
        api_model: str,
    ) -> Tuple[int, Dict[str, str], str, Optional[Dict[str, Any]], float]:
        """SSE streaming POST with 720s wall cap, 120s stall guard, and indexed delta.tool_calls merge."""
        req_payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.monotonic()
        async with self.client.stream("POST", url, headers=headers, json=req_payload) as resp:
            status = resp.status_code
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            if status != 200:
                raw_b = await resp.aread()
                return status, resp_headers, raw_b.decode("utf-8", errors="replace"), None, time.monotonic() - t0

            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            tool_calls_acc: Dict[int, Dict[str, Any]] = {}
            req_id = ""
            ret_model = ""
            finish_reason = ""
            last_usage: Optional[Dict[str, Any]] = None
            sse_error: Optional[Any] = None

            wall_cap_s = 720.0
            wall_deadline = t0 + wall_cap_s
            saw_data = False
            last_data_ts = t0
            aiter = resp.aiter_lines().__aiter__()
            while True:
                now = time.monotonic()
                rem_wall = wall_deadline - now
                if rem_wall <= 0:
                    raise httpx.ReadTimeout(
                        f"SSE overall wall-clock timeout ({wall_cap_s:.0f}s) on {provider_used}/{api_model}"
                    )
                if saw_data:
                    rem_idle = (last_data_ts + 120.0) - now
                    if rem_idle <= 0:
                        raise httpx.ReadTimeout(
                            f"SSE mid-stream stall (>120s) on {provider_used}/{api_model}"
                        )
                    step_timeout = min(rem_wall, rem_idle)
                else:
                    step_timeout = min(rem_wall, self.timeout_s)
                try:
                    line = await asyncio.wait_for(aiter.__anext__(), timeout=max(0.5, step_timeout))
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as te:
                    raise httpx.ReadTimeout(
                        f"SSE stream timed out after {time.monotonic() - t0:.1f}s on {provider_used}/{api_model}"
                    ) from te

                s = line.strip()
                if not s or s.startswith(":"):
                    continue
                if not s.startswith("data:"):
                    continue
                saw_data = True
                last_data_ts = time.monotonic()
                payload_str = s[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_str)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error") and not chunk.get("choices"):
                    sse_error = chunk["error"]
                    continue
                if chunk.get("id") and not req_id:
                    req_id = str(chunk["id"])
                if chunk.get("model") and not ret_model:
                    ret_model = str(chunk["model"])
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    last_usage = chunk["usage"]

                ch_list = chunk.get("choices")
                if isinstance(ch_list, list) and ch_list and isinstance(ch_list[0], dict):
                    ch0 = ch_list[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") if isinstance(ch0.get("delta"), dict) else {}
                    c_tok = delta.get("content")
                    if isinstance(c_tok, str) and c_tok:
                        content_parts.append(c_tok)
                    r_tok = (
                        delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or delta.get("thought")
                    )
                    if isinstance(r_tok, str) and r_tok:
                        reasoning_parts.append(r_tok)
                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list):
                        for tc_d in tc_deltas:
                            if not isinstance(tc_d, dict):
                                continue
                            idx = _as_int(tc_d.get("index"))
                            entry = tool_calls_acc.setdefault(
                                idx,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc_d.get("id"):
                                entry["id"] = str(tc_d["id"])
                            if tc_d.get("type"):
                                entry["type"] = str(tc_d["type"])
                            fn_d = tc_d.get("function")
                            if isinstance(fn_d, dict):
                                if isinstance(fn_d.get("name"), str) and fn_d["name"]:
                                    entry["function"]["name"] += fn_d["name"]
                                if isinstance(fn_d.get("arguments"), str) and fn_d["arguments"]:
                                    entry["function"]["arguments"] += fn_d["arguments"]

            latency_s = time.monotonic() - t0
            if sse_error is not None and not content_parts and not reasoning_parts and not tool_calls_acc:
                return 200, resp_headers, "", {"error": sse_error}, latency_s

            msg_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts),
            }
            if reasoning_parts:
                msg_obj["reasoning_content"] = "".join(reasoning_parts)
            if tool_calls_acc:
                msg_obj["tool_calls"] = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
            data: Dict[str, Any] = {
                "id": req_id,
                "object": "chat.completion",
                "model": ret_model or api_model,
                "choices": [
                    {
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                    }
                ],
            }
            if last_usage is not None:
                data["usage"] = last_usage
            return 200, resp_headers, "", data, latency_s

    async def _send_with_retries(
        self,
        *,
        model: ModelSpec,
        provider_used: str,
        api_model: str,
        is_fallback: bool,
        messages: List[Dict[str, Any]],
        reasoning_effort: str,
        temperature: float,
        tools: List[Dict[str, Any]],
        seed: Optional[int],
        max_retries: int,
    ) -> Dict[str, Any]:
        is_paid_or = is_openrouter_paid_model(model, api_model, is_fallback=is_fallback)
        url = f"{resolve_provider_base_url(provider_used)}/chat/completions"
        payload = build_chat_payload(
            model=model,
            api_model=api_model,
            provider_used=provider_used,
            messages=messages,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            tools=tools,
            seed=seed,
        )
        headers = self._build_headers(provider_used)
        sem = self._sems.get(provider_used) or self._sems["redivo"]
        use_stream = (provider_used == "redivo" and self.stream_redivo) or (
            provider_used in ("local_mlx", "local_llama", "modal_vllm")
        )

        last_err: Optional[Exception] = None
        last_status: Optional[int] = None

        for attempt in range(max_retries + 1):
            retry_delay: Optional[float] = None
            try:
                async with sem:
                    if is_paid_or:
                        await self.spend_tracker.check_openrouter_budget(
                            self.max_openrouter_spend_usd,
                            model_id=model.id,
                            api_model=api_model,
                        )
                    if use_stream:
                        status, resp_headers, resp_text, data, latency_s = await self._post_stream_sse(
                            url=url,
                            headers=headers,
                            payload=payload,
                            provider_used=provider_used,
                            api_model=api_model,
                        )
                    else:
                        t0 = time.monotonic()
                        resp = await self.client.post(url, headers=headers, json=payload)
                        latency_s = time.monotonic() - t0
                        status = resp.status_code
                        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                        resp_text = resp.text
                        data = None

                last_status = status
                if status == 200:
                    if not use_stream:
                        data = json.loads(resp_text)
                    if not isinstance(data, dict):
                        raise json.JSONDecodeError("Expected JSON object", resp_text[:200], 0)
                    if "error" in data and not data.get("choices"):
                        err_obj = data["error"]
                        err_code = _as_int(err_obj.get("code")) if isinstance(err_obj, dict) else 0
                        last_status = err_code or status
                        last_err = RuntimeError(f"API error payload ({provider_used}/{api_model}): {str(err_obj)[:300]}")
                        if err_code in RETRYABLE_HTTP_STATUS and attempt < max_retries:
                            retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                        else:
                            raise _LLMRequestError(str(last_err), status_code=last_status)
                    elif not isinstance(data.get("choices"), list) or not data["choices"]:
                        last_err = RuntimeError(f"Empty choices from {provider_used}/{api_model}: {str(data)[:300]}")
                        if attempt < max_retries:
                            retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                        else:
                            raise _LLMRequestError(str(last_err), status_code=status)
                    else:
                        return {
                            "data": data,
                            "headers": resp_headers,
                            "latency_s": latency_s,
                            "retries": attempt,
                            "provider_used": provider_used,
                            "api_model_requested": api_model,
                            "is_paid_openrouter_call": is_paid_or,
                            "used_fallback_model": is_fallback,
                        }
                elif (
                    status in RETRYABLE_HTTP_STATUS
                    or (status == 402 and "in_flight_budget_exhausted" in resp_text)
                ) and attempt < max_retries:
                    if status == 402 and "in_flight_budget_exhausted" in resp_text:
                        retry_delay = min(20.0, 4.0 * (attempt + 1) + random.uniform(0.5, 3.0))
                    else:
                        ra = resp_headers.get("retry-after")
                        if ra:
                            try:
                                retry_delay = min(60.0, max(1.0, float(ra)))
                            except ValueError:
                                retry_delay = None
                        if retry_delay is None:
                            retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                    last_err = RuntimeError(f"HTTP {status} ({provider_used}/{api_model}): {resp_text[:250]}")
                else:
                    raise _LLMRequestError(
                        f"HTTP {status} ({provider_used}/{api_model}): {resp_text[:400]}",
                        status_code=status,
                    )
            except BudgetExceededError:
                raise
            except _LLMRequestError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < max_retries:
                    retry_delay = min(60.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.5))
                else:
                    raise _LLMRequestError(
                        f"LLM transport error ({provider_used}/{api_model}) after retries: {exc}",
                        status_code=last_status,
                    ) from exc

            if retry_delay is not None:
                await asyncio.sleep(retry_delay)

        raise _LLMRequestError(f"LLM request failed: {last_err}", status_code=last_status)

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
        try:
            return await self._send_with_retries(
                model=model,
                provider_used=model.provider,
                api_model=model.api_model,
                is_fallback=False,
                messages=messages,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                tools=tools,
                seed=seed,
                max_retries=max_retries,
            )
        except BudgetExceededError:
            raise
        except _LLMRequestError as primary_exc:
            if model.fallback_api_model and (
                primary_exc.status_code is None or primary_exc.status_code in FALLBACK_TRIGGER_STATUS
            ):
                fallback_is_paid = is_openrouter_paid_model(
                    model, model.fallback_api_model, is_fallback=True
                )
                if fallback_is_paid and self.no_paid_fallback:
                    raise RuntimeError(
                        f"Primary model {model.id} ({model.api_model}) failed ({primary_exc}) "
                        f"and paid fallback ({model.fallback_api_model}) is blocked by --no-paid-fallback"
                    ) from primary_exc
                return await self._send_with_retries(
                    model=model,
                    provider_used=model.provider,
                    api_model=model.fallback_api_model,
                    is_fallback=True,
                    messages=messages,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    tools=tools,
                    seed=seed,
                    max_retries=max_retries,
                )
            raise RuntimeError(str(primary_exc)) from primary_exc


class _LLMRequestError(RuntimeError):
    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Local Docker Sandbox Utilities
# ---------------------------------------------------------------------------


@dataclass
class DockerSandbox:
    cid: str
    docker_cmd: List[str]
    has_bash: bool = True
    role: str = "agent"
    image_tag: str = ""


def docker_image_tag(benchmark: str, task_id: str, role: str) -> str:
    raw = f"{benchmark}-{task_id}-{role}"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip(".-")[:128]
    return f"ttc-eval:{cleaned}"


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:
        pass


async def docker_image_exists(docker_cmd: Sequence[str], image_tag: str) -> bool:
    cmd = [*docker_cmd, "image", "inspect", image_tag]
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        rc = await asyncio.wait_for(proc.wait(), timeout=30)
        return rc == 0
    except Exception:
        if proc is not None:
            await _terminate_process(proc)
        return False


async def docker_build_image(
    docker_cmd: Sequence[str],
    image_tag: str,
    dockerfile: Path,
    context_dir: Path,
    *,
    labels: Optional[Dict[str, str]] = None,
    timeout_s: int = 1800,
) -> Tuple[bool, str]:
    cmd: List[str] = [*docker_cmd, "build", "-t", image_tag, "-f", str(dockerfile)]
    for k, v in (labels or {}).items():
        cmd.extend(["--label", f"{k}={v}"])
    cmd.append(str(context_dir))

    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        rc = int(proc.returncode if proc.returncode is not None else 1)
        out_txt = (out_b or b"").decode("utf-8", errors="replace")
        if rc == 0:
            return True, ""
        return False, f"docker build failed (rc={rc}): {out_txt[-1500:]}"
    except asyncio.TimeoutError:
        if proc is not None:
            await _terminate_process(proc)
        return False, f"docker build timed out after {timeout_s}s"
    except Exception as exc:
        if proc is not None:
            await _terminate_process(proc)
        return False, f"docker build exception: {type(exc).__name__}: {exc}"


async def docker_run_container(
    docker_cmd: Sequence[str],
    image_tag: str,
    *,
    cpu: float,
    mem_mb: int,
    block_network: bool,
    labels: Dict[str, str],
    role: str,
    active_containers: Set[str],
) -> DockerSandbox:
    cmd: List[str] = [
        *docker_cmd,
        "run",
        "-d",
        "--init",
        "--memory",
        f"{mem_mb}m",
        "--cpus",
        f"{cpu:g}",
    ]
    for k, v in labels.items():
        cmd.extend(["--label", f"{k}={v}"])
    if block_network:
        cmd.extend(["--network", "none"])
    cmd.extend(["--entrypoint", "/bin/sh", image_tag, "-c", "sleep 86400"])

    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=60)
        rc = int(proc.returncode if proc.returncode is not None else 1)
        out_s = (out_b or b"").decode("utf-8", errors="replace").strip()
        err_s = (err_b or b"").decode("utf-8", errors="replace").strip()
        if rc != 0 or not out_s:
            raise RuntimeError(f"docker run failed (rc={rc}) for {image_tag}: {err_s or out_s}")
        cid = out_s.splitlines()[-1].strip()
        active_containers.add(cid)
    except Exception:
        if proc is not None:
            await _terminate_process(proc)
        raise

    sb = DockerSandbox(
        cid=cid,
        docker_cmd=list(docker_cmd),
        has_bash=True,
        role=role,
        image_tag=image_tag,
    )
    # Probe /bin/bash availability once per container via /bin/sh
    b_rc, b_out, _, _ = await sb_exec_bytes(
        sb,
        "[ -x /bin/bash ] && echo 1 || echo 0",
        stdin_bytes=None,
        timeout_s=15,
        prefer_bash=False,
    )
    sb.has_bash = b_rc == 0 and b_out.decode("utf-8", errors="replace").strip() == "1"
    return sb


async def docker_rm_container(
    docker_cmd: Sequence[str],
    cid: str,
    active_containers: Set[str],
) -> None:
    if not cid:
        return
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            "rm",
            "-f",
            cid,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=30)
    except Exception:
        if proc is not None:
            await _terminate_process(proc)
    finally:
        active_containers.discard(cid)


async def cleanup_orphan_containers(
    docker_cmd: Sequence[str],
    job_id_filter: Optional[str] = None,
) -> int:
    """Remove stale containers labeled ttc_eval=1 (optionally scoped to ttc_job=<id>).

    NEVER touches non-`ttc_eval` containers (e.g., E2B, Hindsight, Dokploy).
    """
    ps_cmd: List[str] = [*docker_cmd, "ps", "-aq", "--filter", "label=ttc_eval=1"]
    if job_id_filter:
        ps_cmd.extend(["--filter", f"label=ttc_job={job_id_filter}"])
    proc = await asyncio.create_subprocess_exec(
        *ps_cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=30)
    if proc.returncode != 0:
        err_s = (err_b or b"").decode("utf-8", errors="replace").strip()
        print(f"[CLEANUP WARN] docker ps failed: {err_s[:300]}", flush=True)
        return 0
    cids = [ln.strip() for ln in (out_b or b"").decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if not cids:
        return 0
    rm_proc = await asyncio.create_subprocess_exec(
        *docker_cmd,
        "rm",
        "-f",
        *cids,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, rm_err = await asyncio.wait_for(rm_proc.communicate(), timeout=60)
    scope = f"ttc_eval=1,ttc_job={job_id_filter}" if job_id_filter else "ttc_eval=1"
    if rm_proc.returncode == 0:
        print(f"[CLEANUP] Removed {len(cids)} orphaned container(s) matching {scope}.", flush=True)
    else:
        print(
            f"[CLEANUP WARN] docker rm -f returned {rm_proc.returncode} for {scope}: "
            f"{(rm_err or b'').decode('utf-8', errors='replace')[:300]}",
            flush=True,
        )
    return len(cids)


async def sb_exec_bytes(
    sb: DockerSandbox,
    cmd: str,
    *,
    stdin_bytes: Optional[bytes] = None,
    timeout_s: int = 120,
    workdir: Optional[str] = None,
    prefer_bash: bool = True,
) -> Tuple[int, bytes, bytes, bool]:
    """Run command inside Docker container via `docker exec -i`; returns (rc, stdout, stderr, timed_out)."""
    shell_args = ["/bin/bash", "-lc", cmd] if (prefer_bash and sb.has_bash) else ["/bin/sh", "-c", cmd]
    exec_cmd: List[str] = [*sb.docker_cmd, "exec", "-i"]
    if workdir:
        exec_cmd.extend(["-w", workdir])
    exec_cmd.append(sb.cid)
    exec_cmd.extend(shell_args)

    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *exec_cmd,
            stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out_b, err_b = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout_s,
        )
        rc = int(proc.returncode if proc.returncode is not None else 1)
        if (
            prefer_bash
            and sb.has_bash
            and rc in (126, 127)
            and b"bash" in (err_b or b"").lower()
            and (
                b"not found" in (err_b or b"").lower()
                or b"no such file" in (err_b or b"").lower()
            )
        ):
            sb.has_bash = False
            return await sb_exec_bytes(
                sb,
                cmd,
                stdin_bytes=stdin_bytes,
                timeout_s=timeout_s,
                workdir=workdir,
                prefer_bash=False,
            )
        return rc, out_b or b"", err_b or b"", False
    except asyncio.TimeoutError:
        if proc is not None:
            await _terminate_process(proc)
        return 124, b"", f"Command timed out after {timeout_s}s".encode("utf-8"), True
    except Exception as exc:
        if proc is not None:
            await _terminate_process(proc)
        return 1, b"", f"Sandbox exec error: {exc}".encode("utf-8"), False


async def sb_exec_text(
    sb: DockerSandbox,
    cmd: str,
    *,
    timeout_s: int = 120,
    workdir: Optional[str] = None,
    prefer_bash: bool = True,
) -> Tuple[int, str, str, bool]:
    """Run bash command in Docker container with stdin=DEVNULL (immediate EOF); returns (rc, stdout, stderr, timed_out)."""
    rc, out_b, err_b, timed_out = await sb_exec_bytes(
        sb,
        cmd,
        stdin_bytes=None,
        timeout_s=timeout_s,
        workdir=workdir,
        prefer_bash=prefer_bash,
    )
    return (
        rc,
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
        timed_out,
    )


async def sb_upload_tar(sb: DockerSandbox, tar_bytes: bytes, dest_dir: str) -> Tuple[int, str]:
    """Upload tar archive bytes into dest_dir inside container via `docker exec -i ... tar -xf - -C <dest>`."""
    quoted_dest = shlex.quote(dest_dir)
    rc, _, err_b, timed_out = await sb_exec_bytes(
        sb,
        f"mkdir -p {quoted_dest} && tar -xf - -C {quoted_dest}",
        stdin_bytes=tar_bytes,
        timeout_s=180,
        prefer_bash=False,
    )
    err = err_b.decode("utf-8", errors="replace")
    if timed_out:
        err = f"tar upload timed out: {err}"
    return rc, err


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
    sb: DockerSandbox,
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

    rel_paths = [a.lstrip("/") for a in normalize_artifact_paths(artifacts)]
    if not rel_paths:
        return b"", [], collect_logs

    quoted = " ".join(shlex.quote(p) for p in rel_paths)
    check_cmd = f'cd / && for p in {quoted}; do [ -e "$p" ] && echo "$p"; done'
    _, found_out, _, _ = await sb_exec_text(sb, check_cmd, timeout_s=30, prefer_bash=False)
    existing = [ln.strip() for ln in found_out.splitlines() if ln.strip()]
    if not existing:
        return b"", [], collect_logs

    # Use /bin/sh -c (prefer_bash=False) so login profile noise can never corrupt binary tar stdout
    quoted_existing = " ".join(shlex.quote(p) for p in existing)
    rc, tar_bytes, tar_err, timed_out = await sb_exec_bytes(
        sb,
        f"cd / && tar -cf - {quoted_existing}",
        stdin_bytes=None,
        timeout_s=180,
        prefer_bash=False,
    )
    if rc != 0 or timed_out:
        collect_logs.append(
            f"tar_collect rc={rc} timeout={timed_out} err={tar_err.decode('utf-8', errors='replace')[:300]}"
        )
    return tar_bytes, existing, collect_logs


def extract_code_or_patch_from_tar(tar_bytes: bytes, benchmark: str, max_chars: int = 256000) -> str:
    """Build compact human/judge-readable code_or_patch string from collected artifact tar."""
    if not tar_bytes:
        return ""
    try:
        chunks: List[str] = []
        total = 0
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            members.sort(key=lambda m: (0 if m.name.endswith("model.patch") else 1, m.name))
            for m in members:
                if total >= max_chars:
                    break
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                raw = fobj.read(max_chars - total + 1024)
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
    mut_tokens = (
        ">",
        "tee ",
        "sed -i",
        "mv ",
        "cp ",
        "rm ",
        "mkdir ",
        "touch ",
        "chmod ",
        "patch ",
        "git apply",
        "git checkout",
        "git reset",
        "cat <<",
    )
    return any(tok in s for tok in mut_tokens)


# ---------------------------------------------------------------------------
# Tool Execution Inside Agent Container
# ---------------------------------------------------------------------------


async def execute_tool_call(
    sb: DockerSandbox,
    name: str,
    args: Dict[str, Any],
    *,
    default_workdir: str = "/app",
) -> Tuple[str, Dict[str, Any]]:
    """Execute one agent tool call inside the local Docker container."""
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
        rc, out, err, _ = await sb_exec_text(sb, script, timeout_s=30, workdir=default_workdir)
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
        cmd = (
            f'P=$(printf %s "{b64_path}" | base64 -d); '
            f'mkdir -p "$(dirname "$P")" && cat > "$P" && wc -c "$P"'
        )
        rc, out_b, err_b, _ = await sb_exec_bytes(
            sb,
            cmd,
            stdin_bytes=raw_bytes,
            timeout_s=60,
            workdir=default_workdir,
            prefer_bash=True,
        )
        out = out_b.decode("utf-8", errors="replace")
        err = err_b.decode("utf-8", errors="replace")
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
            f"if command -v python3 >/dev/null 2>&1; then python3 -c {shlex.quote(py_code)}; "
            f"elif command -v node >/dev/null 2>&1; then node -e {shlex.quote(node_code)}; "
            f"else echo 'ERROR: neither python3 nor node available for str_replace; use write_file' >&2; exit 1; fi"
        )
        rc, out_b, err_b, _ = await sb_exec_bytes(
            sb,
            cmd,
            stdin_bytes=payload_json,
            timeout_s=60,
            workdir=default_workdir,
            prefer_bash=True,
        )
        out = out_b.decode("utf-8", errors="replace")
        err = err_b.decode("utf-8", errors="replace")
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


async def capture_git_diff_snapshot(sb: DockerSandbox, is_git_repo: bool, artifacts: Sequence[Any]) -> str:
    if is_git_repo:
        rc, out, _, _ = await sb_exec_text(
            sb,
            "git status --short && echo '---DIFF---' && git diff --no-color",
            timeout_s=20,
            workdir="/app",
        )
        return truncate_middle(out, 16000) if rc == 0 else ""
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
        passed_all = False
        extra_ver["verifier_crash_sentinel"] = reward_val

    if per_test:
        pass_rate = sum(1 for x in per_test if x) / len(per_test)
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
# Task Image Building & Single Rollout Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class TaskBundle:
    meta: Dict[str, Any]
    task_dir: Path
    instruction: str
    task_toml: Dict[str, Any]
    agent_image_tag: str
    verifier_image_tag: str
    verifier_needs_tests_upload: bool
    tests_tar_bytes: bytes = b""
    build_ok: bool = True
    build_error: str = ""


async def build_task_bundle(
    item: Dict[str, Any],
    *,
    docker_cmd: Sequence[str],
    build_sem: asyncio.Semaphore,
    rebuild: bool = False,
    build_timeout_s: int = 1800,
) -> TaskBundle:
    task_dir = Path(item["task_dir"])
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    task_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))

    env_df = task_dir / "environment" / "Dockerfile"
    tests_df = task_dir / "tests" / "Dockerfile"

    agent_tag = docker_image_tag(item["benchmark"], item["task_id"], "agent")
    tdf_text = tests_df.read_text(encoding="utf-8") if tests_df.is_file() else ""
    uses_base_image_arg = bool(re.search(r"(?m)^\s*ARG\s+BASE_IMAGE\b", tdf_text))

    if item["benchmark"] == "maxxbench" or uses_base_image_arg or not tests_df.is_file():
        verifier_tag = agent_tag
        verifier_needs_tests_upload = True
        tests_tar_bytes = make_tar_from_local_dir(task_dir / "tests")
    else:
        verifier_tag = docker_image_tag(item["benchmark"], item["task_id"], "verifier")
        verifier_needs_tests_upload = False
        tests_tar_bytes = b""

    bundle = TaskBundle(
        meta=item,
        task_dir=task_dir,
        instruction=instruction,
        task_toml=task_toml,
        agent_image_tag=agent_tag,
        verifier_image_tag=verifier_tag,
        verifier_needs_tests_upload=verifier_needs_tests_upload,
        tests_tar_bytes=tests_tar_bytes,
    )

    img_labels = {
        "ttc_eval": "1",
        "ttc_benchmark": str(item["benchmark"]),
        "ttc_task": str(item["task_id"]),
    }

    async with build_sem:
        t0 = time.monotonic()
        agent_cached = (not rebuild) and await docker_image_exists(docker_cmd, agent_tag)
        if not agent_cached:
            ok, err = await docker_build_image(
                docker_cmd,
                agent_tag,
                env_df,
                task_dir / "environment",
                labels={**img_labels, "ttc_role": "agent"},
                timeout_s=build_timeout_s,
            )
            if not ok:
                bundle.build_ok = False
                bundle.build_error = err
                dt = time.monotonic() - t0
                print(
                    f"[BUILD FAIL] {item['benchmark']}/{item['task_id']} (agent, {dt:.1f}s): {err[:220]}",
                    flush=True,
                )
                return bundle

        verifier_cached = True
        if not verifier_needs_tests_upload:
            verifier_cached = (not rebuild) and await docker_image_exists(docker_cmd, verifier_tag)
            if not verifier_cached:
                ok, err = await docker_build_image(
                    docker_cmd,
                    verifier_tag,
                    tests_df,
                    task_dir / "tests",
                    labels={**img_labels, "ttc_role": "verifier"},
                    timeout_s=build_timeout_s,
                )
                if not ok:
                    bundle.build_ok = False
                    bundle.build_error = err
                    dt = time.monotonic() - t0
                    print(
                        f"[BUILD FAIL] {item['benchmark']}/{item['task_id']} (verifier, {dt:.1f}s): {err[:220]}",
                        flush=True,
                    )
                    return bundle

        dt = time.monotonic() - t0
        if agent_cached and verifier_cached:
            print(f"[BUILD CACHED] {item['benchmark']}/{item['task_id']} ({agent_tag})", flush=True)
        else:
            print(f"[BUILD OK] {item['benchmark']}/{item['task_id']} ({dt:.1f}s)", flush=True)

    return bundle


async def run_single_rollout(
    *,
    bundle: TaskBundle,
    docker_cmd: Sequence[str],
    job_id: str,
    active_containers: Set[str],
    llm_client: MultiProviderToolClient,
    model: ModelSpec,
    reasoning_effort: str,
    attempt_idx: int,
    temperature: float,
    max_turns: int,
    agent_timeout_s: int,
    verifier_timeout_s: int,
    max_cpus: float,
    max_memory_mb: int,
    sandbox_sem: asyncio.Semaphore,
) -> AttemptRecord:
    item = bundle.meta
    benchmark = item["benchmark"]
    task_id = item["task_id"]
    tier = int(item["tier"])

    cpu = float(min(max_cpus, max(1.0, float(item.get("cpus", 2)))))
    mem_mb = int(min(max_memory_mb, max(2048, int(item.get("memory_mb", 4096)))))

    artifacts = list(bundle.task_toml.get("artifacts") or item.get("artifacts") or [])
    collect_cmds = list(bundle.task_toml.get("verifier", {}).get("collect") or item.get("verifier_collect") or [])
    agent_net_mode = str(bundle.task_toml.get("agent", {}).get("network_mode", "no-network")).lower()
    block_agent_net = agent_net_mode in ("no-network", "none", "disabled", "false")

    eff_agent_timeout, eff_max_turns = compute_effort_budgets(
        reasoning_effort, agent_timeout_s, max_turns
    )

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
            visible=TestRunResult(
                passed_all=False,
                pass_rate=0.0,
                exec_tag="runtime_error",
                error_summary="image build failed",
            ),
            hidden=TestRunResult(
                passed_all=False,
                pass_rate=0.0,
                exec_tag="runtime_error",
                error_summary=bundle.build_error[:300],
            ),
            timestamp=utc_now_iso(),
            prompt_template_id="docker_harbor_v1",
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
    tot_actual_spend = 0.0
    tot_provider_cost = 0.0
    saw_provider_cost = False
    tot_llm_latency = 0.0
    last_finish_reason = ""
    last_api_model = model.api_model
    last_request_id = ""
    raw_usages_last: Dict[str, Any] = {}
    used_fallback_any = False

    tool_format_errors = 0
    last_mutation_turn = -1
    bash_runs: List[Tuple[int, Dict[str, Any]]] = []
    agent_finished_tool_args: Optional[Dict[str, Any]] = None
    agent_stop_reason = "max_turns"

    artifact_tar_bytes = b""
    artifacts_found: List[str] = []
    collect_logs: List[str] = []
    agent_sb_duration = 0.0
    verifier_sb_duration = 0.0

    base_labels = {
        "ttc_eval": "1",
        "ttc_job": job_id,
        "ttc_benchmark": benchmark,
        "ttc_task": task_id,
        "ttc_model": model.id,
        "ttc_effort": reasoning_effort,
        "ttc_attempt": str(attempt_idx),
    }

    # --- PHASE 1: Agent Container ---
    async with sandbox_sem:
        agent_sb: Optional[DockerSandbox] = None
        sb_t0 = time.monotonic()
        try:
            agent_sb = await docker_run_container(
                docker_cmd,
                bundle.agent_image_tag,
                cpu=cpu,
                mem_mb=mem_mb,
                block_network=block_agent_net,
                labels={**base_labels, "ttc_role": "agent"},
                role="agent",
                active_containers=active_containers,
            )

            # Detect workdir & git repo status
            _, probe_out, _, _ = await sb_exec_text(
                agent_sb,
                "if [ -d /app ]; then echo WORKDIR=/app; cd /app; else echo WORKDIR=$(pwd); fi; "
                "if [ -d .git ]; then echo IS_GIT=1; else echo IS_GIT=0; fi",
                timeout_s=20,
                prefer_bash=False,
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
                except BudgetExceededError:
                    raise
                except Exception as exc:
                    agent_stop_reason = f"llm_error: {str(exc)[:180]}"
                    turn_history.append({"turn_idx": turn_idx, "error": str(exc)[:500]})
                    break

                data = resp_pack["data"]
                resp_headers = resp_pack["headers"]
                turn_lat = float(resp_pack["latency_s"])
                provider_used = str(resp_pack["provider_used"])
                is_paid_or = bool(resp_pack["is_paid_openrouter_call"])
                if resp_pack.get("used_fallback_model"):
                    used_fallback_any = True

                tot_llm_latency += turn_lat
                last_api_model = str(data.get("model") or last_api_model)
                last_request_id = str(
                    data.get("id")
                    or resp_headers.get("x-request-id")
                    or resp_headers.get("x-correlation-id")
                    or last_request_id
                )

                tu = _parse_turn_usage(
                    model,
                    data,
                    resp_headers,
                    turn_lat,
                    provider_used,
                    is_paid_or,
                )
                tot_prompt += tu["prompt_tokens"]
                tot_cached += tu["cached_tokens"]
                tot_cache_write += tu["cache_creation_tokens"]
                tot_completion += tu["completion_tokens"]
                tot_reasoning += tu["reasoning_tokens"]
                tot_list_cost += tu["list_cost_usd"]
                tot_actual_spend += tu["actual_spend_usd"]
                if tu["provider_reported_cost_usd"] is not None:
                    tot_provider_cost += float(tu["provider_reported_cost_usd"])
                    saw_provider_cost = True
                raw_usages_last = tu["raw_usage"]

                if provider_used == "openrouter":
                    turn_usage_obj = UsageStats(
                        prompt_tokens=tu["prompt_tokens"],
                        cached_tokens=tu["cached_tokens"],
                        cache_creation_tokens=tu["cache_creation_tokens"],
                        completion_tokens=tu["completion_tokens"],
                        reasoning_tokens=tu["reasoning_tokens"],
                        total_tokens=tu["total_tokens"],
                        latency_s=turn_lat,
                        list_cost_usd=tu["list_cost_usd"],
                        actual_spend_usd=tu["actual_spend_usd"],
                        provider_reported_cost_usd=tu["provider_reported_cost_usd"],
                    )
                    await llm_client.spend_tracker.record_usage(
                        model_id=model.id,
                        provider_used=provider_used,
                        usage=turn_usage_obj,
                        counts_toward_openrouter_cap=True,
                    )

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                last_finish_reason = str(choice.get("finish_reason") or "")
                assistant_content, reasoning_txt = _extract_content_and_reasoning(msg)
                if reasoning_txt:
                    reasoning_chunks.append(f"[turn {turn_idx}]\n{reasoning_txt}")
                if assistant_content.strip():
                    all_raw_assistant_texts.append(f"[turn {turn_idx}]\n{assistant_content.strip()}")

                tool_calls = msg.get("tool_calls") or []

                # Append assistant message to conversation history cleanly
                asst_msg: Dict[str, Any] = {"role": "assistant", "content": assistant_content}
                if tool_calls:
                    asst_msg["tool_calls"] = tool_calls
                if provider_used == "openrouter" and isinstance(msg.get("reasoning_details"), list):
                    asst_msg["reasoning_details"] = msg["reasoning_details"]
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

                # Append a concise pacing hint on the last tool output once past 45% of time or 50% of turns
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

            # Collect artifacts inside agent container BEFORE removing it!
            artifact_tar_bytes, artifacts_found, collect_logs = await sb_collect_artifacts_tar(
                agent_sb, artifacts, collect_cmds
            )
        finally:
            if agent_sb is not None:
                await docker_rm_container(docker_cmd, agent_sb.cid, active_containers)
            agent_sb_duration = time.monotonic() - sb_t0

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

    # --- PHASE 2: Separate Network-Isolated (--network none) Verifier Container ---
    reward_json_str = ""
    reward_txt_str = ""
    ctrf_json_str = ""
    test_rc = -1
    test_stdout = ""
    test_stderr = ""
    ver_timed_out = False

    async with sandbox_sem:
        ver_sb: Optional[DockerSandbox] = None
        vsb_t0 = time.monotonic()
        try:
            ver_sb = await docker_run_container(
                docker_cmd,
                bundle.verifier_image_tag,
                cpu=cpu,
                mem_mb=mem_mb,
                block_network=True,
                labels={**base_labels, "ttc_role": "verifier"},
                role="verifier",
                active_containers=active_containers,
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

            run_test_cmd = "if command -v bash >/dev/null 2>&1; then bash /tests/test.sh; else sh /tests/test.sh; fi"
            test_rc, test_stdout, v_err, ver_timed_out = await sb_exec_text(
                ver_sb,
                run_test_cmd,
                timeout_s=verifier_timeout_s,
            )
            if v_err:
                test_stderr = (test_stderr + "\n" + v_err).strip()

            _, reward_json_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/reward.json 2>/dev/null || true", timeout_s=15, prefer_bash=False
            )
            _, reward_txt_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout_s=15, prefer_bash=False
            )
            _, ctrf_json_str, _, _ = await sb_exec_text(
                ver_sb, "cat /logs/verifier/ctrf.json 2>/dev/null || true", timeout_s=20, prefer_bash=False
            )
        finally:
            if ver_sb is not None:
                await docker_rm_container(docker_cmd, ver_sb.cid, active_containers)
            verifier_sb_duration = time.monotonic() - vsb_t0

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
        actual_spend_usd=tot_actual_spend,
        provider_reported_cost_usd=tot_provider_cost if saw_provider_cost else 0.0,
        active_flops=model.compute_active_flops(tot_prompt, tot_completion),
        raw_usage={
            "num_llm_turns": len(turn_history),
            "llm_latency_s": round(tot_llm_latency, 3),
            "last_turn_raw_usage": raw_usages_last,
        },
    )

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
        prompt_template_id="docker_harbor_v1",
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
            "used_fallback_model": used_fallback_any,
            "docker_telemetry": {
                "host": socket.gethostname(),
                "job_id": job_id,
                "cpu": cpu,
                "memory_mb": mem_mb,
                "agent_container_s": round(agent_sb_duration, 2),
                "verifier_container_s": round(verifier_sb_duration, 2),
                "agent_image": bundle.agent_image_tag,
                "verifier_image": bundle.verifier_image_tag,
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
# Manifest Loading, Job Planning & Main Runner Entrypoint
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
    return (
        output_dir
        / f"{sanitize_filename(benchmark)}__{sanitize_filename(model_id)}__{sanitize_filename(effort)}__parallel.jsonl"
    )


def _remap_task_dir(item: Dict[str, Any], ds_root: Path) -> Path:
    bench = item["benchmark"]
    if bench == "maxxbench":
        return ds_root / "maxxbench" / "tasks" / item["task_id"]
    rel_path = item.get("rel_path")
    if rel_path:
        return ds_root / bench / rel_path
    return ds_root / bench / "tasks" / item["task_id"]


def load_and_filter_manifest(
    manifest_path: Path,
    *,
    datasets_dir: str = "",
    benchmarks: str = "",
    tasks: str = "",
) -> List[Dict[str, Any]]:
    manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))

    fallback_roots = [
        HARBOR_DOCKER_ROOT / "datasets",
        HARBOR_MODAL_ROOT / "datasets",
    ]
    explicit_root = Path(datasets_dir) if datasets_dir else None

    for m in manifest:
        if explicit_root is not None:
            m["task_dir"] = str(_remap_task_dir(m, explicit_root))
        elif not Path(m.get("task_dir", "")).is_dir():
            for cand_root in fallback_roots:
                cand = _remap_task_dir(m, cand_root)
                if cand.is_dir():
                    m["task_dir"] = str(cand)
                    break

    if benchmarks:
        allowed_b = {b.strip() for b in benchmarks.split(",") if b.strip()}
        manifest = [m for m in manifest if m["benchmark"] in allowed_b]
    if tasks:
        allowed_t = {t.strip() for t in tasks.split(",") if t.strip()}
        manifest = [m for m in manifest if m["task_id"] in allowed_t]

    return manifest


def build_pending_jobs(
    manifest: List[Dict[str, Any]],
    run_specs: Sequence[Tuple[str, str, int, float]],
    output_dir: Path,
) -> Tuple[List[Tuple[Dict[str, Any], str, str, int, float, Path]], int, int]:
    """Compute resume-filtered, round-robin interleaved pending rollout jobs."""
    completed_by_file: Dict[Path, Set[Tuple[str, str, str, str, int, int]]] = {}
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

    # Round-robin interleave across run_specs so models/efforts run concurrently
    # without saturating a single upstream model queue.
    pending_jobs: List[Tuple[Dict[str, Any], str, str, int, float, Path]] = []
    max_q = max((len(q) for q in queues_by_spec), default=0)
    for idx in range(max_q):
        for q in queues_by_spec:
            if idx < len(q):
                pending_jobs.append(q[idx])

    total_target = sum(n for _, _, n, _ in run_specs) * len(manifest)
    already_done = total_target - len(pending_jobs)
    return pending_jobs, total_target, already_done


def _install_atexit_cleanup(docker_cmd: List[str], active_containers: Set[str]) -> None:
    def _cleanup() -> None:
        cids = list(active_containers)
        if not cids:
            return
        try:
            subprocess.run(
                [*docker_cmd, "rm", "-f", *cids],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                check=False,
            )
        except Exception:
            pass
        active_containers.clear()

    atexit.register(_cleanup)


async def async_main(args: argparse.Namespace) -> int:
    docker_cmd = shlex.split(args.docker_cmd)
    if not docker_cmd:
        print("ERROR: --docker-cmd must not be empty.", flush=True)
        return 1

    manifest_path = Path(args.manifest)
    manifest = load_and_filter_manifest(
        manifest_path,
        datasets_dir=args.datasets_dir,
        benchmarks=args.benchmarks,
        tasks=args.tasks,
    )
    if not manifest:
        print("ERROR: No tasks matched filters.", flush=True)
        return 1

    models = load_models_from_yaml(Path(args.models_yaml))
    run_specs = parse_run_specs(args.runs)
    for model_id, _, _, _ in run_specs:
        if model_id not in models:
            raise ValueError(f"Unknown model_id {model_id!r} in {args.models_yaml}")

    output_dir = Path(args.output_dir)
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    pending_jobs, total_target, already_done = build_pending_jobs(manifest, run_specs, output_dir)

    explicit_job_id = (args.job_id or "").strip()
    job_id = explicit_job_id or f"ttc-{int(time.time())}-{os.getpid()}"

    print(
        f"=== Local Docker Harbor/Pier Eval ===\n"
        f"Host: {socket.gethostname()} | Job ID: {job_id} | Docker: {' '.join(docker_cmd)}\n"
        f"Manifest: {manifest_path} | Tasks matched: {len(manifest)}\n"
        f"Run configs: {run_specs}\n"
        f"Total rollouts: {total_target} | Already done: {already_done} | Pending: {len(pending_jobs)}\n"
        f"Concurrency: {args.concurrency} containers, {args.llm_concurrency} Redivo LLM, "
        f"{args.openrouter_concurrency} OpenRouter LLM, {args.build_concurrency} builds\n"
        f"Base max turns: {args.max_turns} | Base agent timeout: {args.agent_timeout}s | "
        f"Container cap: {args.max_cpus:g} CPU / {args.max_memory_mb} MiB\n"
        f"Output dir: {output_dir}",
        flush=True,
    )

    if args.dry_run:
        print("\n--- DRY RUN: Model Routing & Budget Summary ---", flush=True)
        for model_id, effort, n_attempts, temp in run_specs:
            spec = models[model_id]
            eff_to, eff_turns = compute_effort_budgets(effort, args.agent_timeout, args.max_turns)
            sample_payload = build_chat_payload(
                model=spec,
                api_model=spec.api_model,
                provider_used=spec.provider,
                messages=[{"role": "user", "content": "ping"}],
                reasoning_effort=effort,
                temperature=temp,
                tools=AGENT_TOOLS,
                seed=1,
            )
            eff_field = (
                f"reasoning={sample_payload.get('reasoning')}"
                if "reasoning" in sample_payload
                else f"reasoning_effort={sample_payload.get('reasoning_effort')!r}"
            )
            print(
                f"  - {model_id}@{effort} (n={n_attempts}, T={temp}): "
                f"provider={spec.provider} endpoint={resolve_model_endpoint(spec)} "
                f"api_model={spec.api_model} {eff_field} "
                f"timeout={eff_to}s max_turns={eff_turns} "
                f"list_price=({spec.list_in_per_m}/{spec.list_out_per_m}/cache={spec.list_cache_per_m}) "
                f"active_B=({spec.active_params_b}, prefill={spec.active_params_prefill_b}) "
                f"paid_fallback_blocked={args.no_paid_fallback}",
                flush=True,
            )
        missing_dirs = [
            f"{m['benchmark']}/{m['task_id']}:{m['task_dir']}"
            for m in manifest
            if not Path(m["task_dir"]).is_dir()
        ]
        print(
            f"Task directories present: {len(manifest) - len(missing_dirs)}/{len(manifest)}",
            flush=True,
        )
        if missing_dirs:
            print(f"Missing task directories (first 5): {missing_dirs[:5]}", flush=True)
        if pending_jobs:
            preview = [
                f"{it['benchmark']}/{it['task_id']}:{mid}@{eff}#{att}"
                for it, mid, eff, att, _, _ in pending_jobs[:6]
            ]
            print(f"First pending jobs (round-robin): {preview}", flush=True)
        return 0

    if not pending_jobs and not args.build_only:
        print("All requested rollouts are already complete!", flush=True)
        return 0

    if args.cleanup_orphans:
        await cleanup_orphan_containers(
            docker_cmd,
            job_id_filter=explicit_job_id if explicit_job_id else None,
        )

    active_containers: Set[str] = set()
    _install_atexit_cleanup(docker_cmd, active_containers)

    llm_client = MultiProviderToolClient(
        llm_concurrency=args.llm_concurrency,
        openrouter_concurrency=args.openrouter_concurrency,
        timeout_s=args.llm_timeout,
        stream_redivo=args.stream_redivo,
        no_paid_fallback=args.no_paid_fallback,
        max_openrouter_spend_usd=args.max_openrouter_spend,
        spend_tracker_path=Path(args.spend_file),
    )

    if not args.build_only:
        needed_models = [models[mid] for mid in {j[1] for j in pending_jobs}]
        llm_client.verify_credentials_for(needed_models)

    # Pre-build (or verify cached) Docker images ONCE per unique needed task
    if args.build_only:
        needed_task_keys = {(item["benchmark"], item["task_id"]): item for item in manifest}
    else:
        needed_task_keys = {(item["benchmark"], item["task_id"]): item for item, *_ in pending_jobs}

    print(
        f"Preparing local Docker images for {len(needed_task_keys)} tasks (rebuild={args.rebuild})...",
        flush=True,
    )
    build_sem = asyncio.Semaphore(max(1, args.build_concurrency))
    bundles_list = await asyncio.gather(
        *[
            build_task_bundle(
                item,
                docker_cmd=docker_cmd,
                build_sem=build_sem,
                rebuild=args.rebuild,
                build_timeout_s=args.build_timeout,
            )
            for item in needed_task_keys.values()
        ]
    )
    bundles: Dict[Tuple[str, str], TaskBundle] = {
        (b.meta["benchmark"], b.meta["task_id"]): b for b in bundles_list
    }
    ok_builds = sum(1 for b in bundles.values() if b.build_ok)
    print(f"Image preparation complete: {ok_builds}/{len(bundles)} ready.", flush=True)

    if args.build_only:
        await llm_client.aclose()
        return 0 if ok_builds == len(bundles) else 1

    sandbox_sem = asyncio.Semaphore(max(1, args.concurrency))

    completed_cnt = 0
    passed_cnt = 0
    vis_passed_cnt = 0
    total_list_cost = 0.0
    total_actual_spend = 0.0
    budget_hit = False
    stats_lock = asyncio.Lock()
    t_start = time.monotonic()

    status_path = Path(args.status_file) if args.status_file else None

    def write_status(phase: str) -> None:
        if not status_path:
            return
        try:
            payload = {
                "phase": phase,
                "host": socket.gethostname(),
                "job_id": job_id,
                "updated_at": utc_now_iso(),
                "completed": completed_cnt,
                "pending_total": len(pending_jobs),
                "already_done": already_done,
                "total_target": total_target,
                "hidden_passed": passed_cnt,
                "visible_passed": vis_passed_cnt,
                "llm_list_cost_usd": round(total_list_cost, 6),
                "openrouter_actual_spend_usd": round(total_actual_spend, 6),
                "openrouter_cumulative_spend_usd": round(
                    llm_client.spend_tracker.get_openrouter_spend(), 6
                ),
                "max_openrouter_spend_usd": args.max_openrouter_spend,
                "budget_hit": budget_hit,
                "ok_builds": ok_builds,
                "total_builds": len(bundles),
                "active_containers": len(active_containers),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            status_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            tmp.replace(status_path)
        except Exception:
            pass

    write_status("running")

    async def worker(job: Tuple[Dict[str, Any], str, str, int, float, Path]) -> None:
        nonlocal completed_cnt, passed_cnt, vis_passed_cnt, total_list_cost, total_actual_spend, budget_hit
        item, model_id, effort, attempt_idx, temp, out_path = job
        if budget_hit:
            return
        bundle = bundles[(item["benchmark"], item["task_id"])]
        model = models[model_id]
        ver_timeout = 240 if item["benchmark"] == "maxxbench" else 180
        try:
            rec = await run_single_rollout(
                bundle=bundle,
                docker_cmd=docker_cmd,
                job_id=job_id,
                active_containers=active_containers,
                llm_client=llm_client,
                model=model,
                reasoning_effort=effort,
                attempt_idx=attempt_idx,
                temperature=temp,
                max_turns=args.max_turns,
                agent_timeout_s=args.agent_timeout,
                verifier_timeout_s=ver_timeout,
                max_cpus=args.max_cpus,
                max_memory_mb=args.max_memory_mb,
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
                total_actual_spend += rec.usage.actual_spend_usd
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
                    f"cum_hid={passed_cnt}/{completed_cnt} ({elapsed:.0f}s)",
                    flush=True,
                )
        except BudgetExceededError as exc:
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
        outer_sem = asyncio.Semaphore(max(1, args.concurrency + 4))

        async def bounded_worker(job: Tuple[Dict[str, Any], str, str, int, float, Path]) -> None:
            async with outer_sem:
                await worker(job)

        await asyncio.gather(*[bounded_worker(j) for j in pending_jobs])
    finally:
        await llm_client.aclose()
        # Belt-and-suspenders cleanup of any container launched by this process
        for cid in list(active_containers):
            await docker_rm_container(docker_cmd, cid, active_containers)
        write_status("budget_hit" if budget_hit else "done")

    elapsed_all = time.monotonic() - t_start
    print(
        f"\n=== FINISHED ===\n"
        f"Completed this run: {completed_cnt}/{len(pending_jobs)} | "
        f"Hidden PASS: {passed_cnt}/{completed_cnt} | Visible PASS: {vis_passed_cnt}/{completed_cnt}\n"
        f"LLM list cost (this run): ${total_list_cost:.4f} | "
        f"OpenRouter actual spend (this run): ${total_actual_spend:.4f}\n"
        f"Elapsed: {elapsed_all:.1f}s | Budget cap hit: {budget_hit}",
        flush=True,
    )
    return 2 if budget_hit else 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local Docker Harbor/Pier Stage 1 & Stage 2 Eval Runner (zero Modal dependency)"
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to task manifest JSON (default: harbor_modal/manifests/stage1_docker_50.json).",
    )
    parser.add_argument(
        "--datasets-dir",
        "--datasets-root",
        dest="datasets_dir",
        default="",
        help="Optional override root for benchmark task datasets (remaps manifest task_dir).",
    )
    parser.add_argument(
        "--models-yaml",
        default=str(DEFAULT_MODELS_YAML),
        help="Path to configs/models.yaml.",
    )
    parser.add_argument(
        "--benchmarks",
        default="",
        help="Comma-separated benchmark filter (e.g. maxxbench or terminal_bench_3,terminal_bench_science).",
    )
    parser.add_argument("--tasks", default="", help="Comma-separated task_id filter.")
    parser.add_argument(
        "--runs",
        default="gpt-6.2-sol:xhigh:1:0.0,gpt-6-luna:none:4:0.7,gpt-6-luna:max:4:0.7",
        help="Comma-separated model:effort:n:temp specs.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "runs"),
        help="Output directory for AttemptRecord JSONL files.",
    )
    parser.add_argument(
        "--docker-cmd",
        default="docker",
        help="Docker CLI command prefix (e.g. 'docker' or 'sudo -n docker').",
    )
    parser.add_argument(
        "--job-id",
        default="",
        help="Job label written to container label ttc_job=<job_id> (auto-generated if omitted).",
    )
    parser.add_argument(
        "--cleanup-orphans",
        action="store_true",
        help="Remove stale containers labeled ttc_eval=1 (scoped to --job-id if provided) before starting; never touches non-ttc_eval containers.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force docker build even if ttc-eval:<benchmark>-<task_id>-* image already exists locally.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Build/verify Docker images for matched tasks and exit without running rollouts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, models, resume skipping, and rollout plan without calling Docker or LLM APIs.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent local Docker containers.",
    )
    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=24,
        help="Max concurrent Redivo API requests.",
    )
    parser.add_argument(
        "--openrouter-concurrency",
        type=int,
        default=6,
        help="Max concurrent OpenRouter API requests.",
    )
    parser.add_argument(
        "--build-concurrency",
        type=int,
        default=4,
        help="Max concurrent local docker builds.",
    )
    parser.add_argument(
        "--build-timeout",
        type=int,
        default=1800,
        help="Per-image docker build timeout in seconds.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=28,
        help="Base max agent turns per rollout (auto-raised to >=34 for xhigh, >=30 for max/high).",
    )
    parser.add_argument(
        "--agent-timeout",
        type=int,
        default=660,
        help="Base agent wall-clock budget in seconds (calibrated: xhigh>=1200s, max/high>=660s, min/low/none<=420s).",
    )
    parser.add_argument(
        "--max-cpus",
        type=float,
        default=2.0,
        help="Max --cpus per container.",
    )
    parser.add_argument(
        "--max-memory-mb",
        type=int,
        default=6144,
        help="Max --memory (MiB) per container.",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=420.0,
        help="Per-turn LLM HTTP read timeout in seconds.",
    )
    parser.add_argument(
        "--stream-redivo",
        action="store_true",
        help="Optional SSE streaming for Redivo (default: proven non-streaming POST).",
    )
    parser.add_argument(
        "--no-paid-fallback",
        action="store_true",
        help="Never fall back to a paid fallback_api_model on OpenRouter.",
    )
    parser.add_argument(
        "--max-openrouter-spend",
        type=float,
        default=10.0,
        help="Hard USD kill-switch for paid OpenRouter calls.",
    )
    parser.add_argument(
        "--spend-file",
        default=str(DEFAULT_SPEND_TRACKER_PATH),
        help="Persistent JSON path for OpenRouter spend tracking.",
    )
    parser.add_argument(
        "--status-file",
        default="",
        help="Optional JSON status file path updated after every rollout.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
