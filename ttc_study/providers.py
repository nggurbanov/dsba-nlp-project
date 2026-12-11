"""Unified async provider client, config loaders, telemetry extraction, and OpenRouter spend kill-switch."""
from __future__ import annotations

import asyncio
import dataclasses
import fcntl
import json
import logging
import os
import random
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import httpx
import yaml

from ttc_study.schemas import ModelSpec, UsageStats

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_PATH = PROJECT_ROOT / "configs" / "models.yaml"
DEFAULT_BENCHMARKS_PATH = PROJECT_ROOT / "configs" / "benchmarks.yaml"
DEFAULT_SPEND_TRACKER_PATH = PROJECT_ROOT / "data" / "spend_tracker.json"

DEFAULT_USER_AGENT = "ttc-coding-study/1.0"

DEFAULT_BASE_URLS: Dict[str, str] = {
    "redivo": "https://ai.redivo.ru/v1",
    "opencode_go": "https://opencode.ai/inference/go/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "darkbloom": "https://api.darkbloom.dev/v1",
    "local_mlx": "http://127.0.0.1:18090/v1",
    "local_llama": "http://100.82.7.6:18091/v1",
    "modal_vllm": "http://127.0.0.1:8000/v1",
}

DEFAULT_CONCURRENCY_LIMITS: Dict[str, int] = {
    "redivo": 48,
    "opencode_go": 12,
    "openrouter": 64,
    "darkbloom": 96,
    "local_mlx": 8,
    "local_llama": 12,
    "modal_vllm": 128,
}

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 529}
FALLBACK_TRIGGER_STATUS_CODES = {402, 404, 429, 500, 502, 503, 504}

_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.DOTALL)
_UNSET = object()


class ProviderError(RuntimeError):
    """Base error for provider client failures."""


class CredentialError(ProviderError):
    """Raised when required provider credentials cannot be resolved."""


class BudgetExceededError(ProviderError):
    """Raised before issuing a paid OpenRouter call once the hard $ cap is reached."""


class APIStatusError(ProviderError):
    """Raised when an upstream API returns a non-2xx or error payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        provider: str = "",
        api_model: str = "",
        response_text: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider
        self.api_model = api_model
        self.response_text = response_text


@dataclass
class ChatResult:
    """Normalized chat completion result with VKR-grade telemetry."""

    content: str
    reasoning_text: str
    finish_reason: str
    api_model_returned: str
    request_id: str
    usage: UsageStats
    raw_response: Dict[str, Any] = field(default_factory=dict)
    used_fallback_model: bool = False
    api_model_requested: str = ""
    provider_used: str = ""
    retries: int = 0


# ---------------------------------------------------------------------------
# Config Loaders
# ---------------------------------------------------------------------------


def load_models(path: Optional[Union[str, Path]] = None) -> Dict[str, ModelSpec]:
    """Load all ModelSpec entries from configs/models.yaml keyed by model id."""
    target = Path(path) if path is not None else DEFAULT_MODELS_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if isinstance(raw, dict) and "models" in raw:
        items = raw["models"]
    else:
        items = raw

    valid_fields = {f.name for f in dataclasses.fields(ModelSpec)}
    models: Dict[str, ModelSpec] = {}

    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                raise ValueError(f"Expected dict model entry in {target}, got {type(entry).__name__}")
            filtered = {k: v for k, v in entry.items() if k in valid_fields}
            spec = ModelSpec(**filtered)
            models[spec.id] = spec
    elif isinstance(items, dict):
        for model_id, entry in items.items():
            if not isinstance(entry, dict):
                raise ValueError(f"Expected dict for model {model_id} in {target}")
            merged = {"id": model_id, **entry}
            filtered = {k: v for k, v in merged.items() if k in valid_fields}
            spec = ModelSpec(**filtered)
            models[spec.id] = spec
    else:
        raise ValueError(f"Unexpected YAML root structure in {target}")

    if "lfm-3-1.7b" in models:
        lfm_prov = os.environ.get("LFM3_PROVIDER", "").strip()
        lfm_api = os.environ.get("LFM3_API_MODEL", "").strip()
        if lfm_prov:
            models["lfm-3-1.7b"].provider = lfm_prov
        if lfm_api:
            models["lfm-3-1.7b"].api_model = lfm_api

    if "inkling-2-mini" in models:
        ink_prov = os.environ.get("INKLING_PROVIDER", "").strip()
        ink_api = os.environ.get("INKLING_API_MODEL", "").strip()
        if ink_prov:
            models["inkling-2-mini"].provider = ink_prov
        if ink_api:
            models["inkling-2-mini"].api_model = ink_api

    if "qwen4-35b-a3b" in models:
        q_prov = os.environ.get("QWEN4_PROVIDER", "").strip()
        q_api = os.environ.get("QWEN4_API_MODEL", "").strip()
        if q_prov:
            models["qwen4-35b-a3b"].provider = q_prov
        if q_api:
            models["qwen4-35b-a3b"].api_model = q_api

    return models


def load_benchmarks(path: Optional[Union[str, Path]] = None) -> Dict[str, Dict[str, Any]]:
    """Load benchmark configurations from configs/benchmarks.yaml keyed by benchmark id."""
    target = Path(path) if path is not None else DEFAULT_BENCHMARKS_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if isinstance(raw, dict) and "benchmarks" in raw:
        items = raw["benchmarks"]
    else:
        items = raw

    if isinstance(items, dict):
        result: Dict[str, Dict[str, Any]] = {}
        for bench_id, cfg in items.items():
            if not isinstance(cfg, dict):
                raise ValueError(f"Expected dict for benchmark {bench_id} in {target}")
            result[bench_id] = {"id": bench_id, **cfg}
        return result
    if isinstance(items, list):
        result = {}
        for cfg in items:
            if not isinstance(cfg, dict) or "id" not in cfg:
                raise ValueError(f"Each benchmark list entry in {target} must be a dict with 'id'")
            result[str(cfg["id"])] = dict(cfg)
        return result
    raise ValueError(f"Unexpected YAML root structure in {target}")


# ---------------------------------------------------------------------------
# Credential Resolution (NEVER log or print secret values!)
# ---------------------------------------------------------------------------


def _parse_dotenv_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key] = val
    return values


def _load_dotenv_candidates() -> Dict[str, str]:
    merged: Dict[str, str] = {}
    candidates = [
        PROJECT_ROOT.parent / ".env",
        PROJECT_ROOT / ".env",
        Path.cwd() / ".env",
    ]
    seen: set[Path] = set()
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen:
            continue
        seen.add(rp)
        merged.update(_parse_dotenv_file(rp))
    return merged


def _load_opencode_auth() -> Dict[str, Any]:
    auth_path = Path(
        os.environ.get("OPENCODE_AUTH_PATH", "~/.local/share/opencode/auth.json")
    ).expanduser()
    if not auth_path.is_file():
        return {}
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _extract_auth_entry_key(entry: Any) -> Optional[str]:
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    if isinstance(entry, dict):
        for field_name in ("key", "api_key", "apiKey", "token", "access"):
            val = entry.get(field_name)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def resolve_api_key(provider: str) -> Optional[str]:
    """Resolve provider API key from env -> .env -> ~/.local/share/opencode/auth.json."""
    if provider == "local_mlx":
        return os.environ.get("LOCAL_MLX_API_KEY", "mlx-local")
    if provider == "local_llama":
        return os.environ.get("LOCAL_LLAMA_API_KEY", "llama-local")
    if provider == "modal_vllm":
        k = os.environ.get("MODAL_VLLM_API_KEY", "").strip()
        if k:
            return k
        dotenv_vals = _load_dotenv_candidates()
        if dotenv_vals.get("MODAL_VLLM_API_KEY"):
            return dotenv_vals["MODAL_VLLM_API_KEY"].strip()
        key_file = PROJECT_ROOT / ".modal_vllm_key"
        if key_file.is_file():
            return key_file.read_text(encoding="utf-8").strip()
        return "EMPTY"
    provider_specs: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
        "redivo": (("REDIVO_AI_API_KEY", "REDIVO_API_KEY"), ("redivo-ai", "redivo")),
        "opencode_go": (("OPENCODE_GO_API_KEY",), ("opencode-go", "opencode_go")),
        "openrouter": (("OPENROUTER_API_KEY",), ("openrouter",)),
        "darkbloom": (("DARKBLOOM_API_KEY",), ("darkbloom",)),
    }
    if provider not in provider_specs:
        raise CredentialError(f"Unknown provider: {provider!r}")

    env_names, auth_names = provider_specs[provider]

    for env_name in env_names:
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()

    dotenv_vals = _load_dotenv_candidates()
    for env_name in env_names:
        val = dotenv_vals.get(env_name)
        if val and val.strip():
            return val.strip()

    auth_data = _load_opencode_auth()
    for auth_name in auth_names:
        if auth_name in auth_data:
            key = _extract_auth_entry_key(auth_data[auth_name])
            if key:
                return key

    return None


def _env_truthy(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Persistent Cross-Task & Cross-Process Spend Tracker (OpenRouter Kill-Switch)
# ---------------------------------------------------------------------------


class SpendTracker:
    """Cumulative spend tracker persisted to JSON with flock + asyncio.Lock."""

    def __init__(self, path: Union[str, Path] = DEFAULT_SPEND_TRACKER_PATH) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._async_lock = asyncio.Lock()

    def _empty_state(self) -> Dict[str, Any]:
        return {
            "openrouter_spend_usd": 0.0,
            "by_model": {},
            "by_provider": {},
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _read_unlocked(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._empty_state()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("openrouter_spend_usd", 0.0)
                data.setdefault("by_model", {})
                data.setdefault("by_provider", {})
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed reading spend tracker %s (%s); starting fresh", self.path, exc)
        return self._empty_state()

    def _write_unlocked(self, state: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
        fd, tmp_path = tempfile.mkstemp(prefix=".tmp_spend_", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
            os.replace(tmp_path, self.path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _with_file_lock(self, fn):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def get_summary(self) -> Dict[str, Any]:
        return self._with_file_lock(self._read_unlocked)

    def get_openrouter_spend(self) -> float:
        return float(self.get_summary().get("openrouter_spend_usd", 0.0))

    async def check_openrouter_budget(
        self,
        max_spend_usd: Optional[float],
        model_id: str,
        api_model: str,
    ) -> float:
        """Raise BudgetExceededError if cumulative OpenRouter spend >= max_spend_usd."""
        async with self._async_lock:
            current = self.get_openrouter_spend()
            if max_spend_usd is not None and current >= max_spend_usd:
                raise BudgetExceededError(
                    f"OpenRouter spend kill-switch triggered before calling {model_id} ({api_model}): "
                    f"cumulative spend ${current:.6f} >= limit ${max_spend_usd:.6f} "
                    f"(tracker: {self.path})"
                )
            return current

    async def record_usage(
        self,
        *,
        model_id: str,
        provider_used: str,
        usage: UsageStats,
        counts_toward_openrouter_cap: bool,
    ) -> float:
        """Atomically record usage and return updated cumulative OpenRouter spend."""
        async with self._async_lock:
            def _update() -> float:
                state = self._read_unlocked()
                if counts_toward_openrouter_cap and usage.actual_spend_usd > 0:
                    state["openrouter_spend_usd"] = round(
                        float(state.get("openrouter_spend_usd", 0.0)) + float(usage.actual_spend_usd),
                        10,
                    )

                by_model = state.setdefault("by_model", {})
                m = by_model.setdefault(
                    model_id,
                    {
                        "calls": 0,
                        "prompt_tokens": 0,
                        "cached_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "list_cost_usd": 0.0,
                        "actual_spend_usd": 0.0,
                    },
                )
                m["calls"] += 1
                m["prompt_tokens"] += int(usage.prompt_tokens)
                m["cached_tokens"] += int(usage.cached_tokens)
                m["completion_tokens"] += int(usage.completion_tokens)
                m["reasoning_tokens"] += int(usage.reasoning_tokens)
                m["list_cost_usd"] = round(float(m["list_cost_usd"]) + float(usage.list_cost_usd), 10)
                m["actual_spend_usd"] = round(
                    float(m["actual_spend_usd"]) + float(usage.actual_spend_usd), 10
                )

                by_prov = state.setdefault("by_provider", {})
                p = by_prov.setdefault(
                    provider_used,
                    {"calls": 0, "list_cost_usd": 0.0, "actual_spend_usd": 0.0},
                )
                p["calls"] += 1
                p["list_cost_usd"] = round(float(p["list_cost_usd"]) + float(usage.list_cost_usd), 10)
                p["actual_spend_usd"] = round(
                    float(p["actual_spend_usd"]) + float(usage.actual_spend_usd), 10
                )

                self._write_unlocked(state)
                return float(state["openrouter_spend_usd"])

            return self._with_file_lock(_update)


# ---------------------------------------------------------------------------
# Telemetry Parsing Helpers
# ---------------------------------------------------------------------------


def _as_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _first_int(*values: Any) -> int:
    for v in values:
        if v is not None and not isinstance(v, bool):
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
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

    content = "".join(content_parts)

    reasoning_candidates: List[str] = []
    rc = message.get("reasoning_content")
    if isinstance(rc, str) and rc.strip():
        reasoning_candidates.append(rc.strip())

    r = message.get("reasoning")
    if isinstance(r, str) and r.strip():
        if not reasoning_candidates or r.strip() != reasoning_candidates[0]:
            reasoning_candidates.append(r.strip())
    elif isinstance(r, dict):
        for k in ("text", "summary", "content"):
            v = r.get(k)
            if isinstance(v, str) and v.strip():
                reasoning_candidates.append(v.strip())
                break

    rd = _extract_reasoning_from_details(message.get("reasoning_details"))
    if rd and rd not in reasoning_candidates:
        reasoning_candidates.append(rd)

    for ir in inline_reasoning_parts:
        if ir.strip() and ir.strip() not in reasoning_candidates:
            reasoning_candidates.append(ir.strip())

    reasoning_text = "\n\n".join(reasoning_candidates)

    # Fallback: extract <think>...</think> block only when explicit reasoning fields are absent
    if not reasoning_text and content:
        m = _THINK_BLOCK_RE.match(content)
        if m:
            think_inner, remainder = m.group(1).strip(), m.group(2)
            if think_inner:
                reasoning_text = think_inner
                if remainder.strip():
                    content = remainder

    return content, reasoning_text


def _parse_usage_stats(
    *,
    model: ModelSpec,
    data: Mapping[str, Any],
    headers: Mapping[str, str],
    latency_s: float,
    provider_used: str,
    is_paid_openrouter_call: bool,
) -> UsageStats:
    raw_usage_obj = data.get("usage")
    raw_usage: Dict[str, Any] = dict(raw_usage_obj) if isinstance(raw_usage_obj, Mapping) else {}

    prompt_details = raw_usage.get("prompt_tokens_details") or raw_usage.get("input_tokens_details")
    if not isinstance(prompt_details, Mapping):
        prompt_details = {}

    completion_details = (
        raw_usage.get("completion_tokens_details") or raw_usage.get("output_tokens_details")
    )
    if not isinstance(completion_details, Mapping):
        completion_details = {}

    prompt_tokens = _first_int(raw_usage.get("prompt_tokens"), raw_usage.get("input_tokens"))
    cached_tokens = _first_int(
        prompt_details.get("cached_tokens"),
        raw_usage.get("cache_read_input_tokens"),
        raw_usage.get("prompt_cache_hit_tokens"),
        raw_usage.get("cached_tokens"),
    )
    cache_creation_tokens = _first_int(
        raw_usage.get("cache_creation_input_tokens"),
        prompt_details.get("cache_write_tokens"),
        prompt_details.get("cache_creation_tokens"),
        prompt_details.get("cached_creation_tokens"),
        raw_usage.get("cache_creation_tokens"),
    )

    # Guard Anthropic-style un-summed input_tokens (where cached tokens are excluded from input_tokens)
    if prompt_tokens < cached_tokens:
        prompt_tokens = prompt_tokens + cached_tokens + cache_creation_tokens

    completion_tokens = _first_int(
        raw_usage.get("completion_tokens"),
        raw_usage.get("output_tokens"),
    )
    reasoning_tokens = _first_int(
        completion_details.get("reasoning_tokens"),
        raw_usage.get("reasoning_tokens"),
    )
    total_tokens = _as_int(raw_usage.get("total_tokens"))
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens

    prefix_cache_hit_rate = (
        min(1.0, max(0.0, cached_tokens / prompt_tokens)) if prompt_tokens > 0 else 0.0
    )

    provider_reported_cost = _first_float(
        raw_usage.get("cost"),
        raw_usage.get("total_cost"),
        data.get("cost"),
        headers.get("x-openrouter-cost"),
    )

    list_cost_usd = model.compute_list_cost(prompt_tokens, cached_tokens, completion_tokens)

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

    active_flops = model.compute_active_flops(prompt_tokens, completion_tokens)

    return UsageStats(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        cache_creation_tokens=cache_creation_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
        latency_s=latency_s,
        list_cost_usd=list_cost_usd,
        actual_spend_usd=actual_spend_usd,
        provider_reported_cost_usd=provider_reported_cost,
        active_flops=active_flops,
        raw_usage=raw_usage,
    )


def _is_openrouter_paid_model(model: ModelSpec, api_model_used: str, is_fallback: bool) -> bool:
    if model.provider != "openrouter":
        return False
    if is_fallback:
        return not api_model_used.endswith(":free")
    if model.actual_paid_openrouter:
        return True
    return not api_model_used.endswith(":free")


# ---------------------------------------------------------------------------
# Unified Async Provider Client
# ---------------------------------------------------------------------------


class ProviderClient:
    """Unified async OpenAI-compatible client for Redivo AI, OpenCode Go, and OpenRouter."""

    def __init__(
        self,
        *,
        max_openrouter_spend_usd: Any = _UNSET,
        spend_tracker_path: Union[str, Path] = DEFAULT_SPEND_TRACKER_PATH,
        concurrency_limits: Optional[Mapping[str, int]] = None,
        timeout_s: float = 900.0,
        max_retries: int = 5,
        base_backoff_s: float = 1.5,
        max_backoff_s: float = 60.0,
        allow_paid_fallback: bool = True,
        route_opencode_go_via_redivo: Optional[bool] = None,
        opencode_go_fallback_redivo: Optional[bool] = None,
        user_agent: str = DEFAULT_USER_AGENT,
        base_urls: Optional[Mapping[str, str]] = None,
    ) -> None:
        if max_openrouter_spend_usd is _UNSET:
            env_cap = os.environ.get("MAX_OPENROUTER_SPEND_USD")
            self.max_openrouter_spend_usd: Optional[float] = (
                float(env_cap) if (env_cap is not None and env_cap.strip() != "") else 10.0
            )
        elif max_openrouter_spend_usd is None:
            self.max_openrouter_spend_usd = None
        else:
            self.max_openrouter_spend_usd = float(max_openrouter_spend_usd)

        self.spend_tracker = SpendTracker(spend_tracker_path)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.allow_paid_fallback = bool(allow_paid_fallback)
        self.user_agent = user_agent
        self._default_session_id = f"ttc-coding-study-{uuid.uuid4().hex[:12]}"

        self.route_opencode_go_via_redivo = (
            _env_truthy("OPENCODE_GO_VIA_REDIVO", False)
            if route_opencode_go_via_redivo is None
            else bool(route_opencode_go_via_redivo)
        )
        self.opencode_go_fallback_redivo = (
            _env_truthy("OPENCODE_GO_FALLBACK_REDIVO", False)
            if opencode_go_fallback_redivo is None
            else bool(opencode_go_fallback_redivo)
        )

        self._base_urls: Dict[str, str] = {
            "redivo": os.environ.get("REDIVO_AI_BASE_URL", DEFAULT_BASE_URLS["redivo"]).rstrip("/"),
            "opencode_go": os.environ.get(
                "OPENCODE_GO_BASE_URL", DEFAULT_BASE_URLS["opencode_go"]
            ).rstrip("/"),
            "openrouter": os.environ.get(
                "OPENROUTER_BASE_URL", DEFAULT_BASE_URLS["openrouter"]
            ).rstrip("/"),
            "darkbloom": os.environ.get(
                "DARKBLOOM_BASE_URL", DEFAULT_BASE_URLS["darkbloom"]
            ).rstrip("/"),
            "local_mlx": os.environ.get(
                "LOCAL_MLX_BASE_URL", DEFAULT_BASE_URLS["local_mlx"]
            ).rstrip("/"),
            "local_llama": os.environ.get(
                "LOCAL_LLAMA_BASE_URL", DEFAULT_BASE_URLS["local_llama"]
            ).rstrip("/"),
            "modal_vllm": os.environ.get(
                "MODAL_VLLM_BASE_URL", DEFAULT_BASE_URLS["modal_vllm"]
            ).rstrip("/"),
        }
        if base_urls:
            for k, v in base_urls.items():
                self._base_urls[k] = str(v).rstrip("/")

        limits = dict(DEFAULT_CONCURRENCY_LIMITS)
        if concurrency_limits:
            for k, v in concurrency_limits.items():
                limits[k] = max(1, int(v))
        self._concurrency_limits = limits
        self._semaphores: Dict[str, asyncio.Semaphore] = {}
        self._darkbloom_pace_lock = asyncio.Lock()
        self._darkbloom_last_ts = 0.0

        # Lazy-resolved API keys (never logged or exposed in repr)
        self._api_keys: Dict[str, str] = {}

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=30.0,
                read=self.timeout_s,
                write=60.0,
                pool=60.0,
            ),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=64),
            follow_redirects=True,
        )
        self._closed = False

    def __repr__(self) -> str:
        return (
            f"ProviderClient(max_openrouter_spend_usd={self.max_openrouter_spend_usd!r}, "
            f"providers={list(self._base_urls.keys())!r})"
        )

    async def __aenter__(self) -> "ProviderClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    def get_openrouter_spend(self) -> float:
        return self.spend_tracker.get_openrouter_spend()

    def get_spend_summary(self) -> Dict[str, Any]:
        return self.spend_tracker.get_summary()

    def _get_semaphore(self, provider: str) -> asyncio.Semaphore:
        sem = self._semaphores.get(provider)
        if sem is None:
            sem = asyncio.Semaphore(self._concurrency_limits.get(provider, 8))
            self._semaphores[provider] = sem
        return sem

    def _get_api_key(self, provider: str) -> str:
        cached = self._api_keys.get(provider)
        if cached:
            return cached
        key = resolve_api_key(provider)
        if not key:
            raise CredentialError(
                f"No API key configured for provider {provider!r} "
                f"(checked env vars, .env, and ~/.local/share/opencode/auth.json)."
            )
        self._api_keys[provider] = key
        return key

    def _build_headers(self, provider: str, session_id: Optional[str]) -> Dict[str, str]:
        api_key = self._get_api_key(provider)
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if provider == "opencode_go":
            headers["x-opencode-session"] = session_id or self._default_session_id
        elif provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/ttc-coding-study"
            headers["X-Title"] = "ttc-coding-study"
        return headers

    def _build_payload(
        self,
        *,
        model: ModelSpec,
        api_model: str,
        provider_used: str,
        messages: List[Dict[str, Any]],
        temperature: Optional[float],
        reasoning_effort: Optional[str],
        seed: Optional[int],
        extra_body: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # Intentionally NEVER set max_tokens or max_completion_tokens (no artificial cap).
        payload: Dict[str, Any] = {
            "model": api_model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if seed is not None:
            payload["seed"] = seed

        effort = reasoning_effort.strip() if isinstance(reasoning_effort, str) else None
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
            payload.setdefault("provider", {"sort": "price"})

        if extra_body:
            payload.update(extra_body)

        return payload

    def _compute_backoff(self, attempt: int, retry_after_header: Optional[str] = None) -> float:
        if retry_after_header:
            try:
                val = float(retry_after_header.strip())
                if val > 0:
                    return min(val, self.max_backoff_s)
            except ValueError:
                pass
        exp = self.base_backoff_s * (2 ** attempt)
        jitter = random.uniform(0.0, 0.35 * exp)
        return min(exp + jitter, self.max_backoff_s)

    async def _send_with_retries(
        self,
        *,
        model: ModelSpec,
        provider_used: str,
        api_model: str,
        is_fallback: bool,
        messages: List[Dict[str, Any]],
        temperature: Optional[float],
        reasoning_effort: Optional[str],
        session_id: Optional[str],
        seed: Optional[int],
        extra_body: Optional[Dict[str, Any]],
    ) -> ChatResult:
        is_paid_or = _is_openrouter_paid_model(model, api_model, is_fallback)
        url = f"{self._base_urls[provider_used]}/chat/completions"
        payload = self._build_payload(
            model=model,
            api_model=api_model,
            provider_used=provider_used,
            messages=messages,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            seed=seed,
            extra_body=extra_body,
        )
        headers = self._build_headers(provider_used, session_id)
        sem = self._get_semaphore(provider_used)

        use_stream = (
            provider_used in ("redivo", "openrouter", "darkbloom", "local_mlx", "local_llama", "modal_vllm")
            and "stream" not in payload
        )
        req_payload = (
            {**payload, "stream": True, "stream_options": {"include_usage": True}}
            if use_stream
            else payload
        )

        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            resp_status = 0
            resp_headers: Mapping[str, str] = {}
            resp_text = ""
            data: Any = None

            async with sem:
                if is_paid_or:
                    await self.spend_tracker.check_openrouter_budget(
                        self.max_openrouter_spend_usd,
                        model_id=model.id,
                        api_model=api_model,
                    )

                if provider_used == "darkbloom":
                    async with self._darkbloom_pace_lock:
                        now_p = time.perf_counter()
                        wait_p = (self._darkbloom_last_ts + 0.45) - now_p
                        if wait_p > 0:
                            await asyncio.sleep(wait_p)
                        self._darkbloom_last_ts = time.perf_counter()

                t0 = time.perf_counter()
                try:
                    if use_stream:
                        async with self._client.stream(
                            "POST", url, headers=headers, json=req_payload
                        ) as resp:
                            resp_status = resp.status_code
                            resp_headers = dict(resp.headers)
                            if resp_status < 200 or resp_status >= 300:
                                raw_bytes = await resp.aread()
                                resp_text = raw_bytes.decode("utf-8", errors="replace")
                            else:
                                content_parts: List[str] = []
                                reasoning_parts: List[str] = []
                                req_id = ""
                                ret_model = ""
                                finish_reason = ""
                                last_usage: Optional[Dict[str, Any]] = None
                                sse_error: Optional[Any] = None
                                raw_lines: List[str] = []
                                wall_cap_s = (
                                    3600.0
                                    if provider_used in ("local_mlx", "local_llama", "modal_vllm")
                                    else (300.0 if provider_used in ("openrouter", "darkbloom") else min(self.timeout_s, 720.0))
                                )
                                idle_cap_s = (
                                    180.0
                                    if provider_used in ("local_mlx", "local_llama", "modal_vllm")
                                    else (90.0 if provider_used in ("openrouter", "darkbloom") else 120.0)
                                )
                                ttft_cap_s = 240.0 if provider_used in ("openrouter", "darkbloom") else wall_cap_s
                                wall_deadline = t0 + wall_cap_s
                                saw_data = False
                                last_data_ts = t0
                                aiter = resp.aiter_lines().__aiter__()
                                while True:
                                    now = time.perf_counter()
                                    rem_wall = wall_deadline - now
                                    if rem_wall <= 0:
                                        if saw_data and (content_parts or reasoning_parts):
                                            logger.warning(
                                                "SSE wall-clock cap (%.0fs) reached on %s/%s with %d content / %d reasoning chars; stopping cleanly without retry",
                                                wall_cap_s,
                                                provider_used,
                                                api_model,
                                                sum(len(x) for x in content_parts),
                                                sum(len(x) for x in reasoning_parts),
                                            )
                                            finish_reason = "length"
                                            break
                                        raise httpx.ReadTimeout(
                                            f"SSE overall wall-clock timeout ({wall_cap_s:.0f}s) on {provider_used}/{api_model}"
                                        )
                                    if saw_data:
                                        rem_idle = (last_data_ts + idle_cap_s) - now
                                        if rem_idle <= 0:
                                            raise httpx.ReadTimeout(
                                                f"SSE mid-stream stall (>{idle_cap_s:.0f}s since last data) on {provider_used}/{api_model}"
                                            )
                                        step_timeout = min(rem_wall, rem_idle)
                                    else:
                                        rem_ttft = (t0 + ttft_cap_s) - now
                                        if rem_ttft <= 0:
                                            raise httpx.ReadTimeout(
                                                f"SSE first-token timeout (>{ttft_cap_s:.0f}s) on {provider_used}/{api_model}"
                                            )
                                        step_timeout = min(rem_wall, rem_ttft)
                                    try:
                                        line = await asyncio.wait_for(
                                            aiter.__anext__(), timeout=max(0.5, step_timeout)
                                        )
                                    except StopAsyncIteration:
                                        break
                                    except asyncio.TimeoutError as te:
                                        if (
                                            time.perf_counter() >= wall_deadline - 1.0
                                            and saw_data
                                            and (content_parts or reasoning_parts)
                                        ):
                                            logger.warning(
                                                "SSE wall-clock cap (%.0fs) reached on %s/%s during wait; stopping cleanly without retry",
                                                wall_cap_s,
                                                provider_used,
                                                api_model,
                                            )
                                            finish_reason = "length"
                                            break
                                        raise httpx.ReadTimeout(
                                            f"SSE stream timed out after {time.perf_counter() - t0:.1f}s on {provider_used}/{api_model}"
                                        ) from te
                                    s = line.strip()
                                    if not s or s.startswith(":"):
                                        continue
                                    if s.startswith("data:"):
                                        saw_data = True
                                        last_data_ts = time.perf_counter()
                                        payload_str = s[5:].strip()
                                        if payload_str == "[DONE]":
                                            break
                                        try:
                                            chunk = json.loads(payload_str)
                                        except ValueError:
                                            raw_lines.append(payload_str[:200])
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
                                        if isinstance(ch_list, list) and ch_list:
                                            ch0 = ch_list[0] if isinstance(ch_list[0], dict) else {}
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
                                if sse_error is not None and not content_parts and not reasoning_parts:
                                    data = {"error": sse_error}
                                else:
                                    msg_obj: Dict[str, Any] = {
                                        "role": "assistant",
                                        "content": "".join(content_parts),
                                    }
                                    if reasoning_parts:
                                        msg_obj["reasoning_content"] = "".join(reasoning_parts)
                                    data = {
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
                                    if raw_lines and not content_parts and not reasoning_parts:
                                        resp_text = "\n".join(raw_lines)
                        latency_s = time.perf_counter() - t0
                    else:
                        resp = await self._client.post(url, headers=headers, json=req_payload)
                        latency_s = time.perf_counter() - t0
                        resp_status = resp.status_code
                        resp_headers = resp.headers
                        resp_text = resp.text
                except (
                    httpx.TimeoutException,
                    httpx.ConnectError,
                    httpx.ReadError,
                    httpx.WriteError,
                    httpx.RemoteProtocolError,
                    httpx.PoolTimeout,
                ) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        wait_s = self._compute_backoff(attempt)
                        logger.warning(
                            "Transient network error on %s (%s) attempt %d/%d: %s; retrying in %.1fs",
                            provider_used,
                            api_model,
                            attempt + 1,
                            self.max_retries + 1,
                            type(exc).__name__,
                            wait_s,
                        )
                        await asyncio.sleep(wait_s)
                        continue
                    raise ProviderError(
                        f"Network failure calling {provider_used}/{api_model} after {attempt + 1} attempts: {exc}"
                    ) from exc

            is_in_flight_402 = (
                resp_status == 402 and "in_flight_budget_exhausted" in resp_text
            )
            if resp_status in RETRYABLE_STATUS_CODES or is_in_flight_402:
                snippet = resp_text[:500]
                last_exc = APIStatusError(
                    f"HTTP {resp_status} from {provider_used}/{api_model}: {snippet}",
                    status_code=resp_status,
                    provider=provider_used,
                    api_model=api_model,
                    response_text=snippet,
                )
                if attempt < self.max_retries:
                    if is_in_flight_402:
                        wait_s = min(20.0, 4.0 * (attempt + 1) + random.uniform(0.5, 3.0))
                    else:
                        wait_s = self._compute_backoff(attempt, resp_headers.get("retry-after"))
                    logger.warning(
                        "Retryable HTTP %d from %s/%s (attempt %d/%d); sleeping %.1fs",
                        resp_status,
                        provider_used,
                        api_model,
                        attempt + 1,
                        self.max_retries + 1,
                        wait_s,
                    )
                    await asyncio.sleep(wait_s)
                    continue
                raise last_exc

            if resp_status < 200 or resp_status >= 300:
                snippet = resp_text[:800]
                raise APIStatusError(
                    f"HTTP {resp_status} from {provider_used}/{api_model}: {snippet}",
                    status_code=resp_status,
                    provider=provider_used,
                    api_model=api_model,
                    response_text=snippet,
                )

            if not use_stream:
                try:
                    data = json.loads(resp_text)
                except ValueError as exc:
                    snippet = resp_text[:500]
                    last_exc = APIStatusError(
                        f"Invalid JSON from {provider_used}/{api_model}: {snippet}",
                        status_code=resp_status,
                        provider=provider_used,
                        api_model=api_model,
                        response_text=snippet,
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(self._compute_backoff(attempt))
                        continue
                    raise last_exc from exc

            # Handle gateways (notably OpenRouter) that can return HTTP 200 with {"error": {...}}
            if isinstance(data, dict) and data.get("error") and not data.get("choices"):
                err_obj = data["error"]
                err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                err_msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                numeric_code = _as_int(err_code, default=0)
                last_exc = APIStatusError(
                    f"API error payload from {provider_used}/{api_model} (code={err_code}): {err_msg}",
                    status_code=numeric_code or resp_status,
                    provider=provider_used,
                    api_model=api_model,
                    response_text=str(err_obj)[:500],
                )
                if numeric_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(self._compute_backoff(attempt))
                    continue
                raise last_exc

            choices = data.get("choices") if isinstance(data, dict) else None
            if not isinstance(choices, list) or not choices:
                snippet = json.dumps(data)[:500]
                last_exc = APIStatusError(
                    f"Empty choices in response from {provider_used}/{api_model}: {snippet}",
                    status_code=resp_status,
                    provider=provider_used,
                    api_model=api_model,
                    response_text=snippet,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(self._compute_backoff(attempt))
                    continue
                raise last_exc

            choice = choices[0] if isinstance(choices[0], Mapping) else {}
            message = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
            content, reasoning_text = _extract_content_and_reasoning(message)
            finish_reason = str(choice.get("finish_reason") or "")
            api_model_returned = str(data.get("model") or api_model)
            request_id = str(
                data.get("id")
                or resp_headers.get("x-request-id")
                or resp_headers.get("x-correlation-id")
                or ""
            )

            usage = _parse_usage_stats(
                model=model,
                data=data,
                headers=resp_headers,
                latency_s=latency_s,
                provider_used=provider_used,
                is_paid_openrouter_call=is_paid_or,
            )

            await self.spend_tracker.record_usage(
                model_id=model.id,
                provider_used=provider_used,
                usage=usage,
                counts_toward_openrouter_cap=(provider_used == "openrouter"),
            )

            return ChatResult(
                content=content,
                reasoning_text=reasoning_text,
                finish_reason=finish_reason,
                api_model_returned=api_model_returned,
                request_id=request_id,
                usage=usage,
                raw_response=data if isinstance(data, dict) else {},
                used_fallback_model=is_fallback,
                api_model_requested=api_model,
                provider_used=provider_used,
                retries=attempt,
            )

        assert last_exc is not None
        raise last_exc

    async def chat(
        self,
        model: ModelSpec,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.7,
        reasoning_effort: Optional[str] = None,
        session_id: Optional[str] = None,
        seed: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> ChatResult:
        """Issue an async chat completion with telemetry, retries, fallback, and OpenRouter kill-switch."""
        if self._closed:
            raise ProviderError("ProviderClient has been closed.")

        provider_used = model.provider
        api_model = model.api_model

        # Optional routing of OpenCode Go models through Redivo AI (opencode-go/<id>)
        if model.provider == "opencode_go" and self.route_opencode_go_via_redivo:
            provider_used = "redivo"
            if not api_model.startswith("opencode-go/"):
                api_model = f"opencode-go/{api_model}"

        try:
            return await self._send_with_retries(
                model=model,
                provider_used=provider_used,
                api_model=api_model,
                is_fallback=False,
                messages=messages,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                session_id=session_id,
                seed=seed,
                extra_body=extra_body,
            )
        except BudgetExceededError:
            raise
        except (APIStatusError, ProviderError) as primary_exc:
            status_code = getattr(primary_exc, "status_code", None)

            # 1) OpenCode Go -> Redivo AI fallback if explicitly enabled via flag/env
            if (
                model.provider == "opencode_go"
                and provider_used == "opencode_go"
                and self.opencode_go_fallback_redivo
                and (status_code is None or status_code in FALLBACK_TRIGGER_STATUS_CODES)
            ):
                redivo_model = (
                    model.api_model
                    if model.api_model.startswith("opencode-go/")
                    else f"opencode-go/{model.api_model}"
                )
                logger.warning(
                    "OpenCode Go primary call failed for %s (%s); falling back to Redivo route %s",
                    model.id,
                    primary_exc,
                    redivo_model,
                )
                return await self._send_with_retries(
                    model=model,
                    provider_used="redivo",
                    api_model=redivo_model,
                    is_fallback=True,
                    messages=messages,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    session_id=session_id,
                    seed=seed,
                    extra_body=extra_body,
                )

            # 2) Model-configured fallback_api_model (e.g. OpenRouter :free -> paid or :tee -> standard)
            if model.fallback_api_model and (
                status_code is None or status_code in FALLBACK_TRIGGER_STATUS_CODES
            ):
                fallback_is_paid = _is_openrouter_paid_model(
                    model, model.fallback_api_model, is_fallback=True
                )
                if fallback_is_paid and not self.allow_paid_fallback:
                    raise
                logger.warning(
                    "Primary model %s (%s) failed (%s); trying fallback_api_model=%s (paid=%s)",
                    model.id,
                    api_model,
                    primary_exc,
                    model.fallback_api_model,
                    fallback_is_paid,
                )
                return await self._send_with_retries(
                    model=model,
                    provider_used=provider_used,
                    api_model=model.fallback_api_model,
                    is_fallback=True,
                    messages=messages,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    session_id=session_id,
                    seed=seed,
                    extra_body=extra_body,
                )

            raise
