"""Shared data schemas with comprehensive VKR-grade telemetry for all experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelSpec:
    id: str
    provider: str  # "redivo" | "opencode_go" | "openrouter"
    api_model: str
    stage: int  # 1, 2, or 3
    weight_class: str
    total_params_b: Optional[float] = None
    active_params_b: Optional[float] = None
    active_params_prefill_b: Optional[float] = None  # e.g., DeepSeek V4.1 Flash CED: 8B in / 16B out
    list_in_per_m: float = 0.0
    list_out_per_m: float = 0.0
    list_cache_per_m: Optional[float] = None
    promo_free: bool = False
    is_large_ref: bool = False
    min_effort: Optional[str] = None
    max_effort: Optional[str] = None
    effort_style: str = "openai"  # "openai" | "openrouter_reasoning" | "none"
    actual_paid_openrouter: bool = False
    fallback_api_model: Optional[str] = None
    notes: str = ""

    def compute_list_cost(
        self, prompt_tokens: int, cached_tokens: int, completion_tokens: int
    ) -> float:
        uncached_in = max(0, prompt_tokens - cached_tokens)
        cache_rate = (
            self.list_cache_per_m
            if self.list_cache_per_m is not None
            else self.list_in_per_m * 0.1
        )
        return (
            uncached_in * self.list_in_per_m
            + cached_tokens * cache_rate
            + completion_tokens * self.list_out_per_m
        ) / 1_000_000.0

    def compute_active_flops(
        self, prompt_tokens: int, completion_tokens: int
    ) -> Optional[float]:
        if self.active_params_b is None:
            return None
        in_b = (
            self.active_params_prefill_b
            if self.active_params_prefill_b is not None
            else self.active_params_b
        )
        out_b = self.active_params_b
        # Standard 2 * N_active * tokens FLOP approximation
        return 2.0 * (in_b * 1e9 * prompt_tokens + out_b * 1e9 * completion_tokens)


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    prefix_cache_hit_rate: float = 0.0
    latency_s: float = 0.0
    list_cost_usd: float = 0.0
    actual_spend_usd: float = 0.0
    provider_reported_cost_usd: Optional[float] = None
    active_flops: Optional[float] = None
    raw_usage: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestRunResult:
    passed_all: bool = False
    pass_rate: float = 0.0
    per_test: List[bool] = field(default_factory=list)
    per_test_durations_ms: List[float] = field(default_factory=list)
    per_test_errors: List[str] = field(default_factory=list)
    exec_tag: str = "wrong_output"  # ok | syntax_error | runtime_error | timeout | wrong_output | tool_format_error
    error_summary: str = ""
    first_fail_detail: str = ""
    stdout: str = ""
    stderr: str = ""
    outputs: List[str] = field(default_factory=list)


@dataclass
class TaskItem:
    task_id: str
    benchmark: str
    tier: int
    prompt: str
    task_type: str  # "function" | "stdin_stdout" | "harbor"
    entry_point: Optional[str] = None
    starter_code: str = ""
    visible_tests: List[Dict[str, Any]] = field(default_factory=list)
    hidden_tests: List[Dict[str, Any]] = field(default_factory=list)
    reference_solution: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    task_id: str
    benchmark: str
    tier: int
    model_id: str
    provider: str
    reasoning_effort: str
    mode: str  # "parallel" | "repair" | "prompt_div"
    attempt_idx: int
    turn_idx: int
    temperature: float
    code_or_patch: str
    raw_response: str
    reasoning_text: str
    usage: UsageStats
    visible: TestRunResult
    hidden: TestRunResult
    timestamp: str
    # Rich VKR-grade telemetry
    prompt_template_id: str = "default"
    messages: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    api_model_returned: str = ""
    request_id: str = ""
    seed: Optional[int] = None
    # For multi-turn / repair / Harbor-Pier: per-turn traces & git diff snapshots
    turn_history: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AttemptRecord":
        d = dict(d)
        d["usage"] = UsageStats(**d["usage"])
        d["visible"] = TestRunResult(**d["visible"])
        d["hidden"] = TestRunResult(**d["hidden"])
        return cls(**d)


@dataclass
class SelectorRecord:
    task_id: str
    benchmark: str
    tier: int
    generator_model_id: str
    generator_effort: str
    verifier_model_id: str  # same as generator (self) or "gpt-6-luna" (fixed)
    selector_type: str  # "synthetic_tests" | "listwise_rerank"
    generated_tests: List[Dict[str, Any]] = field(default_factory=list)
    # matrix[cand_idx][test_idx] -> {"passed": bool, "output": str, "error": str, "duration_ms": float}
    candidate_test_matrix: List[List[Dict[str, Any]]] = field(default_factory=list)
    rerank_candidate_indices: List[int] = field(default_factory=list)
    rerank_presented_order: List[int] = field(default_factory=list)
    rerank_chosen_cand_idx: Optional[int] = None
    rerank_rationale: str = ""
    raw_prompt_messages: List[Dict[str, Any]] = field(default_factory=list)
    raw_response: str = ""
    reasoning_text: str = ""
    finish_reason: str = ""
    api_model_returned: str = ""
    request_id: str = ""
    usage: UsageStats = field(default_factory=UsageStats)
    timestamp: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
