"""End-to-end mocked pipeline test covering all runners, selectors, cost projector,
offline evaluator, Layer 1/2 error judge + confident consensus, and all 6 publication figures.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from ttc_study.analysis.evaluate_offline import (
    _select_codet_subset,
    _select_input_cluster_subset,
    evaluate_all,
    evaluate_parallel_task,
    export_analysis,
)
from ttc_study.analysis.label_errors import (
    compute_confident_consensus,
    compute_error_survival,
    derive_layer1_tag,
    export_error_analysis,
    is_false_pass,
    label_attempts_async,
)
from ttc_study.analysis.make_figures import generate_all_figures
from ttc_study.providers import BudgetExceededError, ChatResult, load_benchmarks, load_models
from ttc_study.runners._io_compat import (
    append_jsonl,
    load_attempts_dir,
    load_selectors_dir,
    run_jsonl_path,
    utc_now_iso,
)
from ttc_study.runners.cost_projector import format_projection_report, project_costs
from ttc_study.runners.prompts import (
    PROMPT_DIVERSITY_ORDER,
    PROMPT_DIVERSITY_TEMPLATES,
    build_coding_messages,
    build_listwise_rerank_messages,
    build_repair_followup_message,
    build_synthetic_test_messages,
    parse_listwise_rerank_response,
    parse_synthetic_tests_response,
    select_template_id,
)
from ttc_study.runners.run_parallel import run_parallel_matrix
from ttc_study.runners.run_repair import run_repair_matrix
from ttc_study.runners.run_selectors import run_selectors_pipeline
from ttc_study.sandbox import (
    extract_python_code,
    run_function_tests,
    run_stdin_stdout_tests,
    run_synthetic_tests_matrix,
)
from ttc_study.schemas import (
    AttemptRecord,
    ModelSpec,
    TaskItem,
    TestRunResult as RunResult,
    UsageStats,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_YAML = PROJECT_ROOT / "configs" / "models.yaml"
BENCHMARKS_YAML = PROJECT_ROOT / "configs" / "benchmarks.yaml"


# ---------------------------------------------------------------------------
# Synthetic benchmark tasks & deterministic mock evaluator
# ---------------------------------------------------------------------------


def make_mock_tasks() -> Dict[str, List[TaskItem]]:
    return {
        "evalplus": [
            TaskItem(
                task_id="ep_add_abs",
                benchmark="evalplus",
                tier=0,
                prompt=(
                    "Write a function `solve(nums)` that returns the sum of absolute values "
                    "of all integers in `nums`. Return 0 for empty list."
                ),
                task_type="function",
                entry_point="solve",
                starter_code="def solve(nums: list[int]) -> int:\n",
                visible_tests=[
                    {"kind": "call", "args": [[1, 2, 3]], "expected": 6, "name": "vis_1"},
                    {"kind": "call", "args": [[0, 5]], "expected": 5, "name": "vis_2"},
                ],
                hidden_tests=[
                    {"kind": "call", "args": [[1, 2, 3]], "expected": 6, "name": "hid_1"},
                    {"kind": "call", "args": [[-1, -2, 3]], "expected": 6, "name": "hid_2"},
                    {"kind": "call", "args": [[]], "expected": 0, "name": "hid_3"},
                ],
            ),
            TaskItem(
                task_id="ep_max_even",
                benchmark="evalplus",
                tier=0,
                prompt=(
                    "Write a function `max_even(nums)` returning the largest even integer in `nums`, "
                    "or -1 if no even integer exists."
                ),
                task_type="function",
                entry_point="max_even",
                starter_code="def max_even(nums: list[int]) -> int:\n",
                visible_tests=[
                    {"kind": "call", "args": [[1, 2, 4]], "expected": 4, "name": "vis_1"},
                    {"kind": "call", "args": [[3, 6, 2]], "expected": 6, "name": "vis_2"},
                ],
                hidden_tests=[
                    {"kind": "call", "args": [[1, 2, 4]], "expected": 4, "name": "hid_1"},
                    {"kind": "call", "args": [[1, 3, 5]], "expected": -1, "name": "hid_2"},
                    {"kind": "call", "args": [[-4, -2]], "expected": -2, "name": "hid_3"},
                ],
            ),
        ],
        "atcoder_2026": [
            TaskItem(
                task_id="abc_double_sum",
                benchmark="atcoder_2026",
                tier=1,
                prompt="Read two integers A and B from stdin and print 2 * (A + B).",
                task_type="stdin_stdout",
                entry_point=None,
                starter_code="",
                visible_tests=[
                    {"name": "sample_1", "input": "2 3\n", "output": "10\n"},
                    {"name": "sample_2", "input": "0 5\n", "output": "10\n"},
                ],
                hidden_tests=[
                    {"name": "judge_1", "input": "2 3\n", "output": "10\n"},
                    {"name": "judge_2", "input": "-4 1\n", "output": "-6\n"},
                    {"name": "judge_3", "input": "1000 2000\n", "output": "6000\n"},
                ],
            ),
        ],
        "bigcodebench_hard": [
            TaskItem(
                task_id="bcb_norm",
                benchmark="bigcodebench_hard",
                tier=2,
                prompt="Write `norm_words(s)` that lowercases `s`, strips punctuation, and returns sorted unique words.",
                task_type="function",
                entry_point="norm_words",
                starter_code="def norm_words(s: str) -> list[str]:\n",
                visible_tests=[
                    {"kind": "call", "args": ["Hello hello world"], "expected": ["hello", "world"], "name": "v1"},
                    {"kind": "call", "args": ["B a"], "expected": ["a", "b"], "name": "v2"},
                ],
                hidden_tests=[
                    {"kind": "call", "args": ["Hello, world!"], "expected": ["hello", "world"], "name": "h1"},
                    {"kind": "call", "args": [""], "expected": [], "name": "h2"},
                ],
            ),
        ],
    }


def eval_mock_candidate(task: TaskItem, code: str, split: str = "visible") -> RunResult:
    tests = task.visible_tests if split == "visible" else task.hidden_tests
    if task.task_type == "stdin_stdout":
        return run_stdin_stdout_tests(code, tests, timeout_s=3.0)
    return run_function_tests(code, tests, entry_point=task.entry_point, timeout_s=3.0)


# ---------------------------------------------------------------------------
# Deterministic Mock ProviderClient
# ---------------------------------------------------------------------------


class MockProviderClient:
    """Simulates Redivo, OpenCode Go, and OpenRouter responses with realistic telemetry."""

    def __init__(self, fail_budget_after: Optional[int] = None) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.fail_budget_after = fail_budget_after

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
        call_idx = len(self.calls)
        if self.fail_budget_after is not None and call_idx >= self.fail_budget_after:
            raise BudgetExceededError("Mock OpenRouter budget cap reached")

        self.calls.append(
            {
                "model_id": model.id,
                "effort": reasoning_effort,
                "temperature": temperature,
                "session_id": session_id,
                "n_messages": len(messages),
            }
        )

        sys_text = str(messages[0].get("content", "")) if messages else ""
        user_text = str(messages[-1].get("content", "")) if messages else ""
        full_text = "\n".join(str(m.get("content", "")) for m in messages)

        # Simulate prefix caching on multi-turn repair
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4 + 80
        cached_tokens = int(prompt_tokens * 0.65) if len(messages) > 2 else 0
        is_max = (reasoning_effort or "") in ("max", "high", "xhigh")
        reasoning_tokens = 260 if is_max else 40
        completion_tokens = reasoning_tokens + 140
        latency_s = 1.8 if model.is_large_ref else (0.9 if is_max else 0.35)

        list_cost = model.compute_list_cost(prompt_tokens, cached_tokens, completion_tokens)
        actual_spend = list_cost if model.actual_paid_openrouter else 0.0
        flops = model.compute_active_flops(prompt_tokens, completion_tokens)

        usage = UsageStats(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prefix_cache_hit_rate=(cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
            latency_s=latency_s,
            list_cost_usd=list_cost,
            actual_spend_usd=actual_spend,
            active_flops=flops,
            raw_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        )

        # Route by prompt type:
        # 1. Error judge (Layer 2)
        if "root-cause error taxonomy labeling" in sys_text:
            if "sum(nums)" in user_text:
                content = (
                    '```json\n{"label": "misunderstanding_specification", '
                    '"confidence": 0.95, '
                    '"evidence": "Candidate summed raw values instead of absolute values."}\n```'
                )
            else:
                content = (
                    '```json\n{"label": "incorrect_logic", '
                    '"confidence": 0.88, '
                    '"evidence": "Algorithmic branch fails on negative or empty boundary."}\n```'
                )
            return self._wrap(model, content, usage, call_idx)

        # 2. Listwise LLM reranker
        if "listwise reranker" in sys_text.lower():
            # Pick the candidate containing the truly correct implementation if visible in prompt!
            chosen = "A"
            for section in user_text.split("### Candidate ")[1:]:
                lbl = section.split("\n", 1)[0].strip()
                if any(
                    good in section
                    for good in ("abs(x)", "return max(evens)", "2 * (a + b)", "re.sub")
                ):
                    chosen = lbl
                    break
            content = json.dumps(
                {
                    "chosen_label": chosen,
                    "rationale": f"Candidate {chosen} handles negative and edge cases properly.",
                }
            )
            return self._wrap(model, content, usage, call_idx)

        # 3. Synthetic test generator
        if "adversarial" in sys_text.lower() and "tests" in user_text.lower():
            if "abc_double_sum" in (session_id or "") or "2 * (A + B)" in full_text:
                payload = {
                    "tests": [
                        {"name": "neg_pair", "input": "-3 1\n", "expected": "-4\n"},
                        {"name": "zeros", "input": "0 0\n", "expected": "0\n"},
                        {"name": "both_neg", "input": "-5 -5\n", "expected": "-20\n"},
                    ]
                }
            elif "max_even" in full_text:
                payload = {
                    "tests": [
                        {
                            "name": "all_odd",
                            "input": "max_even([1, 3, 5])",
                            "expected": "-1",
                            "assert_code": "assert max_even([1, 3, 5]) == -1",
                        },
                        {
                            "name": "neg_evens",
                            "input": "max_even([-6, -2])",
                            "expected": "-2",
                            "assert_code": "assert max_even([-6, -2]) == -2",
                        },
                    ]
                }
            elif "norm_words" in full_text:
                payload = {
                    "tests": [
                        {
                            "name": "punct",
                            "input": "norm_words('Hi, hi!')",
                            "expected": "['hi']",
                            "assert_code": "assert norm_words('Hi, hi!') == ['hi']",
                        },
                    ]
                }
            else:
                payload = {
                    "tests": [
                        {
                            "name": "negatives",
                            "input": "solve([-2, 3, -1])",
                            "expected": "6",
                            "assert_code": "assert solve([-2, 3, -1]) == 6",
                        },
                        {
                            "name": "empty",
                            "input": "solve([])",
                            "expected": "0",
                            "assert_code": "assert solve([]) == 0",
                        },
                    ]
                }
            return self._wrap(model, f"```json\n{json.dumps(payload)}\n```", usage, call_idx)

        # 4. Coding generation & Sequential Self-Repair
        att_num = 0
        if session_id and session_id.startswith("par-"):
            try:
                att_num = int(session_id.rsplit("-", 1)[-1])
            except ValueError:
                att_num = call_idx
        turn_num = (len(messages) - 2) // 2

        code = self._generate_code(model, full_text, att_num, turn_num, is_max)
        content = f"Here is the solution:\n```python\n{code}\n```"
        return self._wrap(model, content, usage, call_idx)

    def _wrap(self, model: ModelSpec, content: str, usage: UsageStats, idx: int) -> ChatResult:
        return ChatResult(
            content=content,
            reasoning_text=f"Mock reasoning trace #{idx} for {model.id}",
            finish_reason="stop",
            api_model_returned=model.api_model,
            request_id=f"req_mock_{idx:05d}",
            usage=usage,
            raw_response={"id": f"req_mock_{idx:05d}", "choices": [{"finish_reason": "stop"}]},
            used_fallback_model=False,
            api_model_requested=model.api_model,
            provider_used=model.provider,
            retries=0,
        )

    def _generate_code(
        self, model: ModelSpec, full_text: str, att_num: int, turn_num: int, is_max: bool
    ) -> str:
        # Large ref Sol solves everything cleanly on N=1
        if model.is_large_ref:
            if "2 * (A + B)" in full_text:
                return "a, b = map(int, input().split())\nprint(2 * (a + b))"
            if "max_even" in full_text:
                return (
                    "def max_even(nums: list[int]) -> int:\n"
                    "    evens = [x for x in nums if x % 2 == 0]\n"
                    "    return max(evens) if evens else -1\n"
                )
            if "norm_words" in full_text:
                return (
                    "import re\n"
                    "def norm_words(s: str) -> list[str]:\n"
                    "    words = re.sub(r'[^a-zA-Z0-9\\s]', '', s).lower().split()\n"
                    "    return sorted(set(words))\n"
                )
            return "def solve(nums: list[int]) -> int:\n    return sum(abs(x) for x in nums)\n"

        # Task 1: ep_add_abs -> mix of false-pass spec misread (`sum(nums)`) + correct (`sum(abs(x))`) + syntax
        if "def solve(nums" in full_text:
            # Repair mode: turn 0 fails visible, turn 1 passes visible (false-pass) or correct!
            if "repair turn" in full_text or turn_num > 0:
                if turn_num == 1:
                    return "def solve(nums: list[int]) -> int:\n    return sum(abs(x) for x in nums)\n"
                return "def solve(nums: list[int]) -> int:\n    return sum(nums) + 99\n"
            if att_num == 0 and not is_max:
                return "def solve(nums: list[int]) -> int:\n    return sum(nums) + 1\n"  # fails visible
            if att_num in (1, 2, 3):
                # Passes visible ([1,2,3], [0,5]) -> FALSE-PASS spec misread (consensus on sum(nums))!
                return "def solve(nums: list[int]) -> int:\n    return sum(nums)\n"
            if att_num == 4:
                return "def solve(nums:\n    return ???\n"  # syntax_error
            return "def solve(nums: list[int]) -> int:\n    return sum(abs(x) for x in nums)\n"

        # Task 2: ep_max_even -> scattered incorrect_logic bugs vs correct
        if "max_even" in full_text:
            if turn_num >= 2:
                return (
                    "def max_even(nums: list[int]) -> int:\n"
                    "    evens = [x for x in nums if x % 2 == 0]\n"
                    "    return max(evens) if evens else -1\n"
                )
            if att_num == 0:
                return "def max_even(nums: list[int]) -> int:\n    return max(nums)\n"  # logic bug 1
            if att_num == 1:
                return (
                    "def max_even(nums: list[int]) -> int:\n"
                    "    evens = [x for x in nums if x % 2 == 0]\n"
                    "    return max(evens) if evens else 0\n"  # logic bug 2 (0 instead of -1)
                )
            if att_num == 2:
                return (
                    "def max_even(nums: list[int]) -> int:\n"
                    "    evens = [x for x in nums if x % 2 == 0 and x > 0]\n"
                    "    return max(evens) if evens else -1\n"  # logic bug 3 (fails negatives)
                )
            if att_num == 3:
                return "def max_even(nums: list[int]) -> int:\n    return nums[0] // 0\n"  # runtime_error
            return (
                "def max_even(nums: list[int]) -> int:\n"
                "    evens = [x for x in nums if x % 2 == 0]\n"
                "    return max(evens) if evens else -1\n"
            )

        # Task 3: abc_double_sum (stdin_stdout)
        if "2 * (A + B)" in full_text:
            if turn_num >= 1 or att_num >= 3 or is_max:
                return "a, b = map(int, input().split())\nprint(2 * (a + b))"
            if att_num == 0:
                return "a, b = map(int, input().split())\nprint(a + b)"
            return "a, b = map(int, input().split())\nprint(abs(2 * (a + b)))"  # false-pass on positive samples!

        # Task 4: bcb_norm
        if turn_num >= 1 or att_num >= 4 or is_max:
            return (
                "import re\n"
                "def norm_words(s: str) -> list[str]:\n"
                "    words = re.sub(r'[^a-zA-Z0-9\\s]', '', s).lower().split()\n"
                "    return sorted(set(words))\n"
            )
        return (
            "def norm_words(s: str) -> list[str]:\n"
            "    return sorted(set(s.lower().split()))\n"  # false-pass (no punct stripping)
        )


# ---------------------------------------------------------------------------
# Unit & End-to-End Tests
# ---------------------------------------------------------------------------


def test_prompts_and_parsers() -> None:
    tasks = make_mock_tasks()
    ep_task = tasks["evalplus"][0]
    ac_task = tasks["atcoder_2026"][0]

    assert len(PROMPT_DIVERSITY_TEMPLATES) == 4
    assert [select_template_id(i, prompt_div=True) for i in range(4)] == list(
        PROMPT_DIVERSITY_ORDER
    )
    assert select_template_id(3, prompt_div=False) == "default"

    for tpl in PROMPT_DIVERSITY_ORDER:
        m_fn = build_coding_messages(ep_task, template_id=tpl)
        assert len(m_fn) == 2 and m_fn[0]["role"] == "system" and m_fn[1]["role"] == "user"
        assert "solve" in m_fn[1]["content"]
        m_io = build_coding_messages(ac_task, template_id=tpl)
        assert "stdin" in m_io[0]["content"].lower()

    fail_vis = RunResult(
        passed_all=False,
        pass_rate=0.5,
        per_test=[True, False],
        exec_tag="wrong_output",
        first_fail_detail="Input: [0, 5], Expected: 5, Actual: 6",
    )
    rep_msg = build_repair_followup_message(ep_task, fail_vis, turn_idx=1)
    assert rep_msg["role"] == "user"
    assert "repair turn 1" in rep_msg["content"]
    assert "Actual: 6" in rep_msg["content"]

    syn_msgs = build_synthetic_test_messages(ep_task, num_tests=8)
    assert len(syn_msgs) == 2
    parsed_syn = parse_synthetic_tests_response(
        '```json\n{"tests": [{"name": "t1", "input": "solve([-1])", "expected": "1", "assert_code": "assert solve([-1]) == 1"}]}\n```',
        task_type="function",
    )
    assert len(parsed_syn) == 1
    assert parsed_syn[0]["assert_code"] == "assert solve([-1]) == 1"

    cands = [
        {"code_or_patch": "def solve(x): return sum(x)", "visible": fail_vis},
        {"code_or_patch": "def solve(x): return sum(abs(i) for i in x)", "visible": fail_vis},
    ]
    rer_msgs, labels = build_listwise_rerank_messages(ep_task, cands, presented_order=[1, 0])
    assert labels == ["A", "B"]
    chosen_orig, rat = parse_listwise_rerank_response(
        '{"chosen_label": "Candidate A", "rationale": "Uses abs()"}',
        labels=labels,
        presented_order=[1, 0],
    )
    assert chosen_orig == 1
    assert "abs" in rat


def test_input_only_clustering_ignores_wrong_expected_outputs() -> None:
    """Verify Input-Only Clustering picks the majority behavioral cluster even when
    the verifier's generated expected output is completely wrong (bad mental math)."""
    # Candidates 0 & 1 agree on outputs ("42", "10"), Cand 2 outputs ("99", "99"), Cand 3 crashes.
    # Verifier wrote wrong expected outputs so ALL `passed` flags are False!
    matrix = [
        [
            {"passed": False, "output": "42", "error": "Wrong output"},
            {"passed": False, "output": "10", "error": "AssertionError: 10 != 11"},
        ],
        [
            {"passed": False, "output": "42", "error": "Wrong output"},
            {"passed": False, "output": "10", "error": "AssertionError: 10 != 11"},
        ],
        [
            {"passed": False, "output": "99", "error": "Wrong output"},
            {"passed": False, "output": "99", "error": "AssertionError: 99 != 11"},
        ],
        [
            {"passed": False, "output": "__ERR__:ZeroDivisionError", "error": "ZeroDivisionError"},
            {"passed": False, "output": "__ERR__:ZeroDivisionError", "error": "ZeroDivisionError"},
        ],
    ]
    # CodeT sees 0 passed assertions for everyone -> cannot break tie
    codet_winners = _select_codet_subset([0, 1, 2, 3], matrix)
    assert set(codet_winners) == {0, 1, 2, 3}

    # Input-Only Clustering ignores `passed` and finds consensus cluster {0, 1}!
    cluster_winners = _select_input_cluster_subset([0, 1, 2, 3], matrix)
    assert set(cluster_winners) == {0, 1}


def test_full_mock_pipeline_end_to_end(tmp_path: Path) -> None:
    """Full end-to-end test: parallel + prompt_div + repair + selectors + cost projector +
    offline evaluator (with Harbor record) + Layer 1/2 error judge + confident consensus + 6 figures."""
    all_models = load_models(MODELS_YAML)
    benchmarks_cfg = load_benchmarks(BENCHMARKS_YAML)
    mock_tasks = make_mock_tasks()

    runs_dir = tmp_path / "data" / "runs"
    selectors_dir = tmp_path / "data" / "selectors"
    analysis_dir = tmp_path / "data" / "analysis"
    figures_dir = tmp_path / "figures"

    def _load_bench(name: str, limit: Optional[int] = None, seed: int = 42) -> List[TaskItem]:
        items = mock_tasks[name]
        return items[:limit] if limit is not None else items

    mock_client = MockProviderClient()

    # 1. Run Parallel Best-of-8 on 4 small models + large ref gpt-6.2-sol @ xhigh
    selected_models = [
        all_models["gpt-6-luna"],
        all_models["gpt-6.2-sol"],
        all_models["hy4-flash"],
        all_models["flint-v1.1"],
        all_models["lfm-3-1.7b"],
    ]
    par_stats = asyncio.run(
        run_parallel_matrix(
            client=mock_client,  # type: ignore[arg-type]
            models=selected_models,
            benchmark_names=["evalplus", "atcoder_2026", "bigcodebench_hard"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min", "max"],
            n=8,
            prompt_div=False,
            concurrency=8,
            eval_workers=4,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert par_stats["completed"] > 0
    assert par_stats["failed"] == 0
    assert par_stats["budget_stopped"] is False

    # Verify resumability: second identical call skips everything!
    par_stats_2 = asyncio.run(
        run_parallel_matrix(
            client=mock_client,  # type: ignore[arg-type]
            models=[all_models["gpt-6-luna"], all_models["gpt-6.2-sol"]],
            benchmark_names=["evalplus"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min", "max"],
            n=8,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert par_stats_2["completed"] == 0
    assert par_stats_2["skipped_existing"] > 0

    # Verify Stage 1 Prompt Diversity mode on gpt-6-luna
    pdiv_stats = asyncio.run(
        run_parallel_matrix(
            client=mock_client,  # type: ignore[arg-type]
            models=[all_models["gpt-6-luna"], all_models["gpt-6.2-sol"]],
            benchmark_names=["evalplus"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min"],
            n=8,
            prompt_div=True,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert pdiv_stats["completed"] == 16  # 2 tasks * 8 attempts (Sol skipped in prompt_div)
    pdiv_attempts = [
        a for a in load_attempts_dir(runs_dir) if a.mode == "prompt_div"
    ]
    assert {a.prompt_template_id for a in pdiv_attempts} == set(PROMPT_DIVERSITY_ORDER)

    # 2. Run Sequential Self-Repair (up to 4 turns) on gpt-6-luna (min & max)
    rep_stats = asyncio.run(
        run_repair_matrix(
            client=mock_client,  # type: ignore[arg-type]
            models=[all_models["gpt-6-luna"]],
            benchmark_names=["evalplus", "atcoder_2026", "bigcodebench_hard"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min", "max"],
            max_turns=4,
            concurrency=4,
            eval_workers=4,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert rep_stats["turns_logged"] > 0
    assert rep_stats["early_stops"] > 0

    # Verify append-only messages & turn_history on multi-turn repair records
    rep_recs = [a for a in load_attempts_dir(runs_dir) if a.mode == "repair"]
    multi_turn = [r for r in rep_recs if r.turn_idx >= 1]
    assert len(multi_turn) > 0
    for r in multi_turn:
        assert len(r.messages) == 2 + 2 * r.turn_idx
        assert r.usage.cached_tokens > 0
        assert len(r.turn_history) == r.turn_idx + 1

    # Verify repair resumability: second call skips all completed tasks
    rep_stats_2 = asyncio.run(
        run_repair_matrix(
            client=mock_client,  # type: ignore[arg-type]
            models=[all_models["gpt-6-luna"]],
            benchmark_names=["evalplus", "atcoder_2026", "bigcodebench_hard"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min", "max"],
            max_turns=4,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert rep_stats_2["turns_logged"] == 0
    assert rep_stats_2["tasks_skipped_done"] > 0

    # 3. Verify BudgetExceededError stops cleanly without crashing
    budget_client = MockProviderClient(fail_budget_after=1)
    budget_stats = asyncio.run(
        run_parallel_matrix(
            client=budget_client,  # type: ignore[arg-type]
            models=[all_models["qwen4-35b-a3b"]],
            benchmark_names=["evalplus"],
            benchmarks_cfg=benchmarks_cfg,
            effort_tokens=["min"],
            n=4,
            concurrency=1,
            runs_dir=runs_dir,
            load_benchmark_fn=_load_bench,
            evaluate_candidate_fn=eval_mock_candidate,
            extract_code_fn=extract_python_code,
        )
    )
    assert budget_stats["budget_stopped"] is True
    assert budget_stats["completed"] == 1

    # Remove the 1 partial qwen record so main evaluation stays clean
    for p in runs_dir.glob("*qwen4-35b-a3b*.jsonl"):
        p.unlink()

    # 4. Add a mock Tier 4 MaxxBench (Harbor/Pier) log using unified AttemptRecord schema
    harbor_path = run_jsonl_path(runs_dir, "maxxbench", "gpt-6-luna", "none", "parallel")
    for idx in range(4):
        append_jsonl(
            harbor_path,
            AttemptRecord(
                task_id="mx_repo_01",
                benchmark="maxxbench",
                tier=4,
                model_id="gpt-6-luna",
                provider="redivo",
                reasoning_effort="none",
                mode="parallel",
                attempt_idx=idx,
                turn_idx=0,
                temperature=0.7,
                code_or_patch=f"diff --git a/app.py b/app.py\n+fix_{idx}\n",
                raw_response="patched",
                reasoning_text="checked repo tests",
                usage=UsageStats(
                    prompt_tokens=2000,
                    cached_tokens=1200,
                    completion_tokens=400,
                    total_tokens=2400,
                    latency_s=12.0,
                    list_cost_usd=0.0003,
                ),
                visible=RunResult(passed_all=True, pass_rate=1.0, per_test=[True, True], exec_tag="ok"),
                hidden=RunResult(
                    passed_all=(idx >= 2),
                    pass_rate=1.0 if idx >= 2 else 0.5,
                    per_test=[True, idx >= 2],
                    exec_tag="ok" if idx >= 2 else "wrong_output",
                ),
                timestamp=utc_now_iso(),
                extra={"task_type": "harbor"},
            ),
        )
    harbor_sol = run_jsonl_path(runs_dir, "maxxbench", "gpt-6.2-sol", "xhigh", "parallel")
    append_jsonl(
        harbor_sol,
        AttemptRecord(
            task_id="mx_repo_01",
            benchmark="maxxbench",
            tier=4,
            model_id="gpt-6.2-sol",
            provider="redivo",
            reasoning_effort="xhigh",
            mode="parallel",
            attempt_idx=0,
            turn_idx=0,
            temperature=0.0,
            code_or_patch="diff --git a/app.py b/app.py\n+sol_fix\n",
            raw_response="patched",
            reasoning_text="deep repo reasoning",
            usage=UsageStats(
                prompt_tokens=3000,
                completion_tokens=800,
                total_tokens=3800,
                latency_s=25.0,
                list_cost_usd=0.014,
            ),
            visible=RunResult(passed_all=True, pass_rate=1.0, per_test=[True, True], exec_tag="ok"),
            hidden=RunResult(passed_all=True, pass_rate=1.0, per_test=[True, True], exec_tag="ok"),
            timestamp=utc_now_iso(),
            extra={"task_type": "harbor"},
        ),
    )

    # 5. Run Selectors (REAL sandbox synthetic matrix + randomized listwise reranker)
    sel_stats = asyncio.run(
        run_selectors_pipeline(
            client=mock_client,  # type: ignore[arg-type]
            all_models=all_models,
            benchmarks_cfg=benchmarks_cfg,
            benchmark_names=["evalplus", "atcoder_2026", "bigcodebench_hard"],
            generator_models=["gpt-6-luna"],
            effort_tokens=["min", "max"],
            verifier_tokens=["self", "gpt-6-luna"],
            concurrency=6,
            eval_workers=4,
            runs_dir=runs_dir,
            selectors_dir=selectors_dir,
            load_benchmark_fn=_load_bench,
            run_synthetic_matrix_fn=run_synthetic_tests_matrix,
        )
    )
    assert sel_stats["synthetic_completed"] > 0
    assert sel_stats["rerank_completed"] > 0
    assert sel_stats["failed"] == 0

    # Verify selector resumability
    sel_stats_2 = asyncio.run(
        run_selectors_pipeline(
            client=mock_client,  # type: ignore[arg-type]
            all_models=all_models,
            benchmarks_cfg=benchmarks_cfg,
            benchmark_names=["evalplus", "atcoder_2026", "bigcodebench_hard"],
            generator_models=["gpt-6-luna"],
            effort_tokens=["min", "max"],
            verifier_tokens=["self", "gpt-6-luna"],
            runs_dir=runs_dir,
            selectors_dir=selectors_dir,
            load_benchmark_fn=_load_bench,
            run_synthetic_matrix_fn=run_synthetic_tests_matrix,
        )
    )
    assert sel_stats_2["synthetic_completed"] == 0
    assert sel_stats_2["rerank_completed"] == 0
    assert sel_stats_2["synthetic_skipped"] > 0

    attempts = load_attempts_dir(runs_dir)
    selectors = load_selectors_dir(selectors_dir)
    assert len(attempts) > 0
    assert len(selectors) > 0

    # 6. Cost Projector on Stage 1 measured logs
    proj = project_costs(
        attempts=attempts,
        models=all_models,
        benchmarks_cfg=benchmarks_cfg,
        selectors=selectors,
    )
    assert len(proj["stage1_measured_profiles"]) > 0
    assert len(proj["projections"]) > 0
    assert proj["totals"]["stage3_paid_openrouter_total_usd"] > 0
    assert proj["totals"]["stage2_opencode_go_weekly_pct"] is not None
    md_report = format_projection_report(proj)
    assert "Stage 3 Paid OpenRouter" in md_report
    assert "hy4-flash" in md_report

    # 7. Offline Evaluation (Levers 4-8)
    summary = evaluate_all(
        attempts=attempts,
        selectors=selectors,
        models=all_models,
        n_resamples=300,
        seed=42,
    )
    exported = export_analysis(summary, analysis_dir)
    assert exported["summary_json"].exists()
    for csv_key in (
        "main_results",
        "bandwidth_sweep",
        "hybrid_escalation",
        "multimodel_ensemble",
        "width_vs_depth",
        "repair_vs_parallel",
        "prompt_diversity",
    ):
        assert exported[csv_key].exists()

    # Check key invariants in evaluation output
    selectors_present = {r["selector"] for r in summary["main_results"]}
    assert "naive" in selectors_present
    assert "codet_self" in selectors_present
    assert "cluster_self" in selectors_present
    assert "rerank_self" in selectors_present
    assert "sequential_repair" in selectors_present

    # Bandwidth sweep includes 0, 1, 2, all and bigcodebench_hard
    bws = {r["bandwidth"] for r in summary["bandwidth_sweep"]}
    assert bws == {"0", "1", "2", "all"}
    bcb_bws = [r for r in summary["bandwidth_sweep"] if r["scope"] == "bigcodebench_hard"]
    assert len(bcb_bws) > 0

    # Hybrid escalation, multi-model Best-of-8, width_vs_depth, prompt_diversity, repair_vs_parallel
    assert len(summary["hybrid_escalation"]) > 0
    assert len(summary["multimodel_ensemble"]) > 0
    assert len(summary["width_vs_depth"]) > 0
    assert len(summary["repair_vs_parallel"]) > 0
    assert len(summary["prompt_diversity"]) > 0

    # Verify Harbor Tier 4 appears in tier breakdown!
    tier_scopes = {r["scope"] for r in summary["main_results"] if r["scope_type"] == "tier"}
    assert "tier_4" in tier_scopes
    assert "tier_0" in tier_scopes

    # Verify verifier cost is honestly added (> 0) for codet / cluster / rerank at N=8
    luna_n8_sel = [
        r
        for r in summary["main_results"]
        if r["scope_type"] == "overall"
        and r["model_id"] == "gpt-6-luna"
        and r["effort_bucket"] == "min"
        and r["mode"] == "parallel"
        and r["n"] == 8
        and r["selector"] == "codet_self"
    ]
    assert len(luna_n8_sel) == 1
    assert luna_n8_sel[0]["mean_verifier_cost_usd"] > 0.0

    # 8. Layer 1 + Layer 2 Error Labeling & Confident Consensus
    labels_path = analysis_dir / "error_labels.jsonl"
    labels = asyncio.run(
        label_attempts_async(
            attempts,
            labels_path=labels_path,
            client=mock_client,  # type: ignore[arg-type]
            judge_model=all_models["gpt-6.2-sol"],
            concurrency=8,
            offline_only=False,
        )
    )
    assert len(labels) == len(attempts)
    l2_set = {v["layer2_label"] for v in labels.values()}
    assert "misunderstanding_specification" in l2_set
    assert "incorrect_logic" in l2_set
    assert "syntax_or_format" in l2_set
    assert any(v["false_pass"] for v in labels.values())

    # Resumable check: calling again makes 0 new judge API calls
    calls_before = len(mock_client.calls)
    asyncio.run(
        label_attempts_async(
            attempts,
            labels_path=labels_path,
            client=mock_client,  # type: ignore[arg-type]
            judge_model=all_models["gpt-6.2-sol"],
            offline_only=False,
        )
    )
    assert len(mock_client.calls) == calls_before

    survival = compute_error_survival(attempts, labels, all_models)
    assert len(survival) > 0
    consensus = compute_confident_consensus(attempts, labels, selectors, n_resamples=300, seed=42)
    err_paths = export_error_analysis(survival, consensus, labels, analysis_dir)
    assert err_paths["error_analysis_json"].exists()
    assert err_paths["error_survival_csv"].exists()

    # Check Confident Consensus signal: spec misread (`sum(nums)`) has higher consensus than scattered logic bugs!
    spec_cc = consensus["by_layer2_label"]["misunderstanding_specification"]
    logic_cc = consensus["by_layer2_label"]["incorrect_logic"]
    assert spec_cc["n_groups"] > 0 and logic_cc["n_groups"] > 0
    assert spec_cc["consensus_fraction"] > logic_cc["consensus_fraction"]
    assert spec_cc["normalized_entropy"] < logic_cc["normalized_entropy"]

    # 9. Generate all 6 publication figures (PNG + SVG)
    error_analysis_data = json.loads(err_paths["error_analysis_json"].read_text(encoding="utf-8"))
    fig_paths = generate_all_figures(summary, error_analysis_data, figures_dir)
    assert len(fig_paths) == 12  # 6 PNG + 6 SVG
    expected_stems = {
        "fig1_dollar_pareto",
        "fig2_flops_pareto",
        "fig3_parallel_vs_repair_latency",
        "fig4_selection_gap_and_selectors",
        "fig5_error_survival_and_overfitting",
        "fig6_width_vs_depth_and_tiers",
    }
    for stem in expected_stems:
        png = figures_dir / f"{stem}.png"
        svg = figures_dir / f"{stem}.svg"
        assert png.exists() and png.stat().st_size > 2000
        assert svg.exists() and svg.stat().st_size > 1000
