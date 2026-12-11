"""Prompt templates and parsers for coding generation, repair, test synthesis, and reranking."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ttc_study.schemas import TaskItem, TestRunResult

# ---------------------------------------------------------------------------
# 1. Single-turn coding prompts + Stage 1 Prompt Diversity templates
# ---------------------------------------------------------------------------

PROMPT_DIVERSITY_ORDER: Tuple[str, ...] = (
    "default",
    "spec_checklist",
    "alt_paradigm",
    "defensive_boundary",
)

PROMPT_DIVERSITY_TEMPLATES: Dict[str, Dict[str, str]] = {
    "default": {
        "name": "Default Direct Implementation",
        "system_function": (
            "You are an expert Python software engineer and algorithm designer. "
            "Write a clean, correct, self-contained Python 3 solution that satisfies the "
            "specification completely. Return your final code inside a single ```python ... ``` "
            "code block. Include all required imports and keep the exact required function/class "
            "signatures. Do not include top-level test execution or example print calls."
        ),
        "system_stdin": (
            "You are an expert competitive programmer in Python 3. "
            "Write a fast, clean, self-contained Python 3 program that reads from standard input "
            "(sys.stdin) and writes the exact required output to standard output (sys.stdout). "
            "Return your final program inside a single ```python ... ``` code block."
        ),
        "user_suffix_function": (
            "Provide the complete Python 3 implementation in a single ```python ... ``` block."
        ),
        "user_suffix_stdin": (
            "Provide the complete standalone Python 3 program reading from stdin and writing to "
            "stdout in a single ```python ... ``` block."
        ),
    },
    "spec_checklist": {
        "name": "Specification-Constraint & Edge-Case Checklist First",
        "system_function": (
            "You are a meticulous Python engineer specializing in specification compliance. "
            "Before writing code, briefly list: (1) every explicit and implicit constraint in the "
            "problem statement (input types, shapes, domains, ordering, mutability, return format, "
            "tie-breaking rules), and (2) tricky edge cases implied by the spec. "
            "Then provide the complete, self-contained Python 3 solution inside a single "
            "```python ... ``` code block with exact signatures and imports."
        ),
        "system_stdin": (
            "You are a meticulous competitive programmer specializing in specification compliance. "
            "Before writing code, briefly list: (1) exact input/output format, constraints, modulo "
            "or precision requirements, and tie-breaking rules, and (2) tricky corner cases implied "
            "by the problem statement. Then provide the complete standalone Python 3 solution "
            "(reading from stdin, writing to stdout) in a single ```python ... ``` code block."
        ),
        "user_suffix_function": (
            "First write a concise spec-constraint & edge-case checklist, then emit the complete "
            "Python 3 implementation in a single ```python ... ``` block."
        ),
        "user_suffix_stdin": (
            "First write a concise spec-constraint & edge-case checklist, then emit the complete "
            "standalone Python 3 program in a single ```python ... ``` block."
        ),
    },
    "alt_paradigm": {
        "name": "Alternative Algorithmic Paradigm & Complexity Verification",
        "system_function": (
            "You are a senior algorithms researcher writing production Python 3. "
            "Do not jump straight into the first naive implementation. Briefly consider at least "
            "two algorithmic paradigms or data-structure choices (e.g., invariant-based, dynamic "
            "programming, greedy with proof, graph/math reformulation, or vectorized/library idioms), "
            "select the cleanest asymptotically safe approach, and then output the complete "
            "Python 3 solution in a single ```python ... ``` code block."
        ),
        "system_stdin": (
            "You are a grandmaster competitive programmer writing Python 3. "
            "Before coding, consider an alternative algorithmic formulation beyond brute force "
            "(e.g., prefix sums, binary search on answer, graph/DP reformulation, greedy invariant, "
            "or math reduction), verify its worst-case time and memory complexity under the largest "
            "constraints, and then output the complete Python 3 program (reading from stdin and "
            "writing to stdout) in a single ```python ... ``` code block."
        ),
        "user_suffix_function": (
            "Briefly compare algorithmic approaches for correctness and complexity, then emit the "
            "complete Python 3 solution in a single ```python ... ``` block."
        ),
        "user_suffix_stdin": (
            "Briefly compare algorithmic approaches for correctness and worst-case complexity, "
            "then emit the complete standalone Python 3 program in a single ```python ... ``` block."
        ),
    },
    "defensive_boundary": {
        "name": "Defensive Boundary-Case & Invariant Design",
        "system_function": (
            "You are a reliability-focused Python 3 engineer who designs code to survive adversarial "
            "unit tests. Explicitly guard against boundary conditions: empty or singleton inputs, "
            "zeros/negatives/duplicates, off-by-one indices, floating-point tolerances, deep recursion, "
            "and input mutation side-effects. Return the complete, clean Python 3 implementation in "
            "a single ```python ... ``` code block with all required imports."
        ),
        "system_stdin": (
            "You are a reliability-focused competitive programmer writing defensive Python 3. "
            "Explicitly guard against adversarial judge tests: N=0/1, all-equal elements, sorted or "
            "reverse-sorted inputs, large integers, recursion limits, blank lines / trailing spaces "
            "in stdin, and exact output formatting. Return the complete standalone Python 3 program "
            "in a single ```python ... ``` code block."
        ),
        "user_suffix_function": (
            "Verify every boundary case and invariant, then emit the complete defensive Python 3 "
            "implementation in a single ```python ... ``` block."
        ),
        "user_suffix_stdin": (
            "Verify every adversarial boundary case and I/O detail, then emit the complete defensive "
            "Python 3 program in a single ```python ... ``` block."
        ),
    },
}


def select_template_id(attempt_idx: int, prompt_div: bool = False) -> str:
    """Return prompt template ID for a given attempt index."""
    if not prompt_div:
        return "default"
    return PROMPT_DIVERSITY_ORDER[attempt_idx % len(PROMPT_DIVERSITY_ORDER)]


def build_coding_messages(
    task: TaskItem,
    template_id: str = "default",
) -> List[Dict[str, str]]:
    """Build [system, user] messages for single-turn function or stdin_stdout tasks."""
    tpl = PROMPT_DIVERSITY_TEMPLATES.get(template_id, PROMPT_DIVERSITY_TEMPLATES["default"])
    is_stdin = task.task_type == "stdin_stdout"

    system_msg = tpl["system_stdin"] if is_stdin else tpl["system_function"]
    user_suffix = tpl["user_suffix_stdin"] if is_stdin else tpl["user_suffix_function"]

    parts: List[str] = [task.prompt.strip()]

    if not is_stdin and task.starter_code and task.starter_code.strip():
        if task.starter_code.strip() not in task.prompt:
            parts.append(
                "Starter code / required signature:\n"
                f"```python\n{task.starter_code.strip()}\n```"
            )
    if not is_stdin and task.entry_point:
        parts.append(f"Required entry point: `{task.entry_point}`")

    parts.append(user_suffix)
    user_msg = "\n\n".join(parts)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# ---------------------------------------------------------------------------
# 2. Sequential Self-Repair follow-up message (strictly append-only)
# ---------------------------------------------------------------------------


def _truncate(text: str, max_chars: int = 2500) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head - 40
    return f"{text[:head]}\n... [truncated {len(text) - max_chars} chars] ...\n{text[-tail:]}"


def build_repair_followup_message(
    task: TaskItem,
    visible_result: TestRunResult,
    turn_idx: int,
) -> Dict[str, str]:
    """Build an append-only user follow-up message with visible test failure diagnostics.

    IMPORTANT: Never changes earlier messages so KV/prompt prefix caching stays intact.
    Never exposes hidden tests — only visible test feedback.
    """
    total_tests = len(visible_result.per_test)
    passed_tests = sum(1 for ok in visible_result.per_test if ok)

    lines: List[str] = [
        f"Your previous solution failed visible testing (repair turn {turn_idx}).",
    ]
    if total_tests > 0:
        lines.append(
            f"Visible test summary: passed {passed_tests}/{total_tests} "
            f"({visible_result.pass_rate * 100:.1f}%), failure category: `{visible_result.exec_tag}`."
        )
    else:
        lines.append(f"Execution failure category: `{visible_result.exec_tag}`.")

    if visible_result.first_fail_detail:
        lines.append(
            "First failing test details (input / expected vs actual / traceback):\n"
            f"```\n{_truncate(visible_result.first_fail_detail, 2600)}\n```"
        )
    elif visible_result.error_summary:
        lines.append(
            "Error summary:\n"
            f"```\n{_truncate(visible_result.error_summary, 2000)}\n```"
        )

    if visible_result.stderr and visible_result.stderr.strip():
        if visible_result.stderr.strip() not in (visible_result.first_fail_detail or ""):
            lines.append(
                f"Captured stderr:\n```\n{_truncate(visible_result.stderr.strip(), 1200)}\n```"
            )

    if visible_result.stdout and visible_result.stdout.strip():
        if visible_result.stdout.strip() not in (visible_result.first_fail_detail or ""):
            lines.append(
                f"Captured stdout:\n```\n{_truncate(visible_result.stdout.strip(), 800)}\n```"
            )

    if task.task_type == "stdin_stdout":
        lines.append(
            "Diagnose the exact root cause and return a COMPLETE, fixed standalone Python 3 "
            "program (not a partial diff) inside a single ```python ... ``` code block."
        )
    else:
        entry_note = f" preserving `{task.entry_point}`" if task.entry_point else ""
        lines.append(
            f"Diagnose the exact root cause and return a COMPLETE, fixed self-contained Python 3 "
            f"solution{entry_note} (not a partial diff) inside a single ```python ... ``` code block."
        )

    return {"role": "user", "content": "\n\n".join(lines)}


# ---------------------------------------------------------------------------
# 3. Synthetic Test Generation prompt + parser (CodeT & Input-Only Clustering)
# ---------------------------------------------------------------------------


def build_synthetic_test_messages(
    task: TaskItem,
    num_tests: int = 10,
) -> List[Dict[str, str]]:
    """Build prompt asking a verifier model for 8-10 tricky edge-case JSON test cases."""
    is_stdin = task.task_type == "stdin_stdout"

    if is_stdin:
        system_msg = (
            "You are an expert test engineer designing adversarial test cases for competitive "
            "programming problems. Given a problem specification, generate diverse, self-contained, "
            "non-trivial test cases covering normal cases, tricky corner cases, small boundaries, "
            "duplicates, negative/zero values (if valid), and subtle specification constraints. "
            "Ensure every input strictly obeys the problem's input format and every expected output "
            "is carefully hand-verified. Respond ONLY with a valid JSON object inside a ```json "
            "code block."
        )
        schema_desc = (
            f"Generate exactly {num_tests} distinct, tricky test cases as a JSON object:\n"
            "```json\n"
            "{\n"
            '  "tests": [\n'
            "    {\n"
            '      "name": "short descriptive label",\n'
            '      "input": "exact stdin string (use \\n for newlines)",\n'
            '      "expected": "exact expected stdout string"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n"
            "Keep inputs compact enough to execute quickly (<1s) while maximizing bug detection."
        )
    else:
        entry = task.entry_point or "the target function"
        system_msg = (
            "You are an expert Python QA engineer designing adversarial unit tests from a "
            "specification. Given a function specification, generate diverse, self-contained edge-case "
            "tests covering boundary conditions, empty/degenerate inputs, subtle constraints, and "
            "typical non-trivial inputs. Carefully verify each expected output by hand. "
            "Respond ONLY with a valid JSON object inside a ```json code block."
        )
        schema_desc = (
            f"Generate exactly {num_tests} distinct, tricky unit tests for `{entry}` as a JSON object:\n"
            "```json\n"
            "{\n"
            '  "tests": [\n'
            "    {\n"
            '      "name": "short descriptive label",\n'
            '      "input": "Python expression evaluating the call, e.g. func(arg1, arg2)",\n'
            '      "expected": "Python literal / repr of the expected return value",\n'
            '      "assert_code": "assert func(arg1, arg2) == expected_value"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n"
            "Rules:\n"
            f"- Always call `{entry}` directly (it is already in scope when tests run).\n"
            "- `input` must be a valid single Python expression that returns the candidate's output "
            "(used both to capture raw behavioral output and to compare with `expected`).\n"
            "- `assert_code` must be valid standalone Python assertion(s) verifying the expected behavior.\n"
            "- Avoid tests that depend on random seeds, external network access, or slow >1s loops."
        )

    parts = [f"Problem specification:\n\n{task.prompt.strip()}"]
    if not is_stdin and task.starter_code and task.starter_code.strip():
        if task.starter_code.strip() not in task.prompt:
            parts.append(f"Starter signature:\n```python\n{task.starter_code.strip()}\n```")
    if task.visible_tests:
        parts.append(
            "Do NOT merely duplicate the trivial sample examples; focus on additional tricky "
            "edge cases that distinguish subtly buggy solutions from fully correct ones."
        )
    parts.append(schema_desc)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _extract_json_blob(raw_text: str) -> Optional[Any]:
    """Robustly extract the first valid JSON object or array from model output."""
    if not raw_text:
        return None
    text = raw_text.strip()

    # 1. Prefer fenced ```json ... ``` or ``` ... ``` blocks (take last valid if multiple)
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced):
        block = block.strip()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            # Try removing trailing commas before ] or }
            cleaned = re.sub(r",\s*([}\]])", r"\1", block)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                continue

    # 2. Direct JSON parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 3. Scan for outermost {...} or [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            candidate = text[start : end + 1]
            for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    continue
    return None


def parse_synthetic_tests_response(
    raw_text: str,
    task_type: str = "function",
    max_tests: int = 12,
) -> List[Dict[str, Any]]:
    """Parse synthetic tests JSON into normalized dicts usable by sandbox.run_synthetic_tests_matrix."""
    blob = _extract_json_blob(raw_text)
    if blob is None:
        return []

    if isinstance(blob, dict):
        items = blob.get("tests") or blob.get("test_cases") or blob.get("cases") or []
    elif isinstance(blob, list):
        items = blob
    else:
        return []

    parsed: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or f"syn_{idx}")
        if task_type == "stdin_stdout":
            inp = item.get("input", item.get("stdin", ""))
            exp = item.get("expected", item.get("expected_stdout", item.get("output", "")))
            if inp is None:
                continue
            inp_s = str(inp)
            exp_s = "" if exp is None else str(exp)
            parsed.append(
                {
                    "name": name,
                    "input": inp_s,
                    "stdin": inp_s,
                    "expected": exp_s,
                    "expected_stdout": exp_s,
                }
            )
        else:
            inp = item.get("input", item.get("call", item.get("expr", "")))
            exp = item.get("expected", item.get("expected_output", item.get("output")))
            assert_code = item.get("assert_code", item.get("assertion", item.get("test", "")))
            if not inp and not assert_code:
                continue
            inp_s = "" if inp is None else str(inp).strip()
            exp_s = "" if exp is None else (
                exp if isinstance(exp, str) else repr(exp)
            )
            assert_s = "" if assert_code is None else str(assert_code).strip()
            if not assert_s and inp_s and exp is not None:
                assert_s = f"assert ({inp_s}) == ({exp_s})"
            parsed.append(
                {
                    "name": name,
                    "input": inp_s,
                    "expected": exp_s,
                    "assert_code": assert_s,
                }
            )
        if len(parsed) >= max_tests:
            break
    return parsed


# ---------------------------------------------------------------------------
# 4. Listwise LLM Reranker prompt + parser (randomized candidate order)
# ---------------------------------------------------------------------------


def _label_for_pos(pos: int) -> str:
    if pos < 26:
        return chr(ord("A") + pos)
    return f"C{pos + 1}"


def build_listwise_rerank_messages(
    task: TaskItem,
    candidates: Sequence[Dict[str, Any]],
    presented_order: Sequence[int],
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Build listwise reranker messages showing tied candidates in randomized order.

    Args:
        task: Problem specification.
        candidates: List indexed by original candidate index, each dict containing:
            - code_or_patch: str
            - visible: TestRunResult (or dict with pass_rate, per_test, exec_tag, first_fail_detail)
        presented_order: Randomized sequence of original candidate indices to present.

    Returns:
        (messages, labels) where labels[pos] corresponds to presented_order[pos].
    """
    is_harbor = task.task_type == "harbor"
    artifact_word = "git diff / patch" if is_harbor else "Python solution"
    code_lang = "diff" if is_harbor else "python"

    system_msg = (
        "You are an impartial, rigorous senior code reviewer acting as a listwise reranker. "
        f"You will be given a coding task and multiple candidate {artifact_word}s that tied on "
        "available visible tests. Carefully check each candidate against EVERY requirement and "
        "edge case in the problem specification, including hidden edge cases, algorithmic "
        "correctness, time/space complexity, and subtle I/O or type rules. "
        "Choose the SINGLE candidate most likely to pass a comprehensive hidden test suite. "
        'Respond strictly with a JSON object: {"chosen_label": "<LETTER>", "rationale": "<concise technical justification>"}.'
    )

    labels: List[str] = []
    sections: List[str] = [
        f"## Problem Specification\n\n{_truncate(task.prompt.strip(), 5000)}"
    ]
    if not is_harbor and task.starter_code and task.starter_code.strip():
        if task.starter_code.strip() not in task.prompt:
            sections.append(f"## Starter Signature\n```python\n{task.starter_code.strip()}\n```")

    sections.append("## Tied Candidate Solutions (Order Randomized)")

    for pos, cand_idx in enumerate(presented_order):
        label = _label_for_pos(pos)
        labels.append(label)
        cand = candidates[cand_idx]
        code = str(cand.get("code_or_patch", "") or "")
        vis = cand.get("visible")
        if isinstance(vis, TestRunResult):
            n_tot = len(vis.per_test)
            n_ok = sum(1 for x in vis.per_test if x)
            trace_summary = (
                f"visible={n_ok}/{n_tot} ({vis.pass_rate * 100:.1f}%), "
                f"exec_tag={vis.exec_tag}"
            )
            fail_snip = vis.first_fail_detail or vis.error_summary or ""
        elif isinstance(vis, dict):
            per_t = vis.get("per_test") or []
            n_tot = len(per_t)
            n_ok = sum(1 for x in per_t if x)
            pr = float(vis.get("pass_rate", 0.0))
            trace_summary = (
                f"visible={n_ok}/{n_tot} ({pr * 100:.1f}%), "
                f"exec_tag={vis.get('exec_tag', 'unknown')}"
            )
            fail_snip = str(vis.get("first_fail_detail") or vis.get("error_summary") or "")
        else:
            trace_summary = "visible=unavailable"
            fail_snip = ""

        block = [
            f"### Candidate {label}",
            f"Visible test trace: {trace_summary}",
        ]
        if fail_snip:
            block.append(f"Visible trace detail: {_truncate(fail_snip, 600)}")
        block.append(f"```{code_lang}\n{_truncate(code.strip(), 4000)}\n```")
        sections.append("\n".join(block))

    sections.append(
        "Return ONLY a JSON object with keys `chosen_label` (one of "
        f"{json.dumps(labels)}) and `rationale` (1-3 sentences citing concrete spec/edge-case reasons):\n"
        '```json\n{"chosen_label": "...", "rationale": "..."}\n```'
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(sections)},
    ]
    return messages, labels


def parse_listwise_rerank_response(
    raw_text: str,
    labels: Sequence[str],
    presented_order: Sequence[int],
) -> Tuple[Optional[int], str]:
    """Parse listwise reranker JSON and map chosen_label back to original candidate index."""
    label_to_orig = {lbl.upper(): int(orig_idx) for lbl, orig_idx in zip(labels, presented_order)}
    blob = _extract_json_blob(raw_text)

    chosen_raw: Optional[str] = None
    rationale = ""
    if isinstance(blob, dict):
        val = blob.get("chosen_label") or blob.get("choice") or blob.get("winner") or blob.get("best")
        if val is not None:
            chosen_raw = str(val).strip()
        rat = blob.get("rationale") or blob.get("reason") or blob.get("explanation") or ""
        rationale = str(rat).strip()

    def _match_label(token: str) -> Optional[int]:
        tok = token.strip().upper()
        tok = re.sub(r"^CANDIDATE\s+", "", tok).strip(" .:#`'\"")
        if tok in label_to_orig:
            return label_to_orig[tok]
        # Handle e.g. "A (because ...)"
        m = re.match(r"^([A-Z]|C\d+)\b", tok)
        if m and m.group(1) in label_to_orig:
            return label_to_orig[m.group(1)]
        return None

    if chosen_raw:
        matched = _match_label(chosen_raw)
        if matched is not None:
            return matched, rationale

    # Regex fallback on raw_text if JSON was slightly malformed
    if raw_text:
        m = re.search(
            r'"chosen_label"\s*:\s*"([^"]+)"',
            raw_text,
            flags=re.IGNORECASE,
        )
        if m:
            matched = _match_label(m.group(1))
            if matched is not None:
                return matched, rationale or raw_text[:300].strip()

        m2 = re.search(
            r"\b(?:chosen|winner|best(?:\s+candidate)?|select(?:ed)?)\s*(?:is|:)\s*(?:Candidate\s*)?([A-Z]|C\d+)\b",
            raw_text,
            flags=re.IGNORECASE,
        )
        if m2:
            matched = _match_label(m2.group(1))
            if matched is not None:
                return matched, rationale or raw_text[:300].strip()

    return None, rationale or (raw_text[:300].strip() if raw_text else "")
