"""Isolated subprocess Python sandbox and code-extraction utilities for single-turn benchmarks.

Provides:
- `extract_python_code(raw_text, starter_code=None)`
- `run_function_tests(...)` -> `TestRunResult`
- `run_stdin_stdout_tests(...)` -> `TestRunResult`
- `run_synthetic_tests_matrix(candidates, synthetic_tests, task, timeout_s=4.0)` -> `list[list[dict]]`

Zero test leakage: every call runs in a fresh temporary directory inside an isolated
subprocess, so visible and hidden evaluations never share process or filesystem state.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ttc_study.schemas import TaskItem, TestRunResult

DEFAULT_VENV_PYTHON = "/Users/tyrell/Projects/hse/ttc-coding-study/.venv/bin/python"
MAX_DETAIL_CHARS = 4000
MAX_OUTPUT_CHARS = 1500
MAX_STDOUT_CAPTURE = 8000


def get_python_executable(python_exe: Optional[str] = None) -> str:
    """Return the sandbox Python interpreter path."""
    if python_exe and os.path.exists(python_exe):
        return python_exe
    env_py = os.environ.get("TTC_SANDBOX_PYTHON")
    if env_py and os.path.exists(env_py):
        return env_py
    if os.path.exists(DEFAULT_VENV_PYTHON):
        return DEFAULT_VENV_PYTHON
    return sys.executable


def _truncate(text: str, limit: int = MAX_DETAIL_CHARS) -> str:
    if text is None:
        return ""
    s = str(text)
    if len(s) <= limit:
        return s
    half = max(64, (limit - 40) // 2)
    return f"{s[:half]}\n... [truncated {len(s) - limit} chars] ...\n{s[-half:]}"


def normalize_stdout(text: str) -> str:
    """Canonicalize stdout for comparison and behavioral clustering."""
    if text is None:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    while lines and lines[0] == "":
        lines.pop(0)
    normalized = "\n".join(lines)
    if len(normalized) > MAX_OUTPUT_CHARS:
        digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()[:16]
        return f"{normalized[:MAX_OUTPUT_CHARS - 30]}...#sha256:{digest}"
    return normalized


def _is_float_token(tok: str) -> bool:
    return ("." in tok or "e" in tok.lower()) and not tok.lower().startswith("0x")


def stdout_matches(actual: str, expected: str, float_tol: float = 1e-5) -> bool:
    """Competitive-programming stdout matcher (line-exact, then token-wise with float tol)."""
    a = actual.replace("\r\n", "\n").replace("\r", "\n")
    e = expected.replace("\r\n", "\n").replace("\r", "\n")

    a_lines = [ln.rstrip() for ln in a.split("\n")]
    e_lines = [ln.rstrip() for ln in e.split("\n")]
    while a_lines and a_lines[-1] == "":
        a_lines.pop()
    while e_lines and e_lines[-1] == "":
        e_lines.pop()
    while a_lines and a_lines[0] == "":
        a_lines.pop(0)
    while e_lines and e_lines[0] == "":
        e_lines.pop(0)

    if a_lines == e_lines:
        return True

    # Token-by-token comparison (handles extra spaces / newline formatting)
    a_toks = a.split()
    e_toks = e.split()
    if len(a_toks) != len(e_toks):
        return False
    if a_toks == e_toks:
        return True

    # Numeric float tolerance check when expected token looks like a floating-point number
    for at, et in zip(a_toks, e_toks):
        if at == et:
            continue
        if _is_float_token(et) or _is_float_token(at):
            try:
                af = float(at)
                ef = float(et)
                if math.isnan(af) and math.isnan(ef):
                    continue
                if math.isclose(af, ef, rel_tol=float_tol, abs_tol=float_tol):
                    continue
                return False
            except ValueError:
                return False
        else:
            return False
    return True


def check_syntax(code: str) -> Optional[Tuple[str, str]]:
    """Pre-check Python syntax via ast.parse.

    Returns None if valid, else `(error_summary, first_fail_detail)`.
    """
    if not code or not code.strip():
        return (
            "SyntaxError: empty code",
            "SyntaxError: extracted code is empty; no valid Python code found.",
        )
    try:
        ast.parse(code)
        return None
    except SyntaxError as exc:
        lineno = exc.lineno or 0
        offset = exc.offset or 0
        msg = exc.msg or str(exc)
        lines = code.splitlines()
        src_line = lines[lineno - 1] if 1 <= lineno <= len(lines) else ""
        caret = (" " * max(0, offset - 1) + "^") if offset else ""
        summary = f"SyntaxError: {msg} (line {lineno})"
        detail = f"SyntaxError at line {lineno}, col {offset}: {msg}"
        if src_line:
            detail += f"\n    {src_line}"
            if caret:
                detail += f"\n    {caret}"
        return summary, detail
    except Exception as exc:
        return f"SyntaxError: {exc}", f"SyntaxError while parsing code: {exc}"


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(
    r"<(?:think|thinking|thought|reasoning)>.*?</(?:think|thinking|thought|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thinking|thought|reasoning)>.*",
    re.IGNORECASE | re.DOTALL,
)
_FENCED_BLOCK_RE = re.compile(
    r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)
_UNCLOSED_FENCE_RE = re.compile(
    r"```(?:python3?|py)?[ \t]*\r?\n(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_NON_PY_LANGS = {
    "bash", "sh", "zsh", "shell", "console", "json", "yaml", "yml",
    "txt", "text", "plaintext", "output", "stdout", "stdin", "cpp", "c++",
    "c", "java", "javascript", "js", "ts", "typescript", "rust", "go",
    "html", "css", "sql", "xml", "diff", "markdown", "md",
}


def _extract_starter_info(starter_code: Optional[str]) -> Tuple[List[str], List[str]]:
    """Return `(defined_names, import_lines)` from starter_code."""
    if not starter_code or not starter_code.strip():
        return [], []
    defined: List[str] = []
    imports: List[str] = []
    for line in starter_code.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            if not line[0].isspace():
                imports.append(line)
        m = re.match(r"^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", stripped)
        if m:
            defined.append(m.group(1))
    return defined, imports


def _can_parse(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def _defines_any(code: str, names: List[str]) -> bool:
    if not names:
        return False
    try:
        tree = ast.parse(code)
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found.add(node.name)
        return any(n in found for n in names)
    except SyntaxError:
        return any(
            re.search(rf"\b(?:def|class)\s+{re.escape(n)}\b", code) is not None
            for n in names
        )


def _starter_expects_body(starter_code: str) -> bool:
    """Return True if starter_code is an incomplete function/class header expecting a body."""
    s = starter_code.rstrip()
    if not s:
        return False
    # If starter_code doesn't parse on its own (e.g. `def foo(x):`), it clearly expects a body
    if not _can_parse(s):
        return True
    # Also handle HumanEval-style header + docstring (`def foo(x):\n    """doc"""`)
    try:
        tree = ast.parse(s)
        if tree.body and isinstance(tree.body[-1], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            last_def = tree.body[-1]
            # Body is only a docstring or `pass` or `...`
            if len(last_def.body) == 1:
                only = last_def.body[0]
                if isinstance(only, ast.Pass):
                    return True
                if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant):
                    if only.value.value is Ellipsis or isinstance(only.value.value, str):
                        return True
    except SyntaxError:
        return True
    return False


def _merge_with_starter(code: str, starter_code: Optional[str]) -> str:
    """Safely reconcile extracted code with optional starter_code (imports or completion body)."""
    if not starter_code or not starter_code.strip():
        return code
    if not code or not code.strip():
        return code

    defined_names, starter_imports = _extract_starter_info(starter_code)
    starter_stripped = starter_code.rstrip("\n")
    expects_body = _starter_expects_body(starter_stripped)

    # 1. If code already parses cleanly:
    if _can_parse(code):
        # Does it already define the expected function/class, or does starter not expect a body?
        if not defined_names or _defines_any(code, defined_names) or not expects_body:
            # Prepend any missing top-level imports from starter_code
            missing_imports = [
                imp for imp in starter_imports if imp.strip() not in code
            ]
            if missing_imports:
                candidate = "\n".join(missing_imports) + "\n\n" + code
                if _can_parse(candidate):
                    return candidate
            return code
        # Code parses cleanly (e.g., unindented function body) but does NOT define
        # the starter function/class. Try appending as an indented body to starter_code.
        for indent in ("    ", "        "):
            indented = textwrap.indent(code, indent)
            combined = starter_stripped + "\n" + indented
            if _can_parse(combined):
                return combined
        return code

    # 2. Code does NOT parse on its own (e.g., already-indented completion body).
    if expects_body:
        combined_direct = starter_stripped + "\n" + code
        if _can_parse(combined_direct):
            return combined_direct

        for indent in ("    ", "        "):
            combined_indented = starter_stripped + "\n" + textwrap.indent(code.lstrip("\n"), indent)
            if _can_parse(combined_indented):
                return combined_indented

    # Neither standalone nor merged parses -> keep raw extracted code so syntax_error is preserved.
    return code


def extract_python_code(raw_text: str, starter_code: Optional[str] = None) -> str:
    """Extract executable Python source from LLM output.

    Handles:
    - Leaked thinking/reasoning tags (`<think>...</think>`, `<thought>...</thought>`)
    - Single or multiple markdown fenced code blocks (with or without `python` tag)
    - Unclosed trailing code fences
    - Raw Python code without fences
    - Function-body completions or omitted starter imports when `starter_code` is given
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip closed thinking tags first
    cleaned = _THINK_TAG_RE.sub("", text)
    # If an unclosed <think> tag remains and there is a fenced block after it, keep from the fence;
    # otherwise strip the opening tag only if nothing else exists.
    if re.search(r"<(?:think|thinking|thought|reasoning)>", cleaned, re.IGNORECASE):
        fenced_after = list(_FENCED_BLOCK_RE.finditer(cleaned))
        if fenced_after:
            # Fenced blocks exist even inside/after unclosed tag; handle via block extraction below
            pass
        else:
            stripped = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
            if stripped:
                cleaned = stripped

    defined_names, _ = _extract_starter_info(starter_code)

    # Extract fenced markdown blocks
    blocks: List[Tuple[str, str]] = []
    for m in _FENCED_BLOCK_RE.finditer(cleaned):
        lang = (m.group(1) or "").strip().lower()
        body = m.group(2)
        if lang in _NON_PY_LANGS:
            continue
        if body.strip():
            blocks.append((lang, body.strip("\n")))

    # Fallback: unclosed trailing fence if no closed blocks found
    if not blocks:
        m_unclosed = _UNCLOSED_FENCE_RE.search(cleaned)
        if m_unclosed and m_unclosed.group(1).strip():
            blocks.append(("python", m_unclosed.group(1).strip("\n")))

    extracted = ""
    if blocks:
        py_blocks = [b for lang, b in blocks if lang in ("python", "py", "python3")]
        candidates = py_blocks if py_blocks else [b for _, b in blocks]

        # Priority 1: last block defining the starter entry point
        if defined_names:
            matching = [b for b in candidates if _defines_any(b, defined_names)]
            if matching:
                extracted = matching[-1]

        # Priority 2: last block that parses cleanly and contains def/class/import/input/print
        if not extracted:
            substantial = [
                b
                for b in candidates
                if _can_parse(b)
                and re.search(r"\b(def |class |import |from |sys\.stdin|input\(|print\()", b)
            ]
            if substantial:
                extracted = substantial[-1]

        # Priority 3: last parseable block, else last block overall
        if not extracted:
            parseable = [b for b in candidates if _can_parse(b)]
            extracted = parseable[-1] if parseable else candidates[-1]
    else:
        # No fenced code blocks — treat as raw code (trim obvious prose wrapper if needed)
        raw = cleaned.strip("\n")
        if _can_parse(raw):
            extracted = raw
        else:
            # Try trimming leading non-code prose up to first Python top-level keyword
            lines = raw.splitlines()
            start_idx = None
            for i, ln in enumerate(lines):
                if re.match(
                    r"^\s*(import |from |def |class |@|if __name__|#)", ln
                ):
                    start_idx = i
                    break
            if start_idx is not None:
                candidate = "\n".join(lines[start_idx:])
                if _can_parse(candidate):
                    extracted = candidate
                else:
                    extracted = raw
            else:
                extracted = raw

    return _merge_with_starter(extracted, starter_code)


# ---------------------------------------------------------------------------
# Subprocess environment & execution helpers
# ---------------------------------------------------------------------------

def _make_sandbox_env(tmpdir: str, extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    default_mpl_cache = str(Path(__file__).resolve().parent.parent / "data" / "cache" / "mplconfig")
    os.makedirs(default_mpl_cache, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "TMPDIR": tmpdir,
            "TMP": tmpdir,
            "TEMP": tmpdir,
            "HOME": tmpdir,
            "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", default_mpl_cache),
            "NLTK_DATA": os.environ.get("NLTK_DATA", str(Path.home() / "nltk_data")),
        }
    )
    if extra_env:
        env.update(extra_env)
    return env


def _run_subprocess_safe(
    cmd: List[str],
    cwd: str,
    env: Dict[str, str],
    timeout_s: float,
    stdin_data: Optional[str] = None,
) -> Tuple[Optional[int], str, str, bool, float]:
    """Run subprocess in its own process group and kill entire tree on timeout.

    Returns `(returncode_or_None, stdout, stderr, timed_out, duration_ms)`.
    """
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=stdin_data, timeout=timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return proc.returncode, out or "", err or "", False, dt_ms
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            out, err = proc.communicate(timeout=1.0)
        except Exception:
            out, err = "", ""
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return None, out or "", err or "", True, dt_ms


def _classify_exec_tag(
    passed_all: bool,
    per_test: List[bool],
    per_test_tags: List[str],
) -> str:
    if passed_all:
        return "ok"
    for ok, tag in zip(per_test, per_test_tags):
        if not ok:
            if tag in ("syntax_error", "runtime_error", "timeout", "wrong_output", "tool_format_error"):
                return tag
            return "wrong_output"
    return "wrong_output"


# ---------------------------------------------------------------------------
# Stdin / Stdout runner (AtCoder / ContestForge / LiveCodeBench stdin)
# ---------------------------------------------------------------------------

_RLIMIT_PREAMBLE = """
def _apply_soft_limits(mem_mb):
    import sys
    try:
        import resource
    except Exception:
        return
    if not mem_mb or mem_mb <= 0:
        return
    limit_bytes = int(mem_mb) * 1024 * 1024
    # On Linux RLIMIT_AS caps total virtual memory safely.
    # On macOS Apple Silicon, OpenBLAS/Accelerate maps multi-GB virtual regions, so only cap RLIMIT_DATA.
    if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            new_soft = min(limit_bytes, hard) if hard != resource.RLIM_INFINITY else limit_bytes
            resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))
        except Exception:
            pass
    elif hasattr(resource, "RLIMIT_DATA"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            new_soft = min(limit_bytes, hard) if hard != resource.RLIM_INFINITY else limit_bytes
            resource.setrlimit(resource.RLIMIT_DATA, (new_soft, hard))
        except Exception:
            pass
"""


def run_stdin_stdout_tests(
    code: str,
    tests: List[Dict[str, Any]],
    timeout_s: float = 5.0,
    memory_limit_mb: int = 1024,
    python_exe: Optional[str] = None,
    float_tol: float = 1e-5,
    total_timeout_s: Optional[float] = None,
    stop_after_consecutive_timeouts: Optional[int] = None,
) -> TestRunResult:
    """Run candidate Python code against stdin/stdout test cases in an isolated temp dir."""
    n = len(tests)
    if n == 0:
        return TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            exec_tag="tool_format_error",
            error_summary="No stdin/stdout test cases provided",
            first_fail_detail="No test cases were provided to run_stdin_stdout_tests.",
        )

    syn = check_syntax(code)
    if syn is not None:
        summary, detail = syn
        return TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            per_test=[False] * n,
            per_test_durations_ms=[0.0] * n,
            per_test_errors=[summary] * n,
            exec_tag="syntax_error",
            error_summary=summary,
            first_fail_detail=detail,
            outputs=["__SYNTAX_ERROR__"] * n,
        )

    py = get_python_executable(python_exe)
    per_test: List[bool] = []
    per_test_durations_ms: List[float] = []
    per_test_errors: List[str] = []
    per_test_tags: List[str] = []
    outputs: List[str] = []
    all_stdout: List[str] = []
    all_stderr: List[str] = []
    first_fail_detail = ""
    first_error_summary = ""

    overall_start = time.perf_counter()
    consec_timeouts = 0

    with tempfile.TemporaryDirectory(prefix="ttc_stdin_") as tmpdir:
        sol_path = os.path.join(tmpdir, "solution.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write(code)

        # Wrapper applies soft memory limit and executes solution.py as __main__
        wrapper_path = os.path.join(tmpdir, "_run_stdin.py")
        wrapper_src = (
            _RLIMIT_PREAMBLE
            + "\nimport runpy, sys\n"
            + f"_apply_soft_limits({int(memory_limit_mb)})\n"
            + "sys.setrecursionlimit(max(sys.getrecursionlimit(), 200000))\n"
            + "try:\n    sys.set_int_max_str_digits(0)\nexcept Exception:\n    pass\n"
            + f"runpy.run_path({sol_path!r}, run_name='__main__')\n"
        )
        with open(wrapper_path, "w", encoding="utf-8") as f:
            f.write(wrapper_src)

        env = _make_sandbox_env(tmpdir)

        for idx, tc in enumerate(tests):
            tname = str(tc.get("name") or f"case_{idx + 1}")
            inp = str(tc.get("input", ""))
            exp = tc.get("output") if "output" in tc else tc.get("expected")
            exp_str = None if exp is None else str(exp)

            if total_timeout_s is not None and (time.perf_counter() - overall_start) > total_timeout_s:
                msg = f"Skipped due to overall suite budget ({total_timeout_s:.1f}s)"
                per_test.append(False)
                per_test_durations_ms.append(0.0)
                per_test_errors.append(msg)
                per_test_tags.append("timeout")
                outputs.append("__TIMEOUT__")
                if not first_fail_detail:
                    first_error_summary = msg
                    first_fail_detail = f"Test #{idx + 1} ({tname}) skipped: {msg}"
                continue

            if (
                stop_after_consecutive_timeouts is not None
                and consec_timeouts >= stop_after_consecutive_timeouts
            ):
                msg = f"Skipped after {consec_timeouts} consecutive timeouts"
                per_test.append(False)
                per_test_durations_ms.append(0.0)
                per_test_errors.append(msg)
                per_test_tags.append("timeout")
                outputs.append("__TIMEOUT__")
                continue

            rc, out, err, timed_out, dt_ms = _run_subprocess_safe(
                [py, "-u", wrapper_path],
                cwd=tmpdir,
                env=env,
                timeout_s=timeout_s,
                stdin_data=inp,
            )
            per_test_durations_ms.append(round(dt_ms, 2))

            if idx < 3:
                if out:
                    all_stdout.append(out[:2000])
                if err:
                    all_stderr.append(err[:2000])

            if timed_out:
                consec_timeouts += 1
                msg = f"Timeout after {timeout_s:.1f}s"
                per_test.append(False)
                per_test_errors.append(msg)
                per_test_tags.append("timeout")
                outputs.append("__TIMEOUT__")
                if not first_fail_detail:
                    first_error_summary = msg
                    first_fail_detail = (
                        f"Test #{idx + 1} ({tname}) timed out after {timeout_s:.1f}s.\n"
                        f"Input:\n{_truncate(inp, 800)}"
                    )
                continue

            consec_timeouts = 0
            if rc != 0:
                err_tail = err.strip().splitlines()[-1] if err.strip() else f"exit code {rc}"
                msg = f"RuntimeError ({err_tail})"
                per_test.append(False)
                per_test_errors.append(_truncate(msg, 300))
                per_test_tags.append("runtime_error")
                exc_name = err_tail.split(":")[0].strip() if ":" in err_tail else f"exit_{rc}"
                outputs.append(f"__ERR__:{exc_name}")
                if not first_fail_detail:
                    first_error_summary = _truncate(msg, 240)
                    first_fail_detail = (
                        f"Test #{idx + 1} ({tname}) crashed with exit code {rc}.\n"
                        f"Input:\n{_truncate(inp, 800)}\n"
                        f"Traceback / stderr:\n{_truncate(err.strip(), 1800)}"
                    )
                continue

            norm_out = normalize_stdout(out)
            outputs.append(norm_out)

            if exp_str is None:
                per_test.append(True)
                per_test_errors.append("")
                per_test_tags.append("ok")
            elif stdout_matches(out, exp_str, float_tol=float_tol):
                per_test.append(True)
                per_test_errors.append("")
                per_test_tags.append("ok")
            else:
                msg = "Wrong output"
                per_test.append(False)
                per_test_errors.append(msg)
                per_test_tags.append("wrong_output")
                if not first_fail_detail:
                    first_error_summary = f"Wrong output on test #{idx + 1} ({tname})"
                    first_fail_detail = (
                        f"Test #{idx + 1} ({tname}) failed (Wrong Output).\n"
                        f"Input:\n{_truncate(inp, 800)}\n"
                        f"Expected output:\n{_truncate(normalize_stdout(exp_str), 800)}\n"
                        f"Actual output:\n{_truncate(norm_out, 800)}"
                    )

    passed_count = sum(1 for x in per_test if x)
    passed_all = passed_count == n
    exec_tag = _classify_exec_tag(passed_all, per_test, per_test_tags)

    return TestRunResult(
        passed_all=passed_all,
        pass_rate=passed_count / n,
        per_test=per_test,
        per_test_durations_ms=per_test_durations_ms,
        per_test_errors=per_test_errors,
        exec_tag=exec_tag,
        error_summary="" if passed_all else first_error_summary,
        first_fail_detail="" if passed_all else _truncate(first_fail_detail, MAX_DETAIL_CHARS),
        stdout=_truncate("\n---\n".join(all_stdout), MAX_STDOUT_CAPTURE),
        stderr=_truncate("\n---\n".join(all_stderr), MAX_STDOUT_CAPTURE),
        outputs=outputs,
    )


# ---------------------------------------------------------------------------
# Function / unit-test runner (EvalPlus, LCB functional, BigCodeBench, SciCode)
# ---------------------------------------------------------------------------

_FUNC_HARNESS_SCRIPT = r'''
import ast
import contextlib
import hashlib
import io
import json
import math
import os
import signal
import sys
import time
import traceback
import unittest

def _apply_soft_limits(mem_mb):
    try:
        import resource
    except Exception:
        return
    if not mem_mb or mem_mb <= 0:
        return
    limit_bytes = int(mem_mb) * 1024 * 1024
    if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            new_soft = min(limit_bytes, hard) if hard != resource.RLIM_INFINITY else limit_bytes
            resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))
        except Exception:
            pass
    elif hasattr(resource, "RLIMIT_DATA"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            new_soft = min(limit_bytes, hard) if hard != resource.RLIM_INFINITY else limit_bytes
            resource.setrlimit(resource.RLIMIT_DATA, (new_soft, hard))
        except Exception:
            pass

class _TestTimeoutError(TimeoutError):
    pass

def _timeout_handler(signum, frame):
    raise _TestTimeoutError("Per-test timeout exceeded")

def _serialize_output(val, max_len=1500):
    try:
        import numpy as np
    except Exception:
        np = None
    try:
        import scipy.sparse as sp
    except Exception:
        sp = None

    def _to_canon(x, depth=0):
        if depth > 6:
            return repr(x)[:200]
        if x is None or isinstance(x, bool):
            return x
        if isinstance(x, int):
            return x
        if isinstance(x, float):
            if math.isnan(x):
                return "NaN"
            if math.isinf(x):
                return "Inf" if x > 0 else "-Inf"
            if x == 0.0:
                return 0.0
            return float(f"{x:.9g}")
        if isinstance(x, complex):
            return {"__complex__": [float(f"{x.real:.9g}"), float(f"{x.imag:.9g}")]}
        if isinstance(x, str):
            return x
        if isinstance(x, bytes):
            return {"__bytes__": x.hex()[:256]}
        if sp is not None and sp.issparse(x):
            arr = x.toarray()
            return {"__sparse__": list(arr.shape), "data": _to_canon(arr, depth + 1)}
        if np is not None and isinstance(x, np.ndarray):
            if x.size <= 64:
                return {"__ndarray__": list(x.shape), "v": _to_canon(x.tolist(), depth + 1)}
            try:
                rounded = np.round(np.nan_to_num(x.astype(np.float64)), 6)
                h = hashlib.sha256(rounded.tobytes()).hexdigest()[:16]
            except Exception:
                h = hashlib.sha256(repr(x).encode("utf-8", errors="replace")).hexdigest()[:16]
            return {"__ndarray__": list(x.shape), "dtype": str(x.dtype), "sha": h}
        if np is not None and isinstance(x, (np.floating, np.integer, np.bool_)):
            return _to_canon(x.item(), depth + 1)
        if isinstance(x, (list, tuple)):
            items = [_to_canon(v, depth + 1) for v in x[:64]]
            if len(x) > 64:
                items.append(f"...+{len(x) - 64}")
            return items
        if isinstance(x, set):
            return {"__set__": sorted([repr(_to_canon(v, depth + 1)) for v in list(x)[:64]])}
        if isinstance(x, dict):
            out = {}
            for k in sorted(x.keys(), key=lambda z: str(z))[:64]:
                out[str(k)] = _to_canon(x[k], depth + 1)
            return out
        return repr(x)[:300]

    try:
        s = json.dumps(_to_canon(val), sort_keys=True, ensure_ascii=False, default=repr)
    except Exception:
        s = repr(val)
    if len(s) > max_len:
        digest = hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]
        s = f"{s[:max_len - 30]}...#sha256:{digest}"
    return s

def _values_equal(actual, expected, atol=0.0, rtol=1e-7):
    try:
        import numpy as np
    except Exception:
        np = None

    def _is_floaty(x):
        if isinstance(x, float):
            return True
        if np is not None and isinstance(x, (np.floating, np.ndarray)):
            return True
        if isinstance(x, (list, tuple)) and x:
            return any(_is_floaty(i) for i in x)
        return False

    try:
        exact = (actual == expected)
        if isinstance(exact, bool) and exact:
            return True
        if np is not None and isinstance(exact, np.ndarray) and exact.all():
            return True
    except Exception:
        pass

    eff_atol = atol
    if eff_atol == 0.0 and _is_floaty(expected):
        eff_atol = 1e-6

    if eff_atol != 0.0 and np is not None:
        try:
            if np.allclose(actual, expected, rtol=rtol, atol=eff_atol, equal_nan=True):
                return True
        except Exception:
            pass

    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_values_equal(a, e, atol=atol, rtol=rtol) for a, e in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            return False
        return all(_values_equal(actual[k], expected[k], atol=atol, rtol=rtol) for k in expected)
    return False

def _resolve_callable(ns, entry_point):
    if entry_point and entry_point in ns and callable(ns[entry_point]):
        return ns[entry_point]
    if "Solution" in ns and isinstance(ns["Solution"], type):
        sol_cls = ns["Solution"]
        if entry_point and hasattr(sol_cls, entry_point):
            def _bound(*args, **kwargs):
                inst = sol_cls()
                return getattr(inst, entry_point)(*args, **kwargs)
            return _bound
        # Pick first user-defined method on Solution
        for attr in dir(sol_cls):
            if not attr.startswith("_") and callable(getattr(sol_cls, attr)):
                def _bound_first(*args, _a=attr, **kwargs):
                    inst = sol_cls()
                    return getattr(inst, _a)(*args, **kwargs)
                return _bound_first
    if entry_point:
        raise NameError(f"Entry point '{entry_point}' not found in candidate code")
    return None

def _extract_assert_lhs_and_rhs(code_str):
    """For assert-based test snippets, return (setup_code, lhs_src, rhs_src, full_assert_src)."""
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[-1], ast.Assert):
        return None
    last_assert = tree.body[-1]
    setup_nodes = tree.body[:-1]
    setup_src = "\n".join(ast.unparse(n) for n in setup_nodes) if setup_nodes else ""
    test_expr = last_assert.test
    lhs_src = None
    rhs_src = None
    if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1 and len(test_expr.comparators) == 1:
        lhs_src = ast.unparse(test_expr.left)
        rhs_src = ast.unparse(test_expr.comparators[0])
    elif isinstance(test_expr, ast.Call):
        # e.g. np.allclose(fn(...), target) or cmp_tuple_or_list(fn(...), target) or math.isclose(...)
        fn_name = ast.unparse(test_expr.func)
        if any(k in fn_name for k in ("allclose", "isclose", "cmp_tuple_or_list", "are_dicts_close", "are_csc_matrix_close", "array_equal")):
            if len(test_expr.args) >= 2:
                lhs_src = ast.unparse(test_expr.args[0])
                rhs_src = ast.unparse(test_expr.args[1])
    return setup_src, lhs_src, rhs_src, ast.unparse(last_assert)

def main():
    cfg_path = sys.argv[1]
    res_path = sys.argv[2]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    _apply_soft_limits(cfg.get("memory_limit_mb", 1024))
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 50000))
    try:
        sys.set_int_max_str_digits(0)
    except Exception:
        pass

    candidate_code = cfg["code"]
    entry_point = cfg.get("entry_point")
    setup_code = cfg.get("setup_code") or ""
    tests = cfg["tests"]
    per_test_timeout = float(cfg.get("timeout_s", 5.0))
    total_timeout = cfg.get("total_timeout_s")

    # Ensure current dir is on sys.path
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())

    results = []
    suite_stdout = io.StringIO()
    suite_stderr = io.StringIO()

    # Load candidate module namespace once
    base_ns = {"__name__": "__candidate__", "__builtins__": __builtins__}
    if setup_code:
        try:
            exec(compile(setup_code, "<setup>", "exec"), base_ns)
        except Exception as e:
            tb = traceback.format_exc()
            for idx, tc in enumerate(tests):
                results.append({
                    "passed": False,
                    "duration_ms": 0.0,
                    "tag": "runtime_error",
                    "error": f"Setup failed: {type(e).__name__}: {e}",
                    "detail": f"Test setup failed:\n{tb}",
                    "output": f"__ERR__:Setup:{type(e).__name__}",
                })
            with open(res_path, "w", encoding="utf-8") as f:
                json.dump({"results": results, "stdout": "", "stderr": tb}, f)
            return

    try:
        with contextlib.redirect_stdout(suite_stdout), contextlib.redirect_stderr(suite_stderr):
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, max(per_test_timeout, 5.0))
            try:
                exec(compile(candidate_code, "candidate.py", "exec"), base_ns)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
    except _TestTimeoutError:
        for idx, tc in enumerate(tests):
            results.append({
                "passed": False,
                "duration_ms": per_test_timeout * 1000.0,
                "tag": "timeout",
                "error": f"Candidate import/top-level execution timed out after {per_test_timeout:.1f}s",
                "detail": f"Top-level execution of candidate.py timed out after {per_test_timeout:.1f}s.",
                "output": "__TIMEOUT__",
            })
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "stdout": suite_stdout.getvalue()[:4000], "stderr": suite_stderr.getvalue()[:4000]}, f)
        return
    except SyntaxError as e:
        tb = traceback.format_exc()
        for idx, tc in enumerate(tests):
            results.append({
                "passed": False,
                "duration_ms": 0.0,
                "tag": "syntax_error",
                "error": f"SyntaxError: {e}",
                "detail": tb,
                "output": "__SYNTAX_ERROR__",
            })
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "stdout": suite_stdout.getvalue()[:4000], "stderr": tb[:4000]}, f)
        return
    except Exception as e:
        tb = traceback.format_exc()
        for idx, tc in enumerate(tests):
            results.append({
                "passed": False,
                "duration_ms": 0.0,
                "tag": "runtime_error",
                "error": f"{type(e).__name__}: {e}",
                "detail": f"Top-level execution of candidate.py failed:\n{tb}",
                "output": f"__ERR__:{type(e).__name__}",
            })
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump({"results": results, "stdout": suite_stdout.getvalue()[:4000], "stderr": tb[:4000]}, f)
        return

    suite_t0 = time.perf_counter()

    for idx, tc in enumerate(tests):
        kind = tc.get("kind", "assert_code")
        tname = str(tc.get("name") or f"test_{idx + 1}")
        t_timeout = float(tc.get("timeout_s", per_test_timeout))

        if total_timeout is not None and (time.perf_counter() - suite_t0) > float(total_timeout):
            results.append({
                "passed": False,
                "duration_ms": 0.0,
                "tag": "timeout",
                "error": f"Skipped due to overall suite budget ({total_timeout}s)",
                "detail": f"Test #{idx + 1} ({tname}) skipped due to overall suite budget ({total_timeout}s).",
                "output": "__TIMEOUT__",
            })
            continue

        t0 = time.perf_counter()
        t_out = io.StringIO()
        t_err = io.StringIO()
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, t_timeout)

        try:
            with contextlib.redirect_stdout(t_out), contextlib.redirect_stderr(t_err):
                if kind == "call":
                    fn = _resolve_callable(base_ns, tc.get("entry_point") or entry_point)
                    if "args_code" in tc and tc["args_code"] is not None:
                        args = eval(tc["args_code"], dict(base_ns))
                    else:
                        args = tc.get("args", [])
                    if not isinstance(args, (list, tuple)):
                        args = [args]
                    kwargs = tc.get("kwargs") or {}
                    if "expected_code" in tc and tc["expected_code"] is not None:
                        expected = eval(tc["expected_code"], dict(base_ns))
                    else:
                        expected = tc.get("expected")
                    has_expected = ("expected" in tc and tc["expected"] is not None) or ("expected_code" in tc and tc["expected_code"] is not None) or ("expected" in tc)
                    atol = float(tc.get("atol", 0.0))
                    rtol = float(tc.get("rtol", 1e-7))

                    actual = fn(*args, **kwargs)
                    out_str = _serialize_output(actual)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    signal.setitimer(signal.ITIMER_REAL, 0.0)

                    if not has_expected or _values_equal(actual, expected, atol=atol, rtol=rtol):
                        results.append({
                            "passed": True,
                            "duration_ms": round(dt_ms, 2),
                            "tag": "ok",
                            "error": "",
                            "detail": "",
                            "output": out_str,
                        })
                    else:
                        arg_preview = ", ".join(repr(a)[:200] for a in args)
                        if kwargs:
                            kw_preview = ", ".join(f"{k}={repr(v)[:120]}" for k, v in kwargs.items())
                            arg_preview = f"{arg_preview}, {kw_preview}" if arg_preview else kw_preview
                        fn_label = tc.get("entry_point") or entry_point or "candidate"
                        results.append({
                            "passed": False,
                            "duration_ms": round(dt_ms, 2),
                            "tag": "wrong_output",
                            "error": f"Expected {repr(expected)[:160]}, got {repr(actual)[:160]}",
                            "detail": (
                                f"Test #{idx + 1} ({tname}) failed (Wrong Output).\n"
                                f"Call: {fn_label}({arg_preview[:600]})\n"
                                f"Expected: {repr(expected)[:800]}\n"
                                f"Actual:   {repr(actual)[:800]}"
                            ),
                            "output": out_str,
                        })

                elif kind == "assert_code":
                    run_ns = dict(base_ns)
                    if entry_point:
                        try:
                            resolved_ep = _resolve_callable(base_ns, entry_point)
                            run_ns["candidate"] = resolved_ep
                            if entry_point not in run_ns:
                                run_ns[entry_point] = resolved_ep
                        except Exception:
                            pass
                    if tc.get("setup"):
                        exec(compile(tc["setup"], f"<test_{idx}_setup>", "exec"), run_ns)
                    code_str = tc["code"]
                    capture_expr = tc.get("capture_expr")
                    parsed_assert = _extract_assert_lhs_and_rhs(code_str)

                    out_str = "__PASS__"
                    actual_val = None
                    expected_val = None
                    captured_actual = False
                    captured_expected = False

                    if capture_expr:
                        # Capture raw behavioral output BEFORE running assert_code so
                        # Input-Only Behavioral Clustering gets the true output even if
                        # the assertion fails due to a buggy synthetic expected value.
                        try:
                            actual_val = eval(capture_expr, run_ns)
                            out_str = _serialize_output(actual_val)
                            captured_actual = True
                        except Exception:
                            pass
                        exec(compile(code_str, f"<test_{idx}>", "exec"), run_ns)
                    elif parsed_assert is not None:
                        setup_src, lhs_src, rhs_src, assert_src = parsed_assert
                        if setup_src:
                            exec(compile(setup_src, f"<test_{idx}_body>", "exec"), run_ns)
                        if lhs_src:
                            # Evaluate LHS once and store in __actual_val__ so we avoid calling candidate twice
                            actual_val = eval(lhs_src, run_ns)
                            out_str = _serialize_output(actual_val)
                            captured_actual = True
                            if rhs_src:
                                try:
                                    expected_val = eval(rhs_src, run_ns)
                                    captured_expected = True
                                except Exception:
                                    pass
                            # Replace only the exact LHS inside the assert or run original assert
                            # Re-executing with __actual_val__ avoids duplicate side-effects while preserving exact assertion semantics
                            tree = ast.parse(assert_src)
                            a_node = tree.body[0]
                            run_ns["__ttc_actual__"] = actual_val
                            if isinstance(a_node.test, ast.Compare) and len(a_node.test.ops) == 1:
                                a_node.test.left = ast.Name(id="__ttc_actual__", ctx=ast.Load())
                                ast.fix_missing_locations(tree)
                                exec(compile(tree, f"<test_{idx}_assert>", "exec"), run_ns)
                            elif isinstance(a_node.test, ast.Call) and len(a_node.test.args) >= 2:
                                a_node.test.args[0] = ast.Name(id="__ttc_actual__", ctx=ast.Load())
                                ast.fix_missing_locations(tree)
                                exec(compile(tree, f"<test_{idx}_assert>", "exec"), run_ns)
                            else:
                                exec(compile(assert_src, f"<test_{idx}_assert>", "exec"), run_ns)
                        else:
                            exec(compile(assert_src, f"<test_{idx}_assert>", "exec"), run_ns)
                    else:
                        exec(compile(code_str, f"<test_{idx}>", "exec"), run_ns)

                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    results.append({
                        "passed": True,
                        "duration_ms": round(dt_ms, 2),
                        "tag": "ok",
                        "error": "",
                        "detail": "",
                        "output": out_str,
                    })

                elif kind == "unittest_method":
                    run_ns = dict(base_ns)
                    # Wrap entry_point with lightweight non-intrusive return-value spy for behavioral clustering
                    captured_returns = []
                    if entry_point and entry_point in run_ns and callable(run_ns[entry_point]):
                        _orig_fn = run_ns[entry_point]
                        def _spy_fn(*a, _o=_orig_fn, **kw):
                            res = _o(*a, **kw)
                            if len(captured_returns) < 8:
                                captured_returns.append(res)
                            return res
                        run_ns[entry_point] = _spy_fn

                    test_code = tc["test_code"]
                    exec(compile(test_code, "test_suite.py", "exec"), run_ns)
                    cls_name = tc.get("class_name")
                    method_name = tc["method_name"]
                    test_cls = run_ns.get(cls_name) if cls_name else None
                    if test_cls is None:
                        for v in run_ns.values():
                            if isinstance(v, type) and issubclass(v, unittest.TestCase) and v is not unittest.TestCase:
                                if hasattr(v, method_name):
                                    test_cls = v
                                    break
                    if test_cls is None:
                        raise NameError(f"unittest.TestCase class with method '{method_name}' not found")

                    suite = unittest.TestSuite([test_cls(method_name)])
                    u_res = unittest.TestResult()
                    suite.run(u_res)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    signal.setitimer(signal.ITIMER_REAL, 0.0)

                    out_str = _serialize_output(captured_returns[-1]) if captured_returns else "__PASS__"

                    if u_res.wasSuccessful():
                        results.append({
                            "passed": True,
                            "duration_ms": round(dt_ms, 2),
                            "tag": "ok",
                            "error": "",
                            "detail": "",
                            "output": out_str,
                        })
                    elif u_res.failures:
                        _, tb_str = u_res.failures[0]
                        last_ln = tb_str.strip().splitlines()[-1] if tb_str.strip() else "AssertionError"
                        results.append({
                            "passed": False,
                            "duration_ms": round(dt_ms, 2),
                            "tag": "wrong_output",
                            "error": last_ln[:240],
                            "detail": f"Test #{idx + 1} ({tname}) failed (AssertionError):\n{tb_str[:2400]}",
                            "output": out_str if captured_returns else "__FAIL__",
                        })
                    elif u_res.errors:
                        _, tb_str = u_res.errors[0]
                        last_ln = tb_str.strip().splitlines()[-1] if tb_str.strip() else "RuntimeError"
                        tag = "timeout" if "_TestTimeoutError" in tb_str else "runtime_error"
                        exc_name = last_ln.split(":")[0].strip() if ":" in last_ln else "Error"
                        results.append({
                            "passed": False,
                            "duration_ms": round(dt_ms, 2),
                            "tag": tag,
                            "error": last_ln[:240],
                            "detail": f"Test #{idx + 1} ({tname}) raised an error:\n{tb_str[:2400]}",
                            "output": "__TIMEOUT__" if tag == "timeout" else f"__ERR__:{exc_name}",
                        })
                    else:
                        results.append({
                            "passed": False,
                            "duration_ms": round(dt_ms, 2),
                            "tag": "wrong_output",
                            "error": "Unittest did not succeed",
                            "detail": f"Test #{idx + 1} ({tname}) did not succeed.",
                            "output": "__FAIL__",
                        })

                else:
                    raise ValueError(f"Unknown test kind: {kind}")

        except _TestTimeoutError:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append({
                "passed": False,
                "duration_ms": round(dt_ms, 2),
                "tag": "timeout",
                "error": f"Timeout after {t_timeout:.1f}s",
                "detail": f"Test #{idx + 1} ({tname}) timed out after {t_timeout:.1f}s.\nTest code:\n{str(tc.get('code') or tc.get('args', ''))[:600]}",
                "output": "__TIMEOUT__",
            })
        except AssertionError as e:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tb = traceback.format_exc()
            # Preserve captured actual output if available!
            out_val = out_str if ("out_str" in locals() and locals().get("captured_actual")) else "__FAIL__"
            detail_parts = [f"Test #{idx + 1} ({tname}) failed (AssertionError): {e}"]
            if tc.get("code"):
                detail_parts.append(f"Test code:\n{str(tc['code'])[:600]}")
            if locals().get("captured_expected"):
                detail_parts.append(f"Expected: {repr(locals().get('expected_val'))[:600]}")
            if locals().get("captured_actual"):
                detail_parts.append(f"Actual:   {repr(locals().get('actual_val'))[:600]}")
            detail_parts.append(f"Traceback:\n{tb[:1600]}")
            results.append({
                "passed": False,
                "duration_ms": round(dt_ms, 2),
                "tag": "wrong_output",
                "error": f"AssertionError: {str(e)[:200]}" if str(e) else "AssertionError",
                "detail": "\n".join(detail_parts),
                "output": out_val,
            })
        except Exception as e:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tb = traceback.format_exc()
            results.append({
                "passed": False,
                "duration_ms": round(dt_ms, 2),
                "tag": "runtime_error",
                "error": f"{type(e).__name__}: {str(e)[:200]}",
                "detail": (
                    f"Test #{idx + 1} ({tname}) raised {type(e).__name__}: {e}\n"
                    f"Test:\n{str(tc.get('code') or tc.get('args', ''))[:600]}\n"
                    f"Traceback:\n{tb[:1800]}"
                ),
                "output": f"__ERR__:{type(e).__name__}",
            })
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if idx < 5:
                so = t_out.getvalue()
                se = t_err.getvalue()
                if so:
                    suite_stdout.write(so[:1000])
                if se:
                    suite_stderr.write(se[:1000])

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "results": results,
                "stdout": suite_stdout.getvalue()[:4000],
                "stderr": suite_stderr.getvalue()[:4000],
            },
            f,
            ensure_ascii=False,
        )

if __name__ == "__main__":
    main()
'''


def _run_function_batch(
    code: str,
    tests: List[Dict[str, Any]],
    entry_point: Optional[str],
    timeout_s: float,
    memory_limit_mb: int,
    setup_code: str,
    python_exe: str,
    total_timeout_s: Optional[float],
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Run a batch of function tests in a single isolated subprocess + temp dir."""
    n = len(tests)
    outer_timeout = (
        float(total_timeout_s) + 5.0
        if total_timeout_s is not None
        else max(timeout_s * max(1, min(n, 8)) + 8.0, 15.0)
    )

    with tempfile.TemporaryDirectory(prefix="ttc_func_") as tmpdir:
        harness_path = os.path.join(tmpdir, "_harness.py")
        cfg_path = os.path.join(tmpdir, "_cfg.json")
        res_path = os.path.join(tmpdir, "_res.json")

        with open(harness_path, "w", encoding="utf-8") as f:
            f.write(_FUNC_HARNESS_SCRIPT)

        cfg = {
            "code": code,
            "entry_point": entry_point,
            "setup_code": setup_code,
            "tests": tests,
            "timeout_s": timeout_s,
            "total_timeout_s": total_timeout_s,
            "memory_limit_mb": memory_limit_mb,
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False)

        env = _make_sandbox_env(tmpdir, extra_env=extra_env)
        rc, out, err, timed_out, dt_ms = _run_subprocess_safe(
            [python_exe, "-u", harness_path, cfg_path, res_path],
            cwd=tmpdir,
            env=env,
            timeout_s=outer_timeout,
        )

        if os.path.exists(res_path):
            try:
                with open(res_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                return (
                    payload.get("results", []),
                    payload.get("stdout", "") or out,
                    payload.get("stderr", "") or err,
                )
            except Exception as exc:
                err = f"{err}\nFailed to parse harness output: {exc}"

        # Subprocess crashed hard (segfault, OOM, os._exit, or outer timeout)
        tag = "timeout" if timed_out else "runtime_error"
        msg = (
            f"Subprocess timed out after {outer_timeout:.1f}s"
            if timed_out
            else f"Subprocess exited abnormally (rc={rc}): {_truncate(err.strip(), 300)}"
        )
        fallback = [
            {
                "passed": False,
                "duration_ms": round(dt_ms / max(n, 1), 2),
                "tag": tag,
                "error": msg,
                "detail": f"{msg}\nStderr:\n{_truncate(err.strip(), 1800)}",
                "output": "__TIMEOUT__" if timed_out else f"__ERR__:exit_{rc}",
            }
            for _ in range(n)
        ]
        return fallback, out, err


def run_function_tests(
    code: str,
    tests: List[Dict[str, Any]],
    entry_point: Optional[str] = None,
    timeout_s: float = 5.0,
    memory_limit_mb: int = 1024,
    setup_code: str = "",
    python_exe: Optional[str] = None,
    total_timeout_s: Optional[float] = None,
    isolate_per_test: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> TestRunResult:
    """Run candidate Python code against function/assert/unittest tests in an isolated sandbox."""
    n = len(tests)
    if n == 0:
        return TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            exec_tag="tool_format_error",
            error_summary="No function tests provided",
            first_fail_detail="No test cases were provided to run_function_tests.",
        )

    syn = check_syntax(code)
    if syn is not None:
        summary, detail = syn
        return TestRunResult(
            passed_all=False,
            pass_rate=0.0,
            per_test=[False] * n,
            per_test_durations_ms=[0.0] * n,
            per_test_errors=[summary] * n,
            exec_tag="syntax_error",
            error_summary=summary,
            first_fail_detail=detail,
            outputs=["__SYNTAX_ERROR__"] * n,
        )

    py = get_python_executable(python_exe)
    raw_results: List[Dict[str, Any]] = []
    stdouts: List[str] = []
    stderrs: List[str] = []

    if isolate_per_test:
        overall_start = time.perf_counter()
        for idx, tc in enumerate(tests):
            if total_timeout_s is not None and (time.perf_counter() - overall_start) > total_timeout_s:
                tname = str(tc.get("name") or f"test_{idx + 1}")
                raw_results.append(
                    {
                        "passed": False,
                        "duration_ms": 0.0,
                        "tag": "timeout",
                        "error": f"Skipped due to overall suite budget ({total_timeout_s:.1f}s)",
                        "detail": f"Test #{idx + 1} ({tname}) skipped due to overall suite budget.",
                        "output": "__TIMEOUT__",
                    }
                )
                continue
            t_lim = float(tc.get("timeout_s", timeout_s))
            batch_res, so, se = _run_function_batch(
                code=code,
                tests=[tc],
                entry_point=entry_point,
                timeout_s=t_lim,
                memory_limit_mb=memory_limit_mb,
                setup_code=setup_code,
                python_exe=py,
                total_timeout_s=t_lim + 2.0,
                extra_env=extra_env,
            )
            raw_results.extend(batch_res[:1])
            if so:
                stdouts.append(so[:1500])
            if se:
                stderrs.append(se[:1500])
    else:
        batch_res, so, se = _run_function_batch(
            code=code,
            tests=tests,
            entry_point=entry_point,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            setup_code=setup_code,
            python_exe=py,
            total_timeout_s=total_timeout_s,
            extra_env=extra_env,
        )
        raw_results = batch_res
        if so:
            stdouts.append(so)
        if se:
            stderrs.append(se)

    # Pad if harness exited early before finishing all tests
    while len(raw_results) < n:
        raw_results.append(
            {
                "passed": False,
                "duration_ms": 0.0,
                "tag": "runtime_error",
                "error": "Test did not complete",
                "detail": "Harness exited before executing this test.",
                "output": "__ERR__:incomplete",
            }
        )
    raw_results = raw_results[:n]

    per_test = [bool(r.get("passed", False)) for r in raw_results]
    per_test_durations_ms = [float(r.get("duration_ms", 0.0)) for r in raw_results]
    per_test_errors = [str(r.get("error", "")) for r in raw_results]
    per_test_tags = [str(r.get("tag", "wrong_output")) for r in raw_results]
    outputs = [str(r.get("output", "")) for r in raw_results]

    passed_count = sum(1 for x in per_test if x)
    passed_all = passed_count == n
    exec_tag = _classify_exec_tag(passed_all, per_test, per_test_tags)

    first_error_summary = ""
    first_fail_detail = ""
    if not passed_all:
        for r in raw_results:
            if not r.get("passed", False):
                first_error_summary = str(r.get("error", ""))
                first_fail_detail = str(r.get("detail", ""))
                break

    return TestRunResult(
        passed_all=passed_all,
        pass_rate=passed_count / n,
        per_test=per_test,
        per_test_durations_ms=per_test_durations_ms,
        per_test_errors=per_test_errors,
        exec_tag=exec_tag,
        error_summary=_truncate(first_error_summary, 300),
        first_fail_detail=_truncate(first_fail_detail, MAX_DETAIL_CHARS),
        stdout=_truncate("\n".join(stdouts), MAX_STDOUT_CAPTURE),
        stderr=_truncate("\n".join(stderrs), MAX_STDOUT_CAPTURE),
        outputs=outputs,
    )


# ---------------------------------------------------------------------------
# Synthetic tests matrix runner (CodeT dual-agreement + Input-Only Clustering)
# ---------------------------------------------------------------------------

def _normalize_synthetic_test_for_function(
    st: Dict[str, Any], idx: int, entry_point: Optional[str]
) -> Dict[str, Any]:
    """Convert flexible LLM-generated synthetic test dicts into run_function_tests specs."""
    name = str(st.get("name") or f"syn_{idx + 1}")
    assert_code = st.get("assert_code") or st.get("code")
    if assert_code and isinstance(assert_code, str) and assert_code.strip():
        spec: Dict[str, Any] = {
            "kind": "assert_code",
            "code": assert_code.strip(),
            "name": name,
        }
        if st.get("capture_expr"):
            spec["capture_expr"] = str(st["capture_expr"])
        elif st.get("input") and isinstance(st["input"], str):
            inp_s = st["input"].strip()
            # If `input` is a valid Python expression (e.g. `func(1, 2)`), capture its return value
            if _can_parse(inp_s):
                spec["capture_expr"] = inp_s
        return spec

    # Structured input / expected form
    raw_in = st.get("input")
    has_exp = "expected" in st or "output" in st
    raw_exp = st.get("expected") if "expected" in st else st.get("output")

    # If input is a Python call expression string like "has_close_elements([1, 2], 0.5)"
    if isinstance(raw_in, str):
        s_in = raw_in.strip()
        if entry_point and re.match(rf"^(?:{re.escape(entry_point)}|candidate|Solution\(\)\.{re.escape(entry_point)})\s*\(", s_in):
            if has_exp and raw_exp is not None:
                exp_repr = raw_exp if isinstance(raw_exp, str) and _can_parse(raw_exp) else repr(raw_exp)
                return {
                    "kind": "assert_code",
                    "code": f"assert {s_in} == {exp_repr}",
                    "capture_expr": s_in,
                    "name": name,
                }
            return {
                "kind": "assert_code",
                "code": f"_ = {s_in}",
                "capture_expr": s_in,
                "name": name,
            }
        # Otherwise try parsing string as literal Python args (single arg or tuple of args)
        try:
            parsed = ast.literal_eval(s_in)
            args = list(parsed) if isinstance(parsed, tuple) else [parsed]
            spec = {"kind": "call", "args": args, "name": name}
        except Exception:
            # Could be comma-separated arguments like "[1, 2, 3], 0.5"
            try:
                parsed = ast.literal_eval(f"({s_in},)")
                spec = {"kind": "call", "args": list(parsed), "name": name}
            except Exception:
                spec = {"kind": "call", "args": [raw_in], "name": name}
    elif isinstance(raw_in, dict) and set(raw_in.keys()) <= {"args", "kwargs"}:
        spec = {
            "kind": "call",
            "args": raw_in.get("args", []),
            "kwargs": raw_in.get("kwargs", {}),
            "name": name,
        }
    elif isinstance(raw_in, list):
        spec = {"kind": "call", "args": raw_in, "name": name}
    elif raw_in is None:
        spec = {"kind": "call", "args": [], "name": name}
    else:
        spec = {"kind": "call", "args": [raw_in], "name": name}

    if has_exp:
        if isinstance(raw_exp, str):
            try:
                spec["expected"] = ast.literal_eval(raw_exp)
            except Exception:
                spec["expected"] = raw_exp
        else:
            spec["expected"] = raw_exp
    return spec


def run_synthetic_tests_matrix(
    candidates: List[str],
    synthetic_tests: List[Dict[str, Any]],
    task: TaskItem,
    timeout_s: float = 4.0,
    memory_limit_mb: int = 1024,
    python_exe: Optional[str] = None,
) -> List[List[Dict[str, Any]]]:
    """Run every candidate against every synthetic test.

    Returns `matrix[cand_idx][test_idx]` where each entry is:
        {"passed": bool, "output": str, "error": str, "duration_ms": float}

    Records BOTH `passed` (for CodeT-style assertion scoring) AND canonical `output`
    (for Input-Only Behavioral Clustering, completely ignoring `expected`!).
    """
    n_tests = len(synthetic_tests)
    if not candidates:
        return []
    if n_tests == 0:
        return [[] for _ in candidates]

    matrix: List[List[Dict[str, Any]]] = []
    setup_code = str(task.metadata.get("setup_code", "")) if task.metadata else ""

    if task.task_type == "stdin_stdout":
        norm_tests = [
            {
                "name": str(st.get("name") or f"syn_{i + 1}"),
                "input": str(st.get("input", "")),
                "output": st.get("expected") if "expected" in st else st.get("output"),
            }
            for i, st in enumerate(synthetic_tests)
        ]
        for cand_raw in candidates:
            code = extract_python_code(cand_raw, starter_code=task.starter_code or None) if "```" in cand_raw else cand_raw
            res = run_stdin_stdout_tests(
                code=code,
                tests=norm_tests,
                timeout_s=timeout_s,
                memory_limit_mb=memory_limit_mb,
                python_exe=python_exe,
                total_timeout_s=max(timeout_s * n_tests + 5.0, 20.0),
            )
            row: List[Dict[str, Any]] = []
            for j in range(n_tests):
                row.append(
                    {
                        "passed": res.per_test[j] if j < len(res.per_test) else False,
                        "output": res.outputs[j] if j < len(res.outputs) else "__ERR__:missing",
                        "error": res.per_test_errors[j] if j < len(res.per_test_errors) else "",
                        "duration_ms": res.per_test_durations_ms[j] if j < len(res.per_test_durations_ms) else 0.0,
                    }
                )
            matrix.append(row)
        return matrix

    # Function-style tasks (EvalPlus, LCB functional, BigCodeBench-Hard, SciCode-Verified)
    func_tests = [
        _normalize_synthetic_test_for_function(st, i, task.entry_point)
        for i, st in enumerate(synthetic_tests)
    ]
    for cand_raw in candidates:
        code = extract_python_code(cand_raw, starter_code=task.starter_code or None) if "```" in cand_raw else cand_raw
        res = run_function_tests(
            code=code,
            tests=func_tests,
            entry_point=task.entry_point,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            setup_code=setup_code,
            python_exe=python_exe,
            total_timeout_s=max(timeout_s * n_tests + 5.0, 20.0),
            isolate_per_test=False,
        )
        row = []
        for j in range(n_tests):
            row.append(
                {
                    "passed": res.per_test[j] if j < len(res.per_test) else False,
                    "output": res.outputs[j] if j < len(res.outputs) else "__ERR__:missing",
                    "error": res.per_test_errors[j] if j < len(res.per_test_errors) else "",
                    "duration_ms": res.per_test_durations_ms[j] if j < len(res.per_test_durations_ms) else 0.0,
                }
            )
        matrix.append(row)
    return matrix
