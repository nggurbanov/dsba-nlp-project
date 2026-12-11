"""SciCode-Verified (`shhu2001/SciCode-Verified`, v2.2) benchmark adapter.

Loads all 64 human-verified scientific coding problems (287 scored sub-steps, 885 total
verified unit tests) paired with the v2.2 `test_data_cleaned.h5` grading targets.
Vendors the official `scicode.compare.cmp` comparison helpers and HDF5 target loader so
tests execute cleanly in our isolated subprocess sandbox without an external SciCode repo.

Splits each problem cleanly into 1–2 individually runnable `visible_tests` vs all remaining
verified sub-step tests as `hidden_tests` (supporting offline comparison of 0, 1, and 2
visible tests).
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ttc_study.sandbox import extract_python_code, run_function_tests
from ttc_study.schemas import TaskItem, TestRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "data" / "cache"
CACHE_FILE = CACHE_DIR / "scicode_verified_v2.2_v1.json"

DATASET_REPO = "shhu2001/SciCode-Verified"
DATASET_REVISION = "v2.2"

# Matches official SciCode-Verified harness (`eval_clean/run_deepseek_eval.py`):
# these 3 helper steps are provided verbatim and never scored.
SKIP_STEPS = {("13", 5), ("62", 0), ("76", 2)}
UNSCORED_HELPER_BASE_URL = (
    "https://raw.githubusercontent.com/flyingwagner/scicode-verified/main/eval_clean/vendor/eval_data"
)

# Vendored official SciCode-Verified runtime support (scicode.compare.cmp + HDF5 loader)
SCICODE_RUNTIME_SETUP = r'''
import sys as _sys
import types as _types
import h5py as _h5py
import numpy as _np
import scipy.sparse as _sp_sparse
try:
    import sympy as _sympy
except Exception:
    _sympy = None

def _sc_process_symbol_in_dict(d):
    new_dict = {}
    for key, value in d.items():
        new_dict[key] = value
        if _sympy is not None and isinstance(value, _sympy.Symbol):
            new_dict[key] = str(value)
        if _sympy is not None and isinstance(key, _sympy.Symbol):
            new_dict[str(key)] = d[key]
            new_dict.pop(key, None)
    return new_dict

def _sc_are_dicts_close(dict1, dict2, atol=1e-8, rtol=1e-5):
    dict1 = _sc_process_symbol_in_dict(dict1)
    dict2 = _sc_process_symbol_in_dict(dict2)
    if dict1.keys() != dict2.keys():
        return False
    for key in dict1:
        value1 = dict1[key]
        value2 = dict2[key]
        if (_sympy is not None and isinstance(value1, _sympy.Symbol)) or isinstance(value1, str):
            if not value1 == value2:
                return False
        elif isinstance(value1, (_sp_sparse.csr_matrix, _sp_sparse.csc_matrix, _sp_sparse.bsr_matrix, _sp_sparse.coo_matrix)):
            if not _np.allclose(value1.toarray(), value2.toarray(), atol=atol, rtol=rtol):
                return False
        else:
            try:
                if not _np.allclose(value1, value2, atol=atol, rtol=rtol):
                    return False
            except ValueError:
                if not value1 == value2:
                    return False
    return True

def _sc_are_csc_matrix_close(matrix1, matrix2):
    return _np.allclose(matrix1.toarray(), matrix2.toarray())

def _sc_cmp_tuple_or_list(var1, var2):
    if len(var1) != len(var2):
        return False
    for v1, v2 in zip(var1, var2):
        if isinstance(v1, dict):
            if not _sc_are_dicts_close(v1, v2):
                return False
        elif isinstance(v1, (_sp_sparse.csr_matrix, _sp_sparse.csc_matrix)):
            if not _sc_are_csc_matrix_close(v1, v2):
                return False
        elif isinstance(v1, bool):
            if not v1 == v2:
                return False
        else:
            try:
                if not _np.allclose(v1, v2):
                    return False
            except ValueError:
                if not v1 == v2:
                    return False
    return True

# Register `scicode.compare.cmp` in sys.modules so test imports work cleanly
_mod_scicode = _types.ModuleType("scicode")
_mod_compare = _types.ModuleType("scicode.compare")
_mod_cmp = _types.ModuleType("scicode.compare.cmp")
_mod_cmp.are_dicts_close = _sc_are_dicts_close
_mod_cmp.process_symbol_in_dict = _sc_process_symbol_in_dict
_mod_cmp.are_csc_matrix_close = _sc_are_csc_matrix_close
_mod_cmp.cmp_tuple_or_list = _sc_cmp_tuple_or_list
_mod_compare.cmp = _mod_cmp
_mod_scicode.compare = _mod_compare
_sys.modules["scicode"] = _mod_scicode
_sys.modules["scicode.compare"] = _mod_compare
_sys.modules["scicode.compare.cmp"] = _mod_cmp

def _sc_process_hdf5_list(group):
    return [group[key][()] for key in group.keys()]

def _sc_process_hdf5_sparse_matrix(group):
    data = group["data"][()]
    shape = tuple(group["shape"][()])
    if "row" in group and "col" in group:
        return _sp_sparse.coo_matrix((data, (group["row"][()], group["col"][()])), shape=shape)
    elif "blocksize" in group:
        return _sp_sparse.bsr_matrix(
            (data, group["indices"][()], group["indptr"][()]),
            shape=shape,
            blocksize=tuple(group["blocksize"][()]),
        )
    else:
        return _sp_sparse.csr_matrix((data, group["indices"][()], group["indptr"][()]), shape=shape)

def _sc_process_hdf5_dict(group):
    out = {}
    for key, obj in group.items():
        if isinstance(obj, _h5py.Group):
            out[key] = _sc_process_hdf5_sparse_matrix(obj["sparse_matrix"])
        elif isinstance(obj[()], bytes):
            out[key] = obj[()].decode("utf-8", errors="strict")
        else:
            try:
                out[float(key)] = obj[()]
            except ValueError:
                out[key] = obj[()]
    return out

def _sc_process_hdf5_datagroup(group):
    for key in group.keys():
        if key == "list":
            return _sc_process_hdf5_list(group[key])
        if key == "sparse_matrix":
            return _sc_process_hdf5_sparse_matrix(group[key])
        return _sc_process_hdf5_dict(group)

def __scicode_load_target(step_id, test_idx, h5py_file):
    with _h5py.File(h5py_file, "r") as f:
        group_path = f"{step_id}/test{test_idx + 1}"
        if not isinstance(f[group_path], _h5py.Group):
            raise FileNotFoundError(f"Path {group_path} not found in {h5py_file}")
        group = f[group_path]
        num_keys = list(group.keys())
        if len(num_keys) == 1:
            subgroup = group[num_keys[0]]
            if isinstance(subgroup, _h5py.Dataset):
                val = subgroup[()]
                return val.decode("utf-8", errors="strict") if isinstance(val, bytes) else val
            elif isinstance(subgroup, _h5py.Group):
                return _sc_process_hdf5_datagroup(subgroup)
        var_lst = []
        for key in num_keys:
            subgroup = group[key]
            if isinstance(subgroup, _h5py.Dataset):
                val = subgroup[()]
                var_lst.append(val.decode("utf-8", errors="strict") if isinstance(val, bytes) else val)
            elif isinstance(subgroup, _h5py.Group):
                var_lst.append(_sc_process_hdf5_datagroup(subgroup))
        return tuple(var_lst)
'''


def _extract_entry_name(function_header: str) -> Optional[str]:
    m = re.search(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", function_header or "")
    return m.group(1) if m else None


def _fetch_unscored_helper(step_id: str) -> str:
    url = f"{UNSCORED_HELPER_BASE_URL}/{step_id}.txt"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ttc-coding-study/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _ensure_h5_path() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=DATASET_REPO,
        filename="test_data_cleaned.h5",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


def _format_scicode_prompt(
    row: Dict[str, Any],
    unscored_helpers: Dict[str, str],
) -> Tuple[str, str, Optional[str]]:
    """Build single-turn scientific coding prompt, starter imports/helpers, and main entry_point."""
    pid = str(row["problem_id"])
    pname = str(row.get("problem_name") or f"Problem_{pid}")
    deps = (row.get("required_dependencies") or "").strip()
    desc_main = (row.get("problem_description_main") or "").strip()
    bg_main = (row.get("problem_background_main") or "").strip()

    parts: List[str] = [f"# SciCode-Verified Problem {pid}: {pname}"]
    if desc_main:
        parts.append(f"## Overview\n{desc_main}")
    if bg_main:
        parts.append(bg_main)
    if deps:
        parts.append(f"## Required Dependencies\n```python\n{deps}\n```")

    starter_parts: List[str] = []
    if deps:
        starter_parts.append(deps)

    step_sections: List[str] = ["## Functions / Classes to Implement (in order)"]
    last_entry: Optional[str] = None

    for k, sub in enumerate(row["sub_steps"]):
        sid = str(sub["step_number"])
        s_desc = (sub.get("step_description_prompt") or "").strip()
        s_bg = (sub.get("step_background") or "").strip()
        f_hdr = (sub.get("function_header") or "").strip()
        ret_line = (sub.get("return_line") or "").strip()

        if (pid, k) in SKIP_STEPS:
            helper_code = unscored_helpers.get(sid, "").strip()
            if helper_code:
                # Strip duplicate imports from helper so starter_code stays clean
                clean_helper = re.sub(
                    r"^\s*(?:import\s+.*|from\s+.*\s+import\s+.*)\n?",
                    "",
                    helper_code,
                    flags=re.MULTILINE,
                ).strip()
                starter_parts.append(clean_helper)
                step_sections.append(
                    f"### Step {sid} (Pre-provided Helper — already defined; do not change its API)\n"
                    f"```python\n{clean_helper}\n```"
                )
            continue

        ename = _extract_entry_name(f_hdr)
        if ename:
            last_entry = ename

        sec = [f"### Step {sid}"]
        if s_desc:
            sec.append(s_desc)
        if s_bg and s_bg != bg_main:
            sec.append(s_bg)
        if f_hdr:
            hdr_block = f"{f_hdr}\n    ...\n{ret_line}" if ret_line else f_hdr
            sec.append(f"Signature:\n```python\n{hdr_block}\n```")
        step_sections.append("\n\n".join(sec))

    parts.append("\n\n".join(step_sections))
    parts.append(
        "Implement ALL required functions/classes above in a single self-contained Python 3 module "
        "including all required imports, preserving exact function/class names, parameter signatures, "
        "and return types."
    )

    starter_code = "\n\n".join(p for p in starter_parts if p).strip()
    return "\n\n".join(parts), starter_code, last_entry


def _split_scicode_tests(
    row: Dict[str, Any], h5_path: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Build all verified sub-step tests and split 1–2 visible vs remaining hidden tests."""
    pid = str(row["problem_id"])
    scored_steps: List[Tuple[str, List[str]]] = []
    for k, sub in enumerate(row["sub_steps"]):
        if (pid, k) in SKIP_STEPS:
            continue
        tcs = list(sub.get("test_cases") or [])
        if tcs:
            scored_steps.append((str(sub["step_number"]), tcs))

    # Flatten into (step_id, test_idx, tc_code)
    flat: List[Tuple[str, int, str]] = []
    step_first_indices: List[int] = []
    for sid, tcs in scored_steps:
        step_first_indices.append(len(flat))
        for ti, tc in enumerate(tcs):
            flat.append((sid, ti, tc))

    n_total = len(flat)
    if n_total >= 4:
        if len(scored_steps) >= 2:
            # 1st test of first scored step + 1st test of last scored step
            vis_indices = {step_first_indices[0], step_first_indices[-1]}
        else:
            vis_indices = {0, 1}
    else:
        vis_indices = {0}

    visible_tests: List[Dict[str, Any]] = []
    hidden_tests: List[Dict[str, Any]] = []

    for global_i, (sid, ti, tc_code) in enumerate(flat):
        setup_line = (
            f"target = __scicode_load_target({sid!r}, {ti}, {h5_path!r})"
            if "target" in tc_code
            else ""
        )
        test_dict: Dict[str, Any] = {
            "kind": "assert_code",
            "name": f"step_{sid}_test{ti + 1}",
            "step_id": sid,
            "test_idx": ti,
            "setup": setup_line,
            "code": tc_code,
        }
        if global_i in vis_indices:
            visible_tests.append(test_dict)
        else:
            hidden_tests.append(test_dict)

    return visible_tests, hidden_tests, len(scored_steps)


def _load_or_build_cache() -> List[Dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h5_path = _ensure_h5_path()

    if CACHE_FILE.exists():
        with CACHE_FILE.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        # Ensure h5_path points to existing local file
        if cached and Path(cached[0].get("h5_path", "")).exists():
            return cached

    from datasets import load_dataset

    ds = load_dataset(DATASET_REPO, revision=DATASET_REVISION, split="test")

    # Fetch the 3 small pre-provided unscored helpers (13.6, 62.1, 76.3)
    unscored_helpers = {
        sid: _fetch_unscored_helper(sid) for sid in ("13.6", "62.1", "76.3")
    }

    records: List[Dict[str, Any]] = []
    for row in ds:
        pid = str(row["problem_id"])
        prompt, starter_code, entry_point = _format_scicode_prompt(row, unscored_helpers)
        visible_tests, hidden_tests, n_scored_steps = _split_scicode_tests(row, h5_path)

        records.append(
            {
                "task_id": f"SciCode/{pid}",
                "problem_id": pid,
                "problem_name": str(row.get("problem_name") or ""),
                "prompt": prompt,
                "starter_code": starter_code,
                "required_dependencies": (row.get("required_dependencies") or "").strip(),
                "entry_point": entry_point,
                "visible_tests": visible_tests,
                "hidden_tests": hidden_tests,
                "n_sub_steps": len(row["sub_steps"]),
                "n_scored_steps": n_scored_steps,
                "h5_path": h5_path,
            }
        )

    with CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    return records


def load_tasks(limit: Optional[int] = None, seed: int = 42) -> List[TaskItem]:
    """Load all 64 SciCode-Verified v2.2 problems (or first `limit` problems in canonical order)."""
    _ = seed
    records = _load_or_build_cache()
    if limit is not None:
        records = records[:limit]

    tasks: List[TaskItem] = []
    for rec in records:
        # Candidate setup: required imports + pre-provided unscored helper (if any for 13/62/76)
        cand_setup = SCICODE_RUNTIME_SETUP + "\n" + rec["starter_code"] + "\n"
        tasks.append(
            TaskItem(
                task_id=rec["task_id"],
                benchmark="scicode_verified",
                tier=2,
                prompt=rec["prompt"],
                task_type="function",
                entry_point=rec["entry_point"],
                starter_code=rec["required_dependencies"],
                visible_tests=rec["visible_tests"],
                hidden_tests=rec["hidden_tests"],
                reference_solution=None,
                metadata={
                    "source": DATASET_REPO,
                    "revision": DATASET_REVISION,
                    "problem_id": rec["problem_id"],
                    "problem_name": rec["problem_name"],
                    "n_sub_steps": rec["n_sub_steps"],
                    "n_scored_steps": rec["n_scored_steps"],
                    "h5_path": rec["h5_path"],
                    "setup_code": cand_setup,
                },
            )
        )
    return tasks


def evaluate_task(
    task: TaskItem,
    code: str,
    split: str = "visible",
    visible_count: Optional[int] = None,
    timeout_s: float = 30.0,
    memory_limit_mb: int = 2048,
) -> TestRunResult:
    """Evaluate a candidate on SciCode-Verified visible (1–2 tests) or hidden tests."""
    clean_code = extract_python_code(code, starter_code=task.starter_code or None)
    setup_code = str(task.metadata.get("setup_code", SCICODE_RUNTIME_SETUP))

    if split == "visible":
        tests = list(task.visible_tests)
        if visible_count is not None:
            tests = tests[:visible_count]
        if not tests:
            return TestRunResult(
                passed_all=True,
                pass_rate=1.0,
                per_test=[],
                per_test_durations_ms=[],
                per_test_errors=[],
                exec_tag="ok",
                outputs=[],
            )
        total_to = max(timeout_s * len(tests) + 10.0, 45.0)
    elif split == "hidden":
        tests = list(task.hidden_tests)
        total_to = 120.0
    else:
        raise ValueError(f"Unsupported split: {split!r} (expected 'visible' or 'hidden')")

    return run_function_tests(
        code=clean_code,
        tests=tests,
        entry_point=task.entry_point,
        timeout_s=timeout_s,
        memory_limit_mb=memory_limit_mb,
        setup_code=setup_code,
        total_timeout_s=total_to,
        isolate_per_test=False,
    )
