"""Offline evaluation engine for all Lever 4-8 metrics, selectors, sweeps, and CIs.

Computes from unified AttemptRecord & SelectorRecord JSONL logs (both single-turn Tiers 0-2
and Harbor/Pier Tiers 3-4):
- Exact combinatorial Selected@N (N=1,2,4,8) & Oracle@N & Selection Gap
- 4 Selectors: Naive (exact expected tie-break), CodeT dual-agreement, Input-Only Behavioral
  Clustering, Listwise LLM Reranker (both self-verified & fixed gpt-6-luna verified), with
  strict verifier token/cost/latency accounting
- False-Pass / Test Overfitting Rate across N and Parallel vs Sequential Self-Repair
- Visible-Test Bandwidth Sweep (0, 1, 2, all visible tests)
- Heterogeneous Multi-Model Best-of-8 (2 tries x 4 small families) vs Homogeneous 8x1
- Offline Hybrid Escalation Curve (small k tries -> escalate to gpt-6.2-sol @ xhigh on zero-pass)
- Width x Depth (min vs max reasoning effort x N) & Stage-1 Prompt Diversity comparison
- Vectorized Paired Bootstrap 95% CIs (2000 resamples) & paired p-values vs gpt-6.2-sol @ xhigh
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from ttc_study.runners._io_compat import load_attempts_dir, load_selectors_dir
from ttc_study.schemas import AttemptRecord, ModelSpec, SelectorRecord

DEFAULT_NS: Tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_BANDWIDTHS: Tuple[Any, ...] = (0, 1, 2, "all")
LARGE_REF_DEFAULT = "gpt-6.2-sol"
FIXED_VERIFIER_DEFAULT = "gpt-6-luna"


# ---------------------------------------------------------------------------
# Helpers: models, efforts, visible bandwidth, normalization
# ---------------------------------------------------------------------------


def load_model_specs(models_yaml: Optional[Path] = None) -> Dict[str, ModelSpec]:
    if models_yaml is None or not Path(models_yaml).exists():
        return {}
    try:
        from ttc_study.providers import load_models  # type: ignore

        loaded = load_models(models_yaml)
        if isinstance(loaded, dict):
            return loaded
        return {m.id: m for m in loaded}
    except Exception:
        pass
    with Path(models_yaml).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    items = raw.get("models", raw) if isinstance(raw, dict) else raw
    specs: Dict[str, ModelSpec] = {}
    for entry in items:
        spec = ModelSpec(**entry)
        specs[spec.id] = spec
    return specs


def classify_effort_bucket(effort: str, spec: Optional[ModelSpec]) -> str:
    eff = (effort or "").strip().lower()
    if spec is not None:
        if spec.is_large_ref or eff == "xhigh":
            return "xhigh"
        if spec.min_effort and eff == spec.min_effort.lower():
            return "min"
        if spec.max_effort and eff == spec.max_effort.lower():
            return "max"
    if eff in ("none", "minimal", "low", "min"):
        return "min"
    if eff in ("high", "max"):
        return "max"
    if eff == "xhigh":
        return "xhigh"
    return eff or "default"


def visible_score_at_bandwidth(rec: AttemptRecord, bandwidth: Any) -> Tuple[float, bool, bool]:
    """Return (pass_rate, passed_all_visible, has_visible_tests) at given bandwidth (0,1,2,'all')."""
    if bandwidth == 0 or bandwidth == "0":
        return 0.0, False, False

    per_t = rec.visible.per_test
    if per_t:
        if bandwidth == "all":
            sub = per_t
        else:
            k = int(bandwidth)
            sub = per_t[:k]
        if not sub:
            return 0.0, False, False
        passed = sum(1 for x in sub if x)
        rate = passed / len(sub)
        return rate, (passed == len(sub)), True

    # Fallback when per_test vector wasn't populated (e.g., aggregate container check)
    if bandwidth == "all":
        if rec.visible.passed_all or rec.visible.pass_rate > 0.0:
            return float(rec.visible.pass_rate), bool(rec.visible.passed_all), True
        if rec.visible.exec_tag and rec.visible.exec_tag != "ok":
            return 0.0, False, True
    return 0.0, False, False


def _normalize_output_str(val: Any) -> str:
    s = "" if val is None else str(val)
    # Strip trailing spaces on each line and trailing newlines for stable behavioral equivalence
    lines = [ln.rstrip() for ln in s.replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def _classify_cell_error(err: str) -> str:
    e = (err or "").strip().lower()
    if not e:
        return ""
    if "timeout" in e or "tle" in e:
        return "TIMEOUT"
    if "syntax" in e or "indentation" in e:
        return "SYNTAX"
    m = re.search(r"([a-z]+error|exception)", e)
    return m.group(1).upper() if m else "RUNTIME"


def _cell_behavioral_token(cell: Dict[str, Any]) -> Tuple[str, str]:
    """Convert a synthetic-test matrix cell into ('OK', normalized_output) or ('ERR', tag).

    Crucially ignores expected-output mismatches ('Wrong output' / 'AssertionError') so
    Input-Only Behavioral Clustering clusters on actual execution outputs even when the
    synthetic test's expected output is wrong!
    """
    raw_out = cell.get("output")
    out_s = "" if raw_out is None else str(raw_out).strip()
    err_s = str(cell.get("error") or "").strip()

    if out_s.startswith(("__ERR__:", "__TIMEOUT__", "__SYNTAX_ERROR__")):
        return ("ERR", out_s)

    if err_s:
        err_low = err_s.lower()
        is_mismatch_only = (
            "wrong output" in err_low
            or "assertionerror" in err_low
            or "mismatch" in err_low
            or "expected" in err_low
        )
        if not is_mismatch_only and not out_s:
            return ("ERR", _classify_cell_error(err_s))
        if not is_mismatch_only and any(
            tok in err_low
            for tok in (
                "timeout",
                "syntaxerror",
                "indentationerror",
                "runtimeerror",
                "typeerror",
                "valueerror",
                "indexerror",
                "keyerror",
                "zerodivisionerror",
                "nameerror",
                "attributeerror",
                "recursionerror",
                "memoryerror",
                "traceback",
            )
        ):
            return ("ERR", _classify_cell_error(err_s))

    return ("OK", _normalize_output_str(out_s))


def _subset_indices(m: int, n: int, max_exact: int = 500, seed: int = 42) -> List[Tuple[int, ...]]:
    """Return all C(m, n) subsets when <= max_exact, else deterministic subsamples."""
    if n > m or n <= 0:
        return []
    total = math.comb(m, n)
    if total <= max_exact:
        return list(itertools.combinations(range(m), n))
    rng = np.random.default_rng(seed + m * 31 + n)
    seen = set()
    out: List[Tuple[int, ...]] = []
    while len(out) < max_exact:
        sub = tuple(sorted(int(x) for x in rng.choice(m, size=n, replace=False)))
        if sub not in seen:
            seen.add(sub)
            out.append(sub)
    return out


# ---------------------------------------------------------------------------
# Statistical rigor: Paired Bootstrap 95% CIs (2000 resamples) & p-values
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean, "ci_low": lo, "ci_high": hi, "n": n}


def paired_bootstrap_vs_ref(
    method_scores: Dict[Tuple[str, str], float],
    ref_scores: Dict[Tuple[str, str], float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI on (method - ref) and two-sided paired sign-flip p-value."""
    common = sorted(set(method_scores.keys()) & set(ref_scores.keys()))
    n = len(common)
    if n == 0:
        return {
            "n_paired": 0,
            "mean_diff": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
            "p_value": None,
        }
    diffs = np.asarray([method_scores[k] - ref_scores[k] for k in common], dtype=np.float64)
    obs_diff = float(np.mean(diffs))
    if n == 1 or np.allclose(diffs, 0.0):
        return {
            "n_paired": n,
            "mean_diff": obs_diff,
            "diff_ci_low": obs_diff,
            "diff_ci_high": obs_diff,
            "p_value": 1.0 if np.allclose(diffs, 0.0) else 0.5,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = diffs[idx].mean(axis=1)
    ci_low = float(np.quantile(boot_diffs, 0.025))
    ci_high = float(np.quantile(boot_diffs, 0.975))

    # Exact-style Monte Carlo paired sign-flip permutation test (two-sided)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))

    return {
        "n_paired": n,
        "mean_diff": obs_diff,
        "diff_ci_low": ci_low,
        "diff_ci_high": ci_high,
        "p_value": p_val,
    }


# ---------------------------------------------------------------------------
# Core Selector Scoring on a Subset S of Candidates
# ---------------------------------------------------------------------------


def _select_naive_subset(
    subset: Sequence[int],
    vis_rates: Sequence[float],
) -> List[int]:
    max_r = max(vis_rates[i] for i in subset)
    return [i for i in subset if abs(vis_rates[i] - max_r) <= 1e-12]


def _select_codet_subset(
    tied: Sequence[int],
    matrix: Sequence[Sequence[Dict[str, Any]]],
    cand_idx_map: Optional[Dict[int, int]] = None,
) -> List[int]:
    """CodeT dual-agreement over synthetic test matrix (ranks by |cluster| * |passed_tests|)."""
    if len(tied) <= 1 or not matrix:
        return list(tied)

    # Group candidates by exact synthetic test pass signature
    groups: Dict[Tuple[bool, ...], List[int]] = defaultdict(list)
    valid_any = False
    for c in tied:
        row_idx = cand_idx_map.get(c, c) if cand_idx_map is not None else c
        if 0 <= row_idx < len(matrix) and matrix[row_idx]:
            sig = tuple(bool(cell.get("passed", False)) for cell in matrix[row_idx])
            if any(sig):
                valid_any = True
            groups[sig].append(c)
        else:
            groups[()].append(c)

    if not valid_any:
        return list(tied)

    best_score = -1.0
    winners: List[int] = []
    for sig, members in groups.items():
        n_passed = sum(1 for x in sig if x)
        # CodeT Eq. 1 dual-agreement cluster score: |S_x| * |T_y|
        score = float(len(members) * n_passed)
        if score > best_score + 1e-12:
            best_score = score
            winners = list(members)
        elif abs(score - best_score) <= 1e-12:
            winners.extend(members)
    return winners or list(tied)


def _select_input_cluster_subset(
    tied: Sequence[int],
    matrix: Sequence[Sequence[Dict[str, Any]]],
    cand_idx_map: Optional[Dict[int, int]] = None,
) -> List[int]:
    """Input-only behavioral output clustering (completely ignores expected outputs / `passed`)."""
    if len(tied) <= 1 or not matrix:
        return list(tied)

    # Build per-candidate behavioral output vector across synthetic test inputs
    sigs: Dict[int, Tuple[Tuple[str, str], ...]] = {}
    valid_counts: Dict[int, int] = {}
    n_tests = 0
    for c in tied:
        row_idx = cand_idx_map.get(c, c) if cand_idx_map is not None else c
        if 0 <= row_idx < len(matrix) and matrix[row_idx]:
            row = matrix[row_idx]
            n_tests = max(n_tests, len(row))
            vec: List[Tuple[str, str]] = []
            v_cnt = 0
            for cell in row:
                tok = _cell_behavioral_token(cell)
                vec.append(tok)
                if tok[0] == "OK":
                    v_cnt += 1
            sigs[c] = tuple(vec)
            valid_counts[c] = v_cnt
        else:
            sigs[c] = ()
            valid_counts[c] = 0

    if n_tests == 0:
        return list(tied)

    clusters: Dict[Tuple[Tuple[str, str], ...], List[int]] = defaultdict(list)
    for c in tied:
        clusters[sigs[c]].append(c)

    # Score each cluster: (has_valid_outputs, cluster_size, valid_count)
    def _cluster_score(sig: Tuple[Tuple[str, str], ...], members: List[int]) -> Tuple[int, int, int]:
        v_cnt = sum(1 for tag, _ in sig if tag == "OK")
        return (1 if v_cnt > 0 else 0, len(members), v_cnt)

    best_key: Optional[Tuple[int, int, int]] = None
    winners: List[int] = []
    for sig, members in clusters.items():
        sc = _cluster_score(sig, members)
        if best_key is None or sc > best_key:
            best_key = sc
            winners = list(members)
        elif sc == best_key:
            winners.extend(members)

    # If every candidate had a unique full vector (max cluster size == 1),
    # break ties cleanly via per-test majority behavioral agreement across valid outputs!
    if best_key is not None and best_key[1] == 1 and len(winners) > 1:
        agreement_scores: Dict[int, float] = {}
        for c in winners:
            vec_c = sigs[c]
            score = 0.0
            for t_idx in range(len(vec_c)):
                tag_c, val_c = vec_c[t_idx]
                if tag_c != "OK":
                    continue
                # Count how many tied candidates produced the exact same valid output on input t_idx
                peers = sum(
                    1
                    for other in tied
                    if t_idx < len(sigs[other])
                    and sigs[other][t_idx] == ("OK", val_c)
                )
                score += float(peers)
            agreement_scores[c] = score
        max_ag = max(agreement_scores.values())
        winners = [c for c in winners if abs(agreement_scores[c] - max_ag) <= 1e-12]

    return winners or list(tied)


def _select_listwise_subset(
    tied: Sequence[int],
    rerank_rec: Optional[SelectorRecord],
    cand_attempt_indices: Sequence[int],
) -> Tuple[List[int], bool]:
    """Select winner using listwise reranker record.

    Returns (winning_local_indices, reranker_was_invoked).
    """
    if len(tied) <= 1:
        return list(tied), False
    if rerank_rec is None or rerank_rec.rerank_chosen_cand_idx is None:
        return list(tied), False

    # Map original attempt_idx -> local position in candidates list
    chosen_orig = int(rerank_rec.rerank_chosen_cand_idx)
    for local_i in tied:
        if cand_attempt_indices[local_i] == chosen_orig:
            return [local_i], True
    # Also handle case where rerank_chosen_cand_idx stored 0..M-1 local index directly
    if chosen_orig in tied:
        return [chosen_orig], True
    return list(tied), True


# ---------------------------------------------------------------------------
# Task-Level Exact Expectation Evaluation (Parallel Pool)
# ---------------------------------------------------------------------------


def evaluate_parallel_task(
    candidates: Sequence[AttemptRecord],
    n: int,
    bandwidth: Any,
    selector_name: str,
    syn_rec: Optional[SelectorRecord] = None,
    rerank_rec: Optional[SelectorRecord] = None,
) -> Optional[Dict[str, float]]:
    """Compute exact combinatorial expectation over all C(M, N) subsets for one task."""
    m = len(candidates)
    if m < n or n <= 0:
        return None

    vis_info = [visible_score_at_bandwidth(c, bandwidth) for c in candidates]
    vis_rates = [v[0] for v in vis_info]
    vis_all = [v[1] for v in vis_info]
    has_vis = [v[2] for v in vis_info]
    hid_pass = [bool(c.hidden.passed_all) for c in candidates]
    attempt_indices = [int(c.attempt_idx) for c in candidates]

    costs = [float(c.usage.list_cost_usd) for c in candidates]
    actuals = [float(c.usage.actual_spend_usd) for c in candidates]
    lats = [float(c.usage.latency_s) for c in candidates]
    flops = [c.usage.active_flops for c in candidates]
    has_flops = all(f is not None for f in flops)
    prompt_toks = [int(c.usage.prompt_tokens) for c in candidates]
    cached_toks = [int(c.usage.cached_tokens) for c in candidates]
    comp_toks = [int(c.usage.completion_tokens) for c in candidates]
    reas_toks = [int(c.usage.reasoning_tokens) for c in candidates]

    # Exact Oracle@N closed form
    c_pass = sum(1 for h in hid_pass if h)
    oracle_n = 1.0 - (math.comb(m - c_pass, n) / math.comb(m, n)) if (m - c_pass) >= n else 1.0

    # Build candidate index -> matrix row mapping if selector logged candidate_attempt_indices
    cand_row_map: Optional[Dict[int, int]] = None
    syn_matrix: List[List[Dict[str, Any]]] = []
    if syn_rec is not None and syn_rec.candidate_test_matrix:
        syn_matrix = syn_rec.candidate_test_matrix
        logged_ids = syn_rec.extra.get("candidate_attempt_indices")
        if isinstance(logged_ids, list) and len(logged_ids) == len(syn_matrix):
            att_to_row = {int(aid): r_idx for r_idx, aid in enumerate(logged_ids)}
            cand_row_map = {
                local_i: att_to_row.get(attempt_indices[local_i], local_i)
                for local_i in range(m)
            }

    subsets = _subset_indices(m, n)
    n_sub = len(subsets)

    acc_sum = 0.0
    fp_overall_sum = 0.0
    vis_pass_sel_sum = 0.0
    zero_vis_pass_sum = 0.0
    gen_cost_sum = 0.0
    gen_actual_sum = 0.0
    gen_flops_sum = 0.0
    gen_lat_sum = 0.0
    ver_cost_sum = 0.0
    ver_actual_sum = 0.0
    ver_flops_sum = 0.0
    ver_lat_sum = 0.0
    ver_prompt_sum = 0.0
    ver_comp_sum = 0.0

    ver_rec: Optional[SelectorRecord] = None
    if selector_name.startswith(("codet_", "cluster_")):
        ver_rec = syn_rec
    elif selector_name.startswith("rerank_"):
        ver_rec = rerank_rec

    for sub in subsets:
        tied = _select_naive_subset(sub, vis_rates)
        ver_triggered = False

        if n > 1 and len(tied) > 1:
            if selector_name.startswith("codet_"):
                winners = _select_codet_subset(tied, syn_matrix, cand_row_map)
                ver_triggered = syn_rec is not None
            elif selector_name.startswith("cluster_"):
                winners = _select_input_cluster_subset(tied, syn_matrix, cand_row_map)
                ver_triggered = syn_rec is not None
            elif selector_name.startswith("rerank_"):
                winners, ver_triggered = _select_listwise_subset(
                    tied, rerank_rec, attempt_indices
                )
            else:
                winners = tied
        else:
            winners = tied

        # Exact uniform tie-break expectation over winners
        k_win = max(1, len(winners))
        sub_acc = sum(1.0 for w in winners if hid_pass[w]) / k_win
        sub_vis_pass = sum(1.0 for w in winners if (has_vis[w] and vis_all[w])) / k_win
        sub_fp = (
            sum(1.0 for w in winners if (has_vis[w] and vis_all[w] and not hid_pass[w]))
            / k_win
        )
        any_vis_all = any(has_vis[i] and vis_all[i] for i in sub)
        if not any_vis_all:
            zero_vis_pass_sum += 1.0

        acc_sum += sub_acc
        vis_pass_sel_sum += sub_vis_pass
        fp_overall_sum += sub_fp

        gen_cost_sum += sum(costs[i] for i in sub)
        gen_actual_sum += sum(actuals[i] for i in sub)
        if has_flops:
            gen_flops_sum += sum(float(flops[i] or 0.0) for i in sub)
        # Parallel wall-clock latency is max across concurrent attempts
        gen_lat_sum += max(lats[i] for i in sub)

        if ver_triggered and ver_rec is not None:
            ver_cost_sum += float(ver_rec.usage.list_cost_usd)
            ver_actual_sum += float(ver_rec.usage.actual_spend_usd)
            if ver_rec.usage.active_flops is not None:
                ver_flops_sum += float(ver_rec.usage.active_flops)
            ver_lat_sum += float(ver_rec.usage.latency_s)
            ver_prompt_sum += float(ver_rec.usage.prompt_tokens)
            ver_comp_sum += float(ver_rec.usage.completion_tokens)

    # Linearity of expectation for token sums
    scale_n = n / float(m)
    mean_gen_prompt = sum(prompt_toks) * scale_n
    mean_gen_cached = sum(cached_toks) * scale_n
    mean_gen_comp = sum(comp_toks) * scale_n
    mean_gen_reas = sum(reas_toks) * scale_n

    mean_ver_cost = ver_cost_sum / n_sub
    mean_ver_actual = ver_actual_sum / n_sub
    mean_ver_lat = ver_lat_sum / n_sub
    mean_ver_flops = ver_flops_sum / n_sub
    mean_gen_cost = gen_cost_sum / n_sub
    mean_gen_actual = gen_actual_sum / n_sub
    mean_gen_lat = gen_lat_sum / n_sub
    mean_gen_flops = (gen_flops_sum / n_sub) if has_flops else None

    total_flops: Optional[float] = None
    if mean_gen_flops is not None:
        total_flops = mean_gen_flops + mean_ver_flops

    selected_acc = acc_sum / n_sub
    return {
        "selected_acc": selected_acc,
        "oracle_acc": oracle_n,
        "selection_gap": oracle_n - selected_acc,
        "false_pass_overall": fp_overall_sum / n_sub,
        "vis_pass_selected": vis_pass_sel_sum / n_sub,
        "zero_vis_pass_rate": zero_vis_pass_sum / n_sub,
        "gen_list_cost_usd": mean_gen_cost,
        "verifier_list_cost_usd": mean_ver_cost,
        "list_cost_usd": mean_gen_cost + mean_ver_cost,
        "actual_spend_usd": mean_gen_actual + mean_ver_actual,
        "active_flops": total_flops if total_flops is not None else float("nan"),
        "has_flops": 1.0 if total_flops is not None else 0.0,
        "latency_s": mean_gen_lat + mean_ver_lat,
        "prompt_tokens": mean_gen_prompt + (ver_prompt_sum / n_sub),
        "cached_tokens": mean_gen_cached,
        "completion_tokens": mean_gen_comp + (ver_comp_sum / n_sub),
        "reasoning_tokens": mean_gen_reas,
    }


# ---------------------------------------------------------------------------
# Sequential Self-Repair Evaluation up to Turn Budget K
# ---------------------------------------------------------------------------


def evaluate_repair_task(
    turns: Sequence[AttemptRecord],
    max_turns: int,
    bandwidth: Any = "all",
) -> Optional[Dict[str, float]]:
    """Evaluate sequential self-repair trajectory up to `max_turns` turns.

    Stops early at the first turn passing 100% of visible tests (within `max_turns`).
    If no turn passes all visible tests, selects the turn with highest visible pass rate
    (preferring the latest turn on ties, matching realistic developer workflow).
    """
    ordered = sorted(turns, key=lambda r: r.turn_idx)
    if not ordered:
        return None
    prefix = [r for r in ordered if r.turn_idx < max_turns]
    if not prefix:
        return None

    executed: List[AttemptRecord] = []
    chosen: Optional[AttemptRecord] = None
    for rec in prefix:
        executed.append(rec)
        rate, passed_all, has_vis = visible_score_at_bandwidth(rec, bandwidth)
        if has_vis and passed_all:
            chosen = rec
            break

    if chosen is None:
        # Pick highest visible pass rate; break ties by latest turn (most repaired)
        best_r = -1.0
        for rec in executed:
            rate, _, _ = visible_score_at_bandwidth(rec, bandwidth)
            if rate >= best_r - 1e-12:
                best_r = rate
                chosen = rec

    assert chosen is not None
    _, c_vis_all, c_has_vis = visible_score_at_bandwidth(chosen, bandwidth)
    sel_acc = 1.0 if chosen.hidden.passed_all else 0.0
    oracle_acc = 1.0 if any(r.hidden.passed_all for r in executed) else 0.0
    fp_overall = 1.0 if (c_has_vis and c_vis_all and not chosen.hidden.passed_all) else 0.0
    vis_pass_sel = 1.0 if (c_has_vis and c_vis_all) else 0.0
    zero_vis = 0.0 if any(visible_score_at_bandwidth(r, bandwidth)[1] for r in executed) else 1.0

    flops_list = [r.usage.active_flops for r in executed]
    has_flops = all(f is not None for f in flops_list)
    total_prompt = sum(r.usage.prompt_tokens for r in executed)
    total_cached = sum(r.usage.cached_tokens for r in executed)

    return {
        "selected_acc": sel_acc,
        "oracle_acc": oracle_acc,
        "selection_gap": oracle_acc - sel_acc,
        "false_pass_overall": fp_overall,
        "vis_pass_selected": vis_pass_sel,
        "zero_vis_pass_rate": zero_vis,
        "list_cost_usd": sum(r.usage.list_cost_usd for r in executed),
        "actual_spend_usd": sum(r.usage.actual_spend_usd for r in executed),
        "active_flops": sum(float(f or 0.0) for f in flops_list) if has_flops else float("nan"),
        "has_flops": 1.0 if has_flops else 0.0,
        # Sequential wall-clock latency sums across turns
        "latency_s": sum(r.usage.latency_s for r in executed),
        "turns_used": float(len(executed)),
        "prompt_tokens": float(total_prompt),
        "cached_tokens": float(total_cached),
        "cache_hit_rate": (total_cached / total_prompt) if total_prompt > 0 else 0.0,
        "completion_tokens": float(sum(r.usage.completion_tokens for r in executed)),
        "reasoning_tokens": float(sum(r.usage.reasoning_tokens for r in executed)),
    }


# ---------------------------------------------------------------------------
# Aggregation + Offline Analyses
# ---------------------------------------------------------------------------


def _aggregate_task_metrics(
    per_task: Dict[Tuple[str, str], Dict[str, float]],
    ref_scores: Dict[Tuple[str, str], float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate per-task metrics with paired bootstrap 95% CIs and p-value vs large ref."""
    if not per_task:
        return {}
    keys = sorted(per_task.keys())
    n_tasks = len(keys)

    sel_vals = [per_task[k]["selected_acc"] for k in keys]
    ora_vals = [per_task[k]["oracle_acc"] for k in keys]
    gap_vals = [per_task[k]["selection_gap"] for k in keys]
    fp_vals = [per_task[k]["false_pass_overall"] for k in keys]
    vp_vals = [per_task[k]["vis_pass_selected"] for k in keys]
    zv_vals = [per_task[k]["zero_vis_pass_rate"] for k in keys]

    sel_ci = bootstrap_ci(sel_vals, n_resamples=n_resamples, seed=seed)
    ora_ci = bootstrap_ci(ora_vals, n_resamples=n_resamples, seed=seed + 1)

    sel_map = {k: per_task[k]["selected_acc"] for k in keys}
    vs_ref = paired_bootstrap_vs_ref(sel_map, ref_scores, n_resamples=n_resamples, seed=seed + 2)

    vp_sum = sum(vp_vals)
    fp_sum = sum(fp_vals)
    fp_given_vis = (fp_sum / vp_sum) if vp_sum > 1e-12 else 0.0

    has_flops_all = all(per_task[k].get("has_flops", 0.0) > 0.5 for k in keys)
    mean_flops = (
        float(np.mean([per_task[k]["active_flops"] for k in keys])) if has_flops_all else None
    )

    out: Dict[str, Any] = {
        "n_tasks": n_tasks,
        "selected_acc": round(sel_ci["mean"], 6),
        "selected_ci_low": round(sel_ci["ci_low"], 6),
        "selected_ci_high": round(sel_ci["ci_high"], 6),
        "oracle_acc": round(ora_ci["mean"], 6),
        "oracle_ci_low": round(ora_ci["ci_low"], 6),
        "oracle_ci_high": round(ora_ci["ci_high"], 6),
        "selection_gap": round(float(np.mean(gap_vals)), 6),
        "false_pass_rate": round(float(np.mean(fp_vals)), 6),
        "false_pass_given_vis_pass": round(fp_given_vis, 6),
        "vis_pass_rate": round(float(np.mean(vp_vals)), 6),
        "zero_vis_pass_rate": round(float(np.mean(zv_vals)), 6),
        "mean_list_cost_usd": round(float(np.mean([per_task[k]["list_cost_usd"] for k in keys])), 8),
        "total_list_cost_usd": round(float(sum(per_task[k]["list_cost_usd"] for k in keys)), 6),
        "mean_verifier_cost_usd": round(
            float(np.mean([per_task[k].get("verifier_list_cost_usd", 0.0) for k in keys])), 8
        ),
        "mean_actual_spend_usd": round(
            float(np.mean([per_task[k]["actual_spend_usd"] for k in keys])), 8
        ),
        "mean_active_flops": mean_flops,
        "mean_latency_s": round(float(np.mean([per_task[k]["latency_s"] for k in keys])), 4),
        "mean_prompt_tokens": round(float(np.mean([per_task[k]["prompt_tokens"] for k in keys])), 2),
        "mean_cached_tokens": round(float(np.mean([per_task[k]["cached_tokens"] for k in keys])), 2),
        "mean_completion_tokens": round(
            float(np.mean([per_task[k]["completion_tokens"] for k in keys])), 2
        ),
        "mean_reasoning_tokens": round(
            float(np.mean([per_task[k]["reasoning_tokens"] for k in keys])), 2
        ),
        "n_paired_vs_sol": vs_ref["n_paired"],
        "diff_vs_sol": round(vs_ref["mean_diff"], 6) if vs_ref["mean_diff"] is not None else None,
        "diff_vs_sol_ci_low": (
            round(vs_ref["diff_ci_low"], 6) if vs_ref["diff_ci_low"] is not None else None
        ),
        "diff_vs_sol_ci_high": (
            round(vs_ref["diff_ci_high"], 6) if vs_ref["diff_ci_high"] is not None else None
        ),
        "p_value_vs_sol": round(vs_ref["p_value"], 6) if vs_ref["p_value"] is not None else None,
    }
    if "turns_used" in per_task[keys[0]]:
        out["mean_turns_used"] = round(
            float(np.mean([per_task[k]["turns_used"] for k in keys])), 3
        )
        out["mean_cache_hit_rate"] = round(
            float(np.mean([per_task[k]["cache_hit_rate"] for k in keys])), 4
        )
    return out


def compute_hybrid_escalation(
    grouped_parallel: Dict[Tuple[str, str, str], Dict[Tuple[str, str], List[AttemptRecord]]],
    sol_by_task: Dict[Tuple[str, str], AttemptRecord],
    syn_index: Dict[Tuple[str, str, str, str, str, str], SelectorRecord],
    rerank_index: Dict[Tuple[str, str, str, str, str, str], SelectorRecord],
    models: Dict[str, ModelSpec],
    ns: Sequence[int] = DEFAULT_NS,
    n_resamples: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Offline Hybrid Escalation Curve: small model k tries -> escalate to Sol iff 0 pass visible."""
    if not sol_by_task:
        return []
    sol_ref_scores = {tk: (1.0 if rec.hidden.passed_all else 0.0) for tk, rec in sol_by_task.items()}
    sol_mean_acc = float(np.mean(list(sol_ref_scores.values())))
    sol_mean_cost = float(np.mean([r.usage.list_cost_usd for r in sol_by_task.values()]))

    rows: List[Dict[str, Any]] = []
    for (model_id, effort, mode), task_map in sorted(grouped_parallel.items()):
        spec = models.get(model_id)
        if spec and spec.is_large_ref:
            continue
        if model_id == LARGE_REF_DEFAULT or mode == "repair":
            continue

        for k in ns:
            per_task: Dict[Tuple[str, str], Dict[str, float]] = {}
            for tk, cands in task_map.items():
                if tk not in sol_by_task or len(cands) < k:
                    continue
                sol_rec = sol_by_task[tk]
                sol_pass = 1.0 if sol_rec.hidden.passed_all else 0.0
                sol_cost = float(sol_rec.usage.list_cost_usd)
                sol_actual = float(sol_rec.usage.actual_spend_usd)
                sol_lat = float(sol_rec.usage.latency_s)

                vis_info = [visible_score_at_bandwidth(c, "all") for c in cands]
                vis_rates = [v[0] for v in vis_info]
                vis_all = [v[1] for v in vis_info]
                has_vis = [v[2] for v in vis_info]
                hid_pass = [bool(c.hidden.passed_all) for c in cands]

                subsets = _subset_indices(len(cands), k)
                acc_s = 0.0
                esc_s = 0.0
                cost_s = 0.0
                actual_s = 0.0
                lat_s = 0.0
                for sub in subsets:
                    small_cost = sum(float(cands[i].usage.list_cost_usd) for i in sub)
                    small_act = sum(float(cands[i].usage.actual_spend_usd) for i in sub)
                    small_lat = max(float(cands[i].usage.latency_s) for i in sub)
                    any_pass_vis = any(has_vis[i] and vis_all[i] for i in sub)
                    if any_pass_vis:
                        tied = _select_naive_subset(sub, vis_rates)
                        sub_acc = sum(1.0 for w in tied if hid_pass[w]) / len(tied)
                        acc_s += sub_acc
                        cost_s += small_cost
                        actual_s += small_act
                        lat_s += small_lat
                    else:
                        esc_s += 1.0
                        acc_s += sol_pass
                        cost_s += small_cost + sol_cost
                        actual_s += small_act + sol_actual
                        lat_s += small_lat + sol_lat

                n_sub = len(subsets)
                per_task[tk] = {
                    "selected_acc": acc_s / n_sub,
                    "escalation_rate": esc_s / n_sub,
                    "list_cost_usd": cost_s / n_sub,
                    "actual_spend_usd": actual_s / n_sub,
                    "latency_s": lat_s / n_sub,
                }

            if not per_task:
                continue
            tkeys = sorted(per_task.keys())
            acc_vals = [per_task[t]["selected_acc"] for t in tkeys]
            ci = bootstrap_ci(acc_vals, n_resamples=n_resamples, seed=seed)
            vs_sol = paired_bootstrap_vs_ref(
                {t: per_task[t]["selected_acc"] for t in tkeys},
                sol_ref_scores,
                n_resamples=n_resamples,
                seed=seed + 3,
            )
            mean_cost = float(np.mean([per_task[t]["list_cost_usd"] for t in tkeys]))
            mean_lat = float(np.mean([per_task[t]["latency_s"] for t in tkeys]))
            esc_rate = float(np.mean([per_task[t]["escalation_rate"] for t in tkeys]))
            sol_matched_acc = float(np.mean([sol_ref_scores[t] for t in tkeys]))
            sol_matched_cost = float(np.mean([sol_by_task[t].usage.list_cost_usd for t in tkeys]))

            rows.append(
                {
                    "scope": "overall",
                    "model_id": model_id,
                    "reasoning_effort": effort,
                    "effort_bucket": classify_effort_bucket(effort, spec),
                    "mode": mode,
                    "k_small": k,
                    "n_tasks": len(tkeys),
                    "accuracy": round(ci["mean"], 6),
                    "ci_low": round(ci["ci_low"], 6),
                    "ci_high": round(ci["ci_high"], 6),
                    "escalation_rate": round(esc_rate, 6),
                    "mean_list_cost_usd": round(mean_cost, 8),
                    "mean_latency_s": round(mean_lat, 4),
                    "sol_matched_acc": round(sol_matched_acc, 6),
                    "sol_matched_cost_usd": round(sol_matched_cost, 8),
                    "pct_of_sol_accuracy": round(
                        (ci["mean"] / sol_matched_acc * 100.0) if sol_matched_acc > 0 else 0.0, 2
                    ),
                    "pct_of_sol_cost": round(
                        (mean_cost / sol_matched_cost * 100.0) if sol_matched_cost > 0 else 0.0, 2
                    ),
                    "diff_vs_sol": (
                        round(vs_sol["mean_diff"], 6) if vs_sol["mean_diff"] is not None else None
                    ),
                    "p_value_vs_sol": (
                        round(vs_sol["p_value"], 6) if vs_sol["p_value"] is not None else None
                    ),
                }
            )
    return rows


def compute_multimodel_ensemble(
    grouped_parallel: Dict[Tuple[str, str, str], Dict[Tuple[str, str], List[AttemptRecord]]],
    models: Dict[str, ModelSpec],
    sol_ref_scores: Dict[Tuple[str, str], float],
    target_n: int = 8,
    n_draws: int = 64,
    n_resamples: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Heterogeneous Multi-Model Best-of-8 (e.g., 2 tries x 4 small families) vs Homogeneous 8x1."""
    # Group parallel small models by effort bucket ("min" or "max")
    by_bucket: Dict[str, Dict[str, Dict[Tuple[str, str], List[AttemptRecord]]]] = defaultdict(dict)
    for (model_id, effort, mode), task_map in grouped_parallel.items():
        if mode != "parallel":
            continue
        spec = models.get(model_id)
        if (spec and spec.is_large_ref) or model_id == LARGE_REF_DEFAULT:
            continue
        bucket = classify_effort_bucket(effort, spec)
        if bucket in ("min", "max"):
            by_bucket[bucket][model_id] = task_map

    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    for bucket, model_maps in sorted(by_bucket.items()):
        model_ids = sorted(model_maps.keys())
        if len(model_ids) < 2:
            continue

        # Prefer 4 families (2 tries x 4 = 8); if fewer than 4 small models exist, use all available
        combo_size = 4 if len(model_ids) >= 4 else (2 if len(model_ids) >= 2 else len(model_ids))
        tries_per_model = max(1, target_n // combo_size)
        effective_n = combo_size * tries_per_model

        # Cap combinations to at most 10 diverse 4-model ensembles
        combos = list(itertools.combinations(model_ids, combo_size))[:10]

        for combo in combos:
            common_tasks = set.intersection(*(set(model_maps[m].keys()) for m in combo))
            common_tasks = {
                tk
                for tk in common_tasks
                if all(len(model_maps[m][tk]) >= tries_per_model for m in combo)
            }
            if not common_tasks:
                continue

            per_task_ens: Dict[Tuple[str, str], Dict[str, float]] = {}
            for tk in sorted(common_tasks):
                # Average over `n_draws` independent draws of `tries_per_model` per family
                acc_s = 0.0
                ora_s = 0.0
                fp_s = 0.0
                vp_s = 0.0
                zv_s = 0.0
                cost_s = 0.0
                act_s = 0.0
                lat_s = 0.0
                flops_s = 0.0
                has_flops_task = True
                pt_s = 0.0
                ct_s = 0.0
                comp_s = 0.0
                reas_s = 0.0

                for _ in range(n_draws):
                    pool: List[AttemptRecord] = []
                    for m_id in combo:
                        cands_m = model_maps[m_id][tk]
                        idxs = rng.choice(len(cands_m), size=tries_per_model, replace=False)
                        pool.extend(cands_m[int(i)] for i in idxs)

                    vis_info = [visible_score_at_bandwidth(c, "all") for c in pool]
                    vis_rates = [v[0] for v in vis_info]
                    vis_all = [v[1] for v in vis_info]
                    has_vis = [v[2] for v in vis_info]
                    hid_pass = [bool(c.hidden.passed_all) for c in pool]

                    tied = _select_naive_subset(list(range(len(pool))), vis_rates)
                    k_win = len(tied)
                    acc_s += sum(1.0 for w in tied if hid_pass[w]) / k_win
                    ora_s += 1.0 if any(hid_pass) else 0.0
                    vp_s += sum(1.0 for w in tied if (has_vis[w] and vis_all[w])) / k_win
                    fp_s += (
                        sum(1.0 for w in tied if (has_vis[w] and vis_all[w] and not hid_pass[w]))
                        / k_win
                    )
                    if not any(has_vis[i] and vis_all[i] for i in range(len(pool))):
                        zv_s += 1.0

                    cost_s += sum(float(c.usage.list_cost_usd) for c in pool)
                    act_s += sum(float(c.usage.actual_spend_usd) for c in pool)
                    lat_s += max(float(c.usage.latency_s) for c in pool)
                    if all(c.usage.active_flops is not None for c in pool):
                        flops_s += sum(float(c.usage.active_flops or 0.0) for c in pool)
                    else:
                        has_flops_task = False
                    pt_s += sum(c.usage.prompt_tokens for c in pool)
                    ct_s += sum(c.usage.cached_tokens for c in pool)
                    comp_s += sum(c.usage.completion_tokens for c in pool)
                    reas_s += sum(c.usage.reasoning_tokens for c in pool)

                per_task_ens[tk] = {
                    "selected_acc": acc_s / n_draws,
                    "oracle_acc": ora_s / n_draws,
                    "selection_gap": (ora_s - acc_s) / n_draws,
                    "false_pass_overall": fp_s / n_draws,
                    "vis_pass_selected": vp_s / n_draws,
                    "zero_vis_pass_rate": zv_s / n_draws,
                    "list_cost_usd": cost_s / n_draws,
                    "actual_spend_usd": act_s / n_draws,
                    "active_flops": (flops_s / n_draws) if has_flops_task else float("nan"),
                    "has_flops": 1.0 if has_flops_task else 0.0,
                    "latency_s": lat_s / n_draws,
                    "prompt_tokens": pt_s / n_draws,
                    "cached_tokens": ct_s / n_draws,
                    "completion_tokens": comp_s / n_draws,
                    "reasoning_tokens": reas_s / n_draws,
                }

            agg = _aggregate_task_metrics(
                per_task_ens, sol_ref_scores, n_resamples=n_resamples, seed=seed
            )
            agg.update(
                {
                    "ensemble_id": "+".join(combo),
                    "models": list(combo),
                    "effort_bucket": bucket,
                    "tries_per_model": tries_per_model,
                    "total_n": effective_n,
                    "selector": "naive",
                }
            )
            rows.append(agg)

    return rows


# ---------------------------------------------------------------------------
# Master Offline Evaluation Pipeline
# ---------------------------------------------------------------------------


def evaluate_all(
    attempts: Sequence[AttemptRecord],
    selectors: Sequence[SelectorRecord],
    models: Dict[str, ModelSpec],
    *,
    ns: Sequence[int] = DEFAULT_NS,
    bandwidths: Sequence[Any] = DEFAULT_BANDWIDTHS,
    n_resamples: int = 2000,
    seed: int = 42,
    large_ref_model: str = LARGE_REF_DEFAULT,
    fixed_verifier_model: str = FIXED_VERIFIER_DEFAULT,
) -> Dict[str, Any]:
    """Run complete offline analysis across all Levers 4-8."""
    # Group attempts:
    # - Parallel / prompt_div: (model_id, reasoning_effort, mode) -> (benchmark, task_id) -> [AttemptRecord]
    # - Repair: (model_id, reasoning_effort) -> (benchmark, task_id) -> [AttemptRecord sorted by turn_idx]
    grouped_parallel: Dict[Tuple[str, str, str], Dict[Tuple[str, str], List[AttemptRecord]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    grouped_repair: Dict[Tuple[str, str], Dict[Tuple[str, str], List[AttemptRecord]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    task_tier_map: Dict[Tuple[str, str], int] = {}

    for rec in attempts:
        tk = (rec.benchmark, rec.task_id)
        task_tier_map[tk] = int(rec.tier)
        if rec.mode == "repair":
            grouped_repair[(rec.model_id, rec.reasoning_effort)][tk].append(rec)
        else:
            grouped_parallel[(rec.model_id, rec.reasoning_effort, rec.mode)][tk].append(rec)

    for task_map in grouped_parallel.values():
        for tk in task_map:
            task_map[tk].sort(key=lambda r: (r.attempt_idx, r.turn_idx))
    for task_map in grouped_repair.values():
        for tk in task_map:
            task_map[tk].sort(key=lambda r: (r.turn_idx, r.attempt_idx))

    # Index SelectorRecords by (benchmark, task_id, gen_model, gen_effort, ver_model, mode)
    syn_index: Dict[Tuple[str, str, str, str, str, str], SelectorRecord] = {}
    rerank_index: Dict[Tuple[str, str, str, str, str, str], SelectorRecord] = {}
    for sr in selectors:
        mode_tag = str(sr.extra.get("mode", "parallel"))
        k = (
            sr.benchmark,
            sr.task_id,
            sr.generator_model_id,
            sr.generator_effort,
            sr.verifier_model_id,
            mode_tag,
        )
        if sr.selector_type == "synthetic_tests":
            syn_index[k] = sr
        elif sr.selector_type == "listwise_rerank":
            rerank_index[k] = sr

    # Extract Large Reference baseline (gpt-6.2-sol @ xhigh, N=1)
    sol_by_task: Dict[Tuple[str, str], AttemptRecord] = {}
    for (m_id, eff, mode), task_map in grouped_parallel.items():
        spec = models.get(m_id)
        if m_id == large_ref_model or (spec and spec.is_large_ref):
            for tk, cands in task_map.items():
                if cands:
                    sol_by_task[tk] = cands[0]
    sol_ref_scores = {tk: (1.0 if r.hidden.passed_all else 0.0) for tk, r in sol_by_task.items()}

    # Helper to resolve selector_record for (task, model, effort, mode, selector_name)
    def _lookup_selectors(
        tk: Tuple[str, str],
        model_id: str,
        effort: str,
        mode: str,
        selector_name: str,
    ) -> Tuple[Optional[SelectorRecord], Optional[SelectorRecord]]:
        bench, tid = tk
        if selector_name.endswith("_self"):
            ver_id = model_id
        elif selector_name.endswith("_luna"):
            ver_id = fixed_verifier_model
        else:
            return None, None
        key = (bench, tid, model_id, effort, ver_id, mode)
        syn = syn_index.get(key)
        rer = rerank_index.get(key)
        # Fallback if selector logged mode="parallel" while evaluating another mode
        if syn is None and mode != "parallel":
            syn = syn_index.get((bench, tid, model_id, effort, ver_id, "parallel"))
        if rer is None and mode != "parallel":
            rer = rerank_index.get((bench, tid, model_id, effort, ver_id, "parallel"))
        return syn, rer

    selector_variants = [
        "naive",
        "codet_self",
        "codet_luna",
        "cluster_self",
        "cluster_luna",
        "rerank_self",
        "rerank_luna",
    ]

    main_rows: List[Dict[str, Any]] = []
    bandwidth_rows: List[Dict[str, Any]] = []

    # 1. Parallel & Prompt-Div evaluations across overall / tier / benchmark
    for (model_id, effort, mode), task_map in sorted(grouped_parallel.items()):
        spec = models.get(model_id)
        is_ref = bool(spec and spec.is_large_ref) or model_id == large_ref_model
        effort_bucket = classify_effort_bucket(effort, spec)
        model_ns = [1] if is_ref else list(ns)

        # Determine which selector variants actually have data (always include naive)
        active_selectors = ["naive"]
        if not is_ref:
            for sel in selector_variants[1:]:
                ver_id = model_id if sel.endswith("_self") else fixed_verifier_model
                idx = syn_index if sel.startswith(("codet_", "cluster_")) else rerank_index
                has_any = any(
                    (tk[0], tk[1], model_id, effort, ver_id, mode) in idx
                    for tk in task_map
                )
                if has_any:
                    active_selectors.append(sel)

        # Evaluate at default bandwidth="all" for main_rows
        for sel in active_selectors:
            for n in model_ns:
                per_task_all: Dict[Tuple[str, str], Dict[str, float]] = {}
                for tk, cands in task_map.items():
                    syn, rer = _lookup_selectors(tk, model_id, effort, mode, sel)
                    res = evaluate_parallel_task(
                        cands, n=n, bandwidth="all", selector_name=sel, syn_rec=syn, rerank_rec=rer
                    )
                    if res is not None:
                        per_task_all[tk] = res

                if not per_task_all:
                    continue

                # Emit overall, per-tier, and per-benchmark rows
                scopes: List[Tuple[str, str, Dict[Tuple[str, str], Dict[str, float]]]] = [
                    ("overall", "all", per_task_all)
                ]
                tiers = sorted({task_tier_map[tk] for tk in per_task_all})
                for tier in tiers:
                    sub = {tk: v for tk, v in per_task_all.items() if task_tier_map[tk] == tier}
                    scopes.append(("tier", f"tier_{tier}", sub))
                benches = sorted({tk[0] for tk in per_task_all})
                for b in benches:
                    sub = {tk: v for tk, v in per_task_all.items() if tk[0] == b}
                    scopes.append(("benchmark", b, sub))

                for scope_type, scope_val, sub_dict in scopes:
                    agg = _aggregate_task_metrics(
                        sub_dict, sol_ref_scores, n_resamples=n_resamples, seed=seed
                    )
                    agg.update(
                        {
                            "scope_type": scope_type,
                            "scope": scope_val,
                            "model_id": model_id,
                            "provider": spec.provider if spec else next(iter(task_map.values()))[0].provider,
                            "stage": spec.stage if spec else 0,
                            "promo_free": bool(spec.promo_free) if spec else False,
                            "is_large_ref": is_ref,
                            "active_params_b": spec.active_params_b if spec else None,
                            "reasoning_effort": effort,
                            "effort_bucket": effort_bucket,
                            "mode": mode,
                            "selector": sel,
                            "n": n,
                        }
                    )
                    main_rows.append(agg)

        # 2. Visible-Test Bandwidth Sweep (0, 1, 2, all) for parallel small models
        if not is_ref and mode == "parallel":
            for bw in bandwidths:
                for sel in active_selectors:
                    for n in model_ns:
                        per_task_bw: Dict[Tuple[str, str], Dict[str, float]] = {}
                        for tk, cands in task_map.items():
                            syn, rer = _lookup_selectors(tk, model_id, effort, mode, sel)
                            res = evaluate_parallel_task(
                                cands, n=n, bandwidth=bw, selector_name=sel, syn_rec=syn, rerank_rec=rer
                            )
                            if res is not None:
                                per_task_bw[tk] = res
                        if not per_task_bw:
                            continue

                        bw_scopes: List[Tuple[str, str, Dict[Tuple[str, str], Dict[str, float]]]] = [
                            ("overall", "all", per_task_bw)
                        ]
                        for b in sorted({tk[0] for tk in per_task_bw}):
                            bw_scopes.append(
                                ("benchmark", b, {tk: v for tk, v in per_task_bw.items() if tk[0] == b})
                            )

                        for scope_type, scope_val, sub_dict in bw_scopes:
                            agg = _aggregate_task_metrics(
                                sub_dict, sol_ref_scores, n_resamples=n_resamples, seed=seed
                            )
                            agg.update(
                                {
                                    "scope_type": scope_type,
                                    "scope": scope_val,
                                    "model_id": model_id,
                                    "reasoning_effort": effort,
                                    "effort_bucket": effort_bucket,
                                    "selector": sel,
                                    "bandwidth": str(bw),
                                    "n": n,
                                }
                            )
                            bandwidth_rows.append(agg)

    # 3. Sequential Self-Repair evaluations (matched budget N = 1, 2, 4, 8 turns)
    repair_rows: List[Dict[str, Any]] = []
    for (model_id, effort), task_map in sorted(grouped_repair.items()):
        spec = models.get(model_id)
        effort_bucket = classify_effort_bucket(effort, spec)
        for max_t in ns:
            per_task_rep: Dict[Tuple[str, str], Dict[str, float]] = {}
            for tk, turns in task_map.items():
                res = evaluate_repair_task(turns, max_turns=max_t, bandwidth="all")
                if res is not None:
                    per_task_rep[tk] = res
            if not per_task_rep:
                continue

            scopes = [("overall", "all", per_task_rep)]
            for tier in sorted({task_tier_map[tk] for tk in per_task_rep}):
                scopes.append(
                    ("tier", f"tier_{tier}", {tk: v for tk, v in per_task_rep.items() if task_tier_map[tk] == tier})
                )
            for b in sorted({tk[0] for tk in per_task_rep}):
                scopes.append(
                    ("benchmark", b, {tk: v for tk, v in per_task_rep.items() if tk[0] == b})
                )

            for scope_type, scope_val, sub_dict in scopes:
                agg = _aggregate_task_metrics(
                    sub_dict, sol_ref_scores, n_resamples=n_resamples, seed=seed
                )
                agg.update(
                    {
                        "scope_type": scope_type,
                        "scope": scope_val,
                        "model_id": model_id,
                        "provider": spec.provider if spec else next(iter(task_map.values()))[0].provider,
                        "stage": spec.stage if spec else 0,
                        "promo_free": bool(spec.promo_free) if spec else False,
                        "is_large_ref": False,
                        "active_params_b": spec.active_params_b if spec else None,
                        "reasoning_effort": effort,
                        "effort_bucket": effort_bucket,
                        "mode": "repair",
                        "selector": "sequential_repair",
                        "n": max_t,
                    }
                )
                main_rows.append(agg)
                repair_rows.append(agg)

    # 4. Repair vs Parallel matched-task head-to-head comparison
    repair_vs_parallel_rows: List[Dict[str, Any]] = []
    for (model_id, effort), rep_task_map in sorted(grouped_repair.items()):
        par_task_map = grouped_parallel.get((model_id, effort, "parallel"))
        if not par_task_map:
            continue
        spec = models.get(model_id)
        effort_bucket = classify_effort_bucket(effort, spec)
        common_tks = sorted(set(rep_task_map.keys()) & set(par_task_map.keys()))
        if not common_tks:
            continue

        for budget in ns:
            rep_scores: Dict[Tuple[str, str], float] = {}
            par_scores: Dict[Tuple[str, str], float] = {}
            rep_metrics: Dict[Tuple[str, str], Dict[str, float]] = {}
            par_metrics: Dict[Tuple[str, str], Dict[str, float]] = {}
            for tk in common_tks:
                r_res = evaluate_repair_task(rep_task_map[tk], max_turns=budget)
                p_res = evaluate_parallel_task(
                    par_task_map[tk], n=budget, bandwidth="all", selector_name="naive"
                )
                if r_res is not None and p_res is not None:
                    rep_scores[tk] = r_res["selected_acc"]
                    par_scores[tk] = p_res["selected_acc"]
                    rep_metrics[tk] = r_res
                    par_metrics[tk] = p_res
            if not rep_metrics:
                continue
            paired = paired_bootstrap_vs_ref(
                rep_scores, par_scores, n_resamples=n_resamples, seed=seed
            )
            keys = sorted(rep_metrics.keys())
            repair_vs_parallel_rows.append(
                {
                    "model_id": model_id,
                    "reasoning_effort": effort,
                    "effort_bucket": effort_bucket,
                    "budget_n": budget,
                    "n_tasks": len(keys),
                    "parallel_acc": round(float(np.mean([par_metrics[k]["selected_acc"] for k in keys])), 6),
                    "repair_acc": round(float(np.mean([rep_metrics[k]["selected_acc"] for k in keys])), 6),
                    "diff_repair_minus_parallel": (
                        round(paired["mean_diff"], 6) if paired["mean_diff"] is not None else None
                    ),
                    "diff_ci_low": (
                        round(paired["diff_ci_low"], 6) if paired["diff_ci_low"] is not None else None
                    ),
                    "diff_ci_high": (
                        round(paired["diff_ci_high"], 6) if paired["diff_ci_high"] is not None else None
                    ),
                    "p_value": round(paired["p_value"], 6) if paired["p_value"] is not None else None,
                    "parallel_false_pass": round(
                        float(np.mean([par_metrics[k]["false_pass_overall"] for k in keys])), 6
                    ),
                    "repair_false_pass": round(
                        float(np.mean([rep_metrics[k]["false_pass_overall"] for k in keys])), 6
                    ),
                    "parallel_cost_usd": round(
                        float(np.mean([par_metrics[k]["list_cost_usd"] for k in keys])), 8
                    ),
                    "repair_cost_usd": round(
                        float(np.mean([rep_metrics[k]["list_cost_usd"] for k in keys])), 8
                    ),
                    "parallel_latency_s": round(
                        float(np.mean([par_metrics[k]["latency_s"] for k in keys])), 4
                    ),
                    "repair_latency_s": round(
                        float(np.mean([rep_metrics[k]["latency_s"] for k in keys])), 4
                    ),
                    "repair_mean_turns": round(
                        float(np.mean([rep_metrics[k]["turns_used"] for k in keys])), 3
                    ),
                    "repair_cache_hit_rate": round(
                        float(np.mean([rep_metrics[k]["cache_hit_rate"] for k in keys])), 4
                    ),
                }
            )

    # 5. Stage 1 Prompt Diversity Comparison (prompt_div vs parallel on same model/effort)
    prompt_div_rows: List[Dict[str, Any]] = []
    for (model_id, effort, mode), div_map in sorted(grouped_parallel.items()):
        if mode != "prompt_div":
            continue
        base_map = grouped_parallel.get((model_id, effort, "parallel"))
        if not base_map:
            continue
        common_tks = sorted(set(div_map.keys()) & set(base_map.keys()))
        if not common_tks:
            continue
        for n in ns:
            div_scores: Dict[Tuple[str, str], float] = {}
            base_scores: Dict[Tuple[str, str], float] = {}
            div_ora: List[float] = []
            base_ora: List[float] = []
            for tk in common_tks:
                d_res = evaluate_parallel_task(div_map[tk], n=n, bandwidth="all", selector_name="naive")
                b_res = evaluate_parallel_task(base_map[tk], n=n, bandwidth="all", selector_name="naive")
                if d_res and b_res:
                    div_scores[tk] = d_res["selected_acc"]
                    base_scores[tk] = b_res["selected_acc"]
                    div_ora.append(d_res["oracle_acc"])
                    base_ora.append(b_res["oracle_acc"])
            if not div_scores:
                continue
            paired = paired_bootstrap_vs_ref(
                div_scores, base_scores, n_resamples=n_resamples, seed=seed
            )
            prompt_div_rows.append(
                {
                    "model_id": model_id,
                    "reasoning_effort": effort,
                    "n": n,
                    "n_tasks": len(div_scores),
                    "parallel_selected_acc": round(float(np.mean(list(base_scores.values()))), 6),
                    "prompt_div_selected_acc": round(float(np.mean(list(div_scores.values()))), 6),
                    "parallel_oracle_acc": round(float(np.mean(base_ora)), 6),
                    "prompt_div_oracle_acc": round(float(np.mean(div_ora)), 6),
                    "diff_div_minus_base": (
                        round(paired["mean_diff"], 6) if paired["mean_diff"] is not None else None
                    ),
                    "diff_ci_low": (
                        round(paired["diff_ci_low"], 6) if paired["diff_ci_low"] is not None else None
                    ),
                    "diff_ci_high": (
                        round(paired["diff_ci_high"], 6) if paired["diff_ci_high"] is not None else None
                    ),
                    "p_value": round(paired["p_value"], 6) if paired["p_value"] is not None else None,
                }
            )

    # 6. Width x Depth Grid (extract overall + tier rows comparing min vs max across N)
    width_vs_depth_rows = [
        {
            "scope_type": r["scope_type"],
            "scope": r["scope"],
            "model_id": r["model_id"],
            "effort_bucket": r["effort_bucket"],
            "reasoning_effort": r["reasoning_effort"],
            "mode": r["mode"],
            "selector": r["selector"],
            "n": r["n"],
            "n_tasks": r["n_tasks"],
            "selected_acc": r["selected_acc"],
            "selected_ci_low": r["selected_ci_low"],
            "selected_ci_high": r["selected_ci_high"],
            "oracle_acc": r["oracle_acc"],
            "selection_gap": r["selection_gap"],
            "mean_list_cost_usd": r["mean_list_cost_usd"],
            "mean_active_flops": r["mean_active_flops"],
            "mean_latency_s": r["mean_latency_s"],
            "mean_completion_tokens": r["mean_completion_tokens"],
            "mean_reasoning_tokens": r["mean_reasoning_tokens"],
        }
        for r in main_rows
        if r["mode"] == "parallel" and r["selector"] == "naive" and not r["is_large_ref"]
    ]

    # 7. Offline Hybrid Escalation Curve
    hybrid_rows = compute_hybrid_escalation(
        grouped_parallel=grouped_parallel,
        sol_by_task=sol_by_task,
        syn_index=syn_index,
        rerank_index=rerank_index,
        models=models,
        ns=ns,
        n_resamples=n_resamples,
        seed=seed,
    )

    # 8. Heterogeneous Multi-Model Best-of-8
    ensemble_rows = compute_multimodel_ensemble(
        grouped_parallel=grouped_parallel,
        models=models,
        sol_ref_scores=sol_ref_scores,
        target_n=8,
        n_resamples=n_resamples,
        seed=seed,
    )

    return {
        "metadata": {
            "n_attempt_records": len(attempts),
            "n_selector_records": len(selectors),
            "n_sol_reference_tasks": len(sol_by_task),
            "bootstrap_resamples": n_resamples,
            "seed": seed,
            "large_ref_model": large_ref_model,
            "fixed_verifier_model": fixed_verifier_model,
        },
        "main_results": main_rows,
        "bandwidth_sweep": bandwidth_rows,
        "repair_vs_parallel": repair_vs_parallel_rows,
        "prompt_diversity": prompt_div_rows,
        "width_vs_depth": width_vs_depth_rows,
        "hybrid_escalation": hybrid_rows,
        "multimodel_ensemble": ensemble_rows,
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Union of keys in deterministic insertion order
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                for k, v in row.items()
            }
            writer.writerow(flat)


def export_analysis(summary: Dict[str, Any], out_dir: Path) -> Dict[str, Path]:
    """Write summary.json and clean CSV tables to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    paths["summary_json"] = json_path

    csv_exports = {
        "main_results": "main_results.csv",
        "bandwidth_sweep": "bandwidth_sweep.csv",
        "hybrid_escalation": "hybrid_escalation.csv",
        "multimodel_ensemble": "multimodel_ensemble.csv",
        "width_vs_depth": "width_vs_depth.csv",
        "repair_vs_parallel": "repair_vs_parallel.csv",
        "prompt_diversity": "prompt_diversity.csv",
    }
    for key, fname in csv_exports.items():
        p = out_dir / fname
        _write_csv(p, summary.get(key, []))
        paths[key] = p
    return paths


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run full offline Lever 4-8 evaluation on saved JSONL logs."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--selectors-dir", type=Path, default=Path("data/selectors"))
    parser.add_argument("--models-yaml", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/analysis"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    models = load_model_specs(args.models_yaml)
    attempts = load_attempts_dir(args.runs_dir)
    selectors = load_selectors_dir(args.selectors_dir)

    summary = evaluate_all(
        attempts=attempts,
        selectors=selectors,
        models=models,
        n_resamples=args.bootstrap,
        seed=args.seed,
    )
    paths = export_analysis(summary, args.out_dir)

    print(
        f"Evaluated {len(attempts)} attempts & {len(selectors)} selector records -> "
        f"{paths['summary_json']}"
    )
    overall_naive = [
        r
        for r in summary["main_results"]
        if r["scope_type"] == "overall"
        and r["selector"] in ("naive", "sequential_repair")
    ]
    if overall_naive:
        print("\nOverall Headline Summary:")
        print(
            f"{'Model':24s} {'Effort':8s} {'Mode':10s} {'N':>2s} "
            f"{'Sel@N':>8s} {'Ora@N':>8s} {'Gap':>7s} {'FP%':>7s} {'$/task':>10s}"
        )
        for r in overall_naive:
            print(
                f"{r['model_id']:24s} {r['effort_bucket']:8s} {r['mode']:10s} {r['n']:2d} "
                f"{r['selected_acc']*100:7.1f}% {r['oracle_acc']*100:7.1f}% "
                f"{r['selection_gap']*100:6.1f}% {r['false_pass_rate']*100:6.1f}% "
                f"${r['mean_list_cost_usd']:9.5f}"
            )


if __name__ == "__main__":
    main()
