"""Phase 4 General Subroutine Crystallization Living Core — Hierarchical Composition.

STRICT FIRST-PRINCIPLES DESIGN (ZERO CHEATING):
  - Reuses the exact frozen Phase 1 nested proposer checkpoint (`/tmp/nested_proposer_v2.pt`,
    383K params, zero retraining, zero task leakage) + Phase 3 Dual-Proposer TTT (`P_live`).
  - Subroutine library starts 100% EMPTY `[]` on every task (ZERO hand-seeded subroutines,
    ZERO task skeletons, ZERO symbolic inverters, ZERO `max`/`min`/`range` VM shortcuts).
  - Generalizes Phase 2 (`H_a ± H_b`) to true hierarchical subroutine calls:
      1. Context Call (`mem[0] = S(x); run H_outer(x)`):
         Crystallizes a discovered compact subroutine `S`, runs `S(x)` into `mem[0]`, and
         synthesizes `H_outer` using the EXACT SAME frozen proposer `P` (which sees `mem[0] = S(x)`
         directly in its trace features). Unlocks 2-pass global-context algorithms (e.g. LC 453).
      2. Pipeline Call (`y = scan(S, x); run H_outer(y)`):
         Runs single-pass `S` as a stream transform producing `y[t] = focus_t`, and synthesizes
         `H_outer` on the transformed stream `y` using the exact same `P`. Unlocks `f(g(x))`
         multi-stage pipelines (e.g. sum of prefix maximums, max of prefix sums).
      3. Additive Meet-in-the-Middle (`H_a ± H_b`, from Phase 2) & Direct Single Programs.
  - All candidate programs (single, additive, context, pipeline) must pass full
    Scale-Escalating Falsification (`L -> 2L -> 4L -> 8L`) and 100% unseen OOD verification.
  - Strict Head-to-Head A/B Benchmark (Phase 3 Baseline vs. Phase 4 Subroutine Core):
      1. 10 Unseen Random Hierarchical Programs (5 Context + 5 Pipeline, `pure_goal`, 0 examples)
      2. LC 453 (Minimum Moves to Equal Array Elements, Medium, `pure_goal`, 0 examples)
      3. Count Elements Strictly Below Global Max (2-pass Context, `pure_goal`, 0 examples)
      4. Sum of Prefix Maximums (2-stage Pipeline, `pure_goal`, 0 examples)
      5. Regression Checks: LC 907 & LC 2104 (`pure_goal`, 0 examples)
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import random
import sys
import time
from typing import Any, Callable

import torch

import test_nested_living_core as base
import test_compositional_living_core as comp
import test_ttt_living_core as ttt

# Allow unpickling NestedHypothesis saved from __main__
NestedHypothesis = base.NestedHypothesis


# ---------------------------------------------------------------------------
# 1. Context-Initialized Execution & Trace Encoding (Zero Changes to Frozen P)
# ---------------------------------------------------------------------------
def run_hypothesis_ctx(
    h: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    seq: list[int],
    init_mem0: int = 0,
    init_mem0_seq: list[int] | None = None,
) -> tuple[int, tuple[int, ...], int, bool, set[int]]:
    focus = 0
    m_size = max(1, h.m_size) if (init_mem0 != 0 or init_mem0_seq is not None or h.m_size > 0) else 0
    mem = [0] * m_size
    if m_size > 0:
        mem[0] = init_mem0
    ptr = 0
    touched: set[int] = set()
    n = len(seq)
    has_inner = bool(h.inner_body)
    for i in range(n):
        if init_mem0_seq is not None:
            mem[0] = init_mem0_seq[i]
        focus, ptr, hlt = base.exec_block(vm, h.outer_body, focus, mem, ptr, m_size, seq[i], touched)
        if hlt:
            return focus, tuple(mem), ptr, True, touched
        if has_inner:
            for j in range(i, n):
                focus, ptr, hlt = base.exec_block(vm, h.inner_body, focus, mem, ptr, m_size, seq[j], touched)
                if hlt:
                    return focus, tuple(mem), ptr, True, touched
    if h.end_body:
        focus, ptr, _ = base.exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0, touched)
    return focus, tuple(mem), ptr, False, touched


def run_hypothesis_ctx_with_hist(
    h: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    seq: list[int],
    init_mem0: int = 0,
    init_mem0_seq: list[int] | None = None,
) -> tuple[int, tuple[int, ...], int, bool, set[int], list[int]]:
    focus = 0
    m_size = max(1, h.m_size)
    mem = [0] * m_size
    mem[0] = init_mem0
    ptr = 0
    touched: set[int] = set()
    f_hist: list[int] = []
    n = len(seq)
    has_inner = bool(h.inner_body)
    for i in range(n):
        if init_mem0_seq is not None:
            mem[0] = init_mem0_seq[i]
        focus, ptr, hlt = base.exec_block(vm, h.outer_body, focus, mem, ptr, m_size, seq[i], touched)
        f_hist.append(focus)
        if hlt:
            return focus, tuple(mem), ptr, True, touched, f_hist
        if has_inner:
            for j in range(i, n):
                focus, ptr, hlt = base.exec_block(vm, h.inner_body, focus, mem, ptr, m_size, seq[j], touched)
                f_hist.append(focus)
                if hlt:
                    return focus, tuple(mem), ptr, True, touched, f_hist
    if h.end_body:
        focus, ptr, _ = base.exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0, touched)
        f_hist.append(focus)
    return focus, tuple(mem), ptr, False, touched, f_hist


def run_hypothesis_ctx_trace(
    h: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    seq: list[int],
    init_mem0: int = 0,
    max_t: int = 24,
    init_mem0_seq: list[int] | None = None,
) -> tuple[int, int, list[tuple[int, int, int, float]]]:
    focus = 0
    m_size = max(1, h.m_size)
    mem = [0] * m_size
    mem[0] = init_mem0
    ptr = 0
    trace: list[tuple[int, int, int, float]] = []
    n = len(seq)
    has_inner = bool(h.inner_body)
    for i in range(n):
        if init_mem0_seq is not None:
            mem[0] = init_mem0_seq[i]
        c_i = seq[i]
        focus, ptr, hlt = base.exec_block(vm, h.outer_body, focus, mem, ptr, m_size, c_i)
        mv = mem[ptr]
        if not has_inner and len(trace) < max_t:
            trace.append((c_i, focus, mv, 1.0))
        if hlt:
            return focus, mv, trace
        if has_inner:
            for j in range(i, n):
                c_j = seq[j]
                focus, ptr, hlt = base.exec_block(vm, h.inner_body, focus, mem, ptr, m_size, c_j)
                mv = mem[ptr]
                if len(trace) < max_t:
                    trace.append((c_j, focus, mv, 1.0 if j == i else 0.0))
                if hlt:
                    return focus, mv, trace
    if h.end_body:
        focus, ptr, _ = base.exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0)
    return focus, mem[ptr], trace


def scan_subroutine(sub: base.NestedHypothesis, vm: base.OpaqueNestedFocusVM, seq: list[int]) -> list[int]:
    """Run a single-pass subroutine on seq and emit its per-step focus stream y[0..n-1]."""
    focus = 0
    m_size = sub.m_size
    mem = [0] * m_size
    ptr = 0
    out_stream: list[int] = []
    for c_i in seq:
        focus, ptr, hlt = base.exec_block(vm, sub.outer_body, focus, mem, ptr, m_size, c_i)
        out_stream.append(focus)
        if hlt:
            # Pad remaining steps with halted focus so stream length stays aligned
            while len(out_stream) < len(seq):
                out_stream.append(focus)
            break
    return out_stream


def encode_failing_traces_ctx(
    h: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    failing_xs: list[list[int]],
    tension_fn: Callable[[list[int], int], float],
    init_mem0_fn: Callable[[list[int]], int | list[int]],
) -> list[list[list[float]]]:
    """Exact same 26-dim trace encoding as Phase 1, with mem[0] set by S(x) or S(x[i:])."""
    sc = base.SCALE
    m_sz = max(1, h.m_size)
    m_norm = min(1.0, m_sz / 4.0)
    out_probes: list[list[list[float]]] = []
    for x in failing_xs[: base.MAX_PROBES_IN]:
        m0 = init_mem0_fn(x)
        if isinstance(m0, list):
            out_v, final_mv, tr = run_hypothesis_ctx_trace(h, vm, x, init_mem0=0, max_t=base.MAX_TRACE_T, init_mem0_seq=m0)
        else:
            out_v, final_mv, tr = run_hypothesis_ctx_trace(h, vm, x, init_mem0=m0, max_t=base.MAX_TRACE_T)
        _t0, s_res = base.signed_residual_from_tension(tension_fn, x, out_v)
        tgt_est = out_v + s_res
        res_n = max(-4.0, min(4.0, s_res / sc))
        tgt_n = max(-4.0, min(4.0, tgt_est / sc))
        res_sign = 1.0 if s_res > 0 else (-1.0 if s_res < 0 else 0.0)
        mem_hits_tgt = 1.0 if tension_fn(x, final_mv) == 0.0 else 0.0
        rows: list[list[float]] = []
        for idx_t in range(base.MAX_TRACE_T):
            if idx_t < len(tr):
                c_i, f_i, m_i, is_ob = tr[idx_t]
                cur_eq_tgt = 1.0 if abs(c_i - tgt_est) < 0.5 else 0.0
                focus_eq_tgt = 1.0 if abs(f_i - tgt_est) < 0.5 else 0.0
                row = [
                    max(-4.0, min(4.0, c_i / sc)),
                    max(-4.0, min(4.0, f_i / sc)),
                    max(-4.0, min(4.0, m_i / sc)),
                    1.0,
                    is_ob,
                    res_n,
                    tgt_n,
                    res_sign,
                    cur_eq_tgt,
                    focus_eq_tgt,
                    mem_hits_tgt,
                    m_norm,
                ]
                for pred in base.ATOMIC_PREDS:
                    row.append(1.0 if pred.eval_fn(f_i, c_i, m_i) else 0.0)
                rows.append(row)
            else:
                rows.append([0.0] * base.TRACE_FEAT_DIM)
        out_probes.append(rows)
    while len(out_probes) < base.MAX_PROBES_IN:
        out_probes.append([[0.0] * base.TRACE_FEAT_DIM for _ in range(base.MAX_TRACE_T)])
    return out_probes


def eval_hypothesis_ctx(
    h: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    goal: base.Goal,
    active_xs: list[list[int]],
    est_targets: list[int],
    init_mem0_vals: list[Any],
) -> tuple[float, float, float, tuple[Any, ...], list[list[int]], int]:
    """Evaluate H_outer with mem[0] = S(x) or S(x[i:]) jointly on active_xs."""
    joint_t = 0.0
    trace_t = 0.0
    fail_xs: list[list[int]] = []
    sig_parts: list[tuple[int, tuple[int, ...], int, bool]] = []
    state_to_targets: dict[tuple[int, tuple[int, ...]], set[int]] = {}
    all_touched: set[int] = set()

    for idx_x, x in enumerate(active_xs):
        mv0 = init_mem0_vals[idx_x]
        if isinstance(mv0, list):
            out, mem_t, ptr, hlt, touched, f_hist = run_hypothesis_ctx_with_hist(h, vm, x, init_mem0=0, init_mem0_seq=mv0)
        else:
            out, mem_t, ptr, hlt, touched, f_hist = run_hypothesis_ctx_with_hist(h, vm, x, init_mem0=mv0)
        all_touched.update(touched)
        sig_parts.append((out, mem_t, ptr, hlt))
        t_val = goal.tension(x, out)
        joint_t += t_val
        best_step_t = t_val
        if best_step_t > 0.0:
            for fv in f_hist:
                if fv != out:
                    st_t = goal.tension(x, fv)
                    if st_t < best_step_t:
                        best_step_t = st_t
                        if best_step_t == 0.0:
                            break
            if best_step_t > 0.0:
                for mv in mem_t:
                    if mv != out:
                        mt_t = goal.tension(x, mv)
                        if mt_t < best_step_t:
                            best_step_t = mt_t
                            if best_step_t == 0.0:
                                break
        trace_t += best_step_t
        if t_val > 0.0:
            fail_xs.append(x)
        state_to_targets.setdefault((out, mem_t), set()).add(est_targets[idx_x])

    pure = sum(1 for ts in state_to_targets.values() if len(ts) == 1)
    sep_ratio = pure / max(1, len(state_to_targets))
    # mem[0] is populated by S(x); count unused regs among h.m_size
    unused_regs = max(0, h.m_size - len(all_touched))
    sig = (h.m_size, bool(h.inner_body), bool(h.end_body), tuple(sig_parts))
    return joint_t, trace_t, sep_ratio, sig, fail_xs, unused_regs


# ---------------------------------------------------------------------------
# 2. Unified Hierarchical Program Representation & Scale-Escalating Falsifier
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HierarchicalProgram:
    kind: str  # "single", "add", "sub", "context", "pipeline"
    outer: base.NestedHypothesis
    sub: base.NestedHypothesis | None = None


def run_hierarchical(hp: HierarchicalProgram, vm: base.OpaqueNestedFocusVM, seq: list[int]) -> int:
    if hp.kind == "single" or hp.sub is None:
        return base.run_hypothesis(hp.outer, vm, seq)[0]
    if hp.kind == "add":
        return base.run_hypothesis(hp.outer, vm, seq)[0] + base.run_hypothesis(hp.sub, vm, seq)[0]
    if hp.kind == "sub":
        return base.run_hypothesis(hp.outer, vm, seq)[0] - base.run_hypothesis(hp.sub, vm, seq)[0]
    if hp.kind == "context":
        s_val = base.run_hypothesis(hp.sub, vm, seq)[0]
        return run_hypothesis_ctx(hp.outer, vm, seq, init_mem0=s_val)[0]
    if hp.kind == "suffix_context":
        s_seq = [base.run_hypothesis(hp.sub, vm, seq[i:])[0] for i in range(len(seq))]
        return run_hypothesis_ctx(hp.outer, vm, seq, init_mem0=0, init_mem0_seq=s_seq)[0]
    if hp.kind == "pipeline":
        y_stream = scan_subroutine(hp.sub, vm, seq)
        return base.run_hypothesis(hp.outer, vm, y_stream)[0]
    raise ValueError(f"Unknown HierarchicalProgram kind: {hp.kind}")


def hierarchical_complexity(hp: HierarchicalProgram) -> tuple[int, int, int]:
    c1 = base.complexity_cost(hp.outer, 0)
    if hp.kind == "single" or hp.sub is None:
        return c1
    c2 = base.complexity_cost(hp.sub, 0)
    return (c1[0] + c2[0] + 1, c1[1] + c2[1], c1[2] + c2[2])


def emit_hierarchical_python(hp: HierarchicalProgram, vm: base.OpaqueNestedFocusVM, fn_name: str = "solve") -> str:
    if hp.kind == "single" or hp.sub is None:
        return base.emit_hypothesis_py(fn_name, hp.outer, vm)
    if hp.kind in ("add", "sub"):
        sym = "+" if hp.kind == "add" else "-"
        code_a = base.emit_hypothesis_py("_part_a", hp.outer, vm)
        code_b = base.emit_hypothesis_py("_part_b", hp.sub, vm)
        return f"{code_a}\n\n{code_b}\n\ndef {fn_name}(seq):\n    return _part_a(seq) {sym} _part_b(seq)"
    if hp.kind in ("context", "suffix_context"):
        code_sub = base.emit_hypothesis_py("_sub", hp.sub, vm)
        code_out = base.emit_hypothesis_py("_outer_raw", hp.outer, vm)
        lbl = "Per-Step Suffix Subroutine Call (mem[0] = _sub(seq[i:]))" if hp.kind == "suffix_context" else "Context Subroutine Call"
        lines = [code_sub, "", f"def {fn_name}(seq):", f"    # Crystallized {lbl}"]
        lines.append("    focus = 0")
        m_sz = max(1, hp.outer.m_size)
        lines.append(f"    mem = [0] * {m_sz}")
        if hp.kind == "context":
            lines.append("    mem[0] = _sub(seq)")
        lines.append("    ptr = 0")
        raw_lines = code_out.splitlines()
        body_start = 0
        for idx_l, ln in enumerate(raw_lines):
            if ln.strip().startswith("for i in range") or ln.strip().startswith("for cur in seq") or ln.strip().startswith("return focus"):
                body_start = idx_l
                break
        for ln in raw_lines[body_start:]:
            lines.append(ln)
            if hp.kind == "suffix_context" and ln.strip().startswith("for i in range"):
                lines.append("        mem[0] = _sub(seq[i:])")
        return "\n".join(lines)
    if hp.kind == "pipeline":
        code_sub = base.emit_hypothesis_py("_sub_scan", hp.sub, vm)
        code_out = base.emit_hypothesis_py("_outer", hp.outer, vm)
        return (
            f"# Crystallized Stream Pipeline: y = scan(_sub, seq); return _outer(y)\n"
            f"{code_sub}\n\n{code_out}\n\n"
            f"def {fn_name}(seq):\n"
            f"    y = [_sub_scan(seq[:t + 1]) for t in range(len(seq))]\n"
            f"    return _outer(y)"
        )
    return base.emit_hypothesis_py(fn_name, hp.outer, vm)


def falsify_hierarchical(
    hp: HierarchicalProgram,
    rivals: list[HierarchicalProgram],
    vm: base.OpaqueNestedFocusVM,
    goal: base.Goal,
    active_xs: list[list[int]],
    rng: random.Random,
) -> list[int] | None:
    """Identical 12-check Scale-Escalating Falsification (L -> 2L -> 4L -> 8L)."""
    base_len = max([2] + [len(x) for x in active_xs])
    active_set = {tuple(x) for x in active_xs}
    for d in range(base.ESCALATION_DOUBLINGS + 1):
        scale = min(48, base_len * (2**d))
        for _ in range(12):
            x = goal.sample_x(scale, rng)
            if tuple(x) in active_set:
                continue
            out = run_hierarchical(hp, vm, x)
            if goal.tension(x, out) > 0.0:
                return x
            for r in rivals[:3]:
                if run_hierarchical(r, vm, x) != out:
                    if goal.tension(x, out) > 0.0:
                        return x
    return None


# ---------------------------------------------------------------------------
# 3. Task-Agnostic Subroutine Explorer & Information-Utility Ranker (Zero Seeds!)
# ---------------------------------------------------------------------------
def _pearson_abs(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a)
    db = sum((y - mb) ** 2 for y in b)
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    return abs(num / math.sqrt(da * db))


def harvest_agnostic_subroutines(
    vm: base.OpaqueNestedFocusVM,
    active_xs: list[list[int]],
    frontier_pool: dict[tuple[int, ...], tuple[int, base.NestedHypothesis]],
    rng: random.Random,
) -> list[tuple[base.NestedHypothesis, tuple[int, ...], list[list[int]] | None]]:
    """Discover compact, non-constant candidate subroutines purely from:
      1. The frontier's own harvested programs (`frontier_pool`), AND
      2. Task-agnostic depth-1..2 M=0 enumeration + compact M=1 random probes.
    ZERO hand-seeded subroutines, ZERO task knowledge!"""
    by_behavior: dict[tuple[Any, ...], tuple[int, base.NestedHypothesis, tuple[int, ...], list[list[int]] | None]] = {}

    def _register(h: base.NestedHypothesis) -> None:
        c0 = base.complexity_cost(h, 0)[0]
        if c0 > 7:
            return
        outs = tuple(base.run_hypothesis(h, vm, x)[0] for x in active_xs)
        if len(set(outs)) < 2 or max(abs(v) for v in outs) > 10_000:
            return
        streams: list[list[int]] | None = None
        stream_key: tuple[tuple[int, ...], ...] = ()
        if not h.inner_body and not h.end_body:
            streams = [scan_subroutine(h, vm, x) for x in active_xs]
            stream_key = tuple(tuple(s) for s in streams)
        beh_key = (outs, stream_key)
        prev = by_behavior.get(beh_key)
        if prev is None or c0 < prev[0]:
            by_behavior[beh_key] = (c0, h, outs, streams)

    # 1. Harvest from frontier
    for _vec, (_c0, h_f) in frontier_pool.items():
        _register(h_f)

    # 2. Task-agnostic depth-1..2 M=0 single-pass exploration (4 ops, 8 preds -> < 0.05s)
    m0_ops = vm.ops_for_m(0)
    m0_preds = [pi for pi, p in enumerate(base.ATOMIC_PREDS) if not p.requires_mem]
    atom_stmts: list[base.Stmt] = [("op", oc) for oc in m0_ops]
    for pi in m0_preds:
        for oc in m0_ops:
            atom_stmts.append(("if", pi, (("op", oc),), ()))

    depth1_kept: list[base.Stmt] = []
    seen_d1_beh: set[tuple[tuple[int, ...], ...]] = set()
    for st in atom_stmts:
        h1 = base.NestedHypothesis(0, (st,), (), ())
        _register(h1)
        streams1 = tuple(tuple(scan_subroutine(h1, vm, x)) for x in active_xs)
        if streams1 not in seen_d1_beh:
            seen_d1_beh.add(streams1)
            depth1_kept.append(st)

    for st1 in depth1_kept:
        for st2 in atom_stmts:
            if st1 == st2:
                continue
            h2 = base.NestedHypothesis(0, (st1, st2), (), ())
            _register(h2)

    # 3. Compact M=1 random probes (100% task-agnostic, catches M=1 aggregates)
    for _ in range(120):
        h_r = base.sample_random_valid_program(1, False, vm, rng)
        if h_r is not None and base.total_stmt_count(h_r) <= 5:
            _register(h_r)

    return [(item[1], item[2], item[3]) for item in by_behavior.values()]


def rank_subroutine_candidates(
    candidates: list[tuple[base.NestedHypothesis, tuple[int, ...], list[list[int]] | None]],
    active_xs: list[list[int]],
    est_targets: list[int],
    best_residual: list[int],
    *,
    top_k_ctx: int = 8,
    top_k_pipe: int = 6,
) -> list[tuple[str, float, base.NestedHypothesis]]:
    """Domain-agnostic information-utility ranking:
    1. Computes 1D OLS orthogonal residual `r_orth = y - proj(y, v_0)` against the best compact
       (`c0 <= 2`) basis `v_0` — exposing orthogonal missing factors (e.g. min/max/count) cleanly.
    2. Applies collinearity deduplication (`|corr| > 0.97`) so near-duplicates (`sum+1`, `2*sum`)
       cannot crowd out distinct subroutines.
    3. Interleaves orthogonal-residual explainers, target explainers, and simplest (`c0 <= 2`) bases."""
    # Compute 1D OLS orthogonal residual against the best c0 <= 2 basis
    r_orth: list[float] = [float(v) for v in best_residual]
    compact_bases = [c for c in candidates if base.complexity_cost(c[0], 0)[0] <= 2]
    if compact_bases and len(est_targets) >= 2:
        v0 = max(compact_bases, key=lambda c: _pearson_abs(c[1], est_targets))[1]
        n = len(est_targets)
        mv = sum(v0) / n
        my = sum(est_targets) / n
        var = sum((a - mv) ** 2 for a in v0)
        if var > 1e-12:
            slope = sum((a - mv) * (b - my) for a, b in zip(v0, est_targets)) / var
            r_orth = [b - (my + slope * (a - mv)) for a, b in zip(v0, est_targets)]

    def _pearson_abs_f(a: tuple[int, ...] | list[int], b: list[float]) -> float:
        n = len(a)
        if n < 2:
            return 0.0
        ma = sum(a) / n
        mb = sum(b) / n
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        da = sum((x - ma) ** 2 for x in a)
        db = sum((y - mb) ** 2 for y in b)
        if da <= 1e-12 or db <= 1e-12:
            return 0.0
        return abs(num / math.sqrt(da * db))

    ctx_by_y: list[tuple[float, int, base.NestedHypothesis, tuple[int, ...]]] = []
    ctx_by_r: list[tuple[float, int, base.NestedHypothesis, tuple[int, ...]]] = []
    ctx_by_mdl: list[tuple[float, int, base.NestedHypothesis, tuple[int, ...]]] = []
    pipe_ranked: list[tuple[float, int, base.NestedHypothesis, list[int]]] = []
    seen_ctx_vec: set[tuple[int, ...]] = set()
    seen_pipe_key: set[tuple[tuple[int, ...], ...]] = set()

    for h_sub, outs, streams in candidates:
        c0 = base.complexity_cost(h_sub, 0)[0]
        if outs not in seen_ctx_vec:
            seen_ctx_vec.add(outs)
            c_y = _pearson_abs(outs, est_targets)
            c_r = _pearson_abs_f(outs, r_orth)
            ctx_by_y.append((c_y - 0.02 * c0, -c0, h_sub, outs))
            ctx_by_r.append((c_r - 0.02 * c0, -c0, h_sub, outs))
            if c0 <= 2:
                ctx_by_mdl.append((max(c_y, c_r) - 0.01 * c0, -c0, h_sub, outs))

        if streams is not None:
            is_identity = all(s == x for s, x in zip(streams, active_xs))
            if not is_identity:
                s_key = tuple(tuple(s) for s in streams)
                if s_key not in seen_pipe_key:
                    seen_pipe_key.add(s_key)
                    s_sums = [sum(s) for s in streams]
                    s_last = [s[-1] for s in streams]
                    s_maxs = [max(s) for s in streams]
                    u_p = max(
                        _pearson_abs(s_sums, est_targets),
                        _pearson_abs(s_last, est_targets),
                        _pearson_abs(s_maxs, est_targets),
                        _pearson_abs_f(s_sums, r_orth),
                    )
                    pipe_ranked.append((u_p - 0.02 * c0, -c0, h_sub, s_sums))

    ctx_by_y.sort(key=lambda t: (t[0], t[1]), reverse=True)
    ctx_by_r.sort(key=lambda t: (t[0], t[1]), reverse=True)
    ctx_by_mdl.sort(key=lambda t: (t[0], t[1]), reverse=True)
    pipe_ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)

    picked_ctx: list[tuple[float, base.NestedHypothesis]] = []
    picked_ctx_vecs: list[tuple[int, ...]] = []
    picked_ctx_h: set[base.NestedHypothesis] = set()

    def _try_add_ctx(item: tuple[float, int, base.NestedHypothesis, tuple[int, ...]]) -> bool:
        sc, _nc0, h_s, vec = item
        if h_s in picked_ctx_h:
            return False
        if any(_pearson_abs(vec, pv) > 0.97 for pv in picked_ctx_vecs):
            return False
        picked_ctx_h.add(h_s)
        picked_ctx_vecs.append(vec)
        picked_ctx.append((sc, h_s))
        return True

    iy = ir = im = 0
    while len(picked_ctx) < top_k_ctx and (iy < len(ctx_by_y) or ir < len(ctx_by_r) or im < len(ctx_by_mdl)):
        while ir < len(ctx_by_r):
            item = ctx_by_r[ir]
            ir += 1
            if _try_add_ctx(item):
                break
        if len(picked_ctx) >= top_k_ctx:
            break
        while im < len(ctx_by_mdl):
            item = ctx_by_mdl[im]
            im += 1
            if _try_add_ctx(item):
                break
        if len(picked_ctx) >= top_k_ctx:
            break
        while iy < len(ctx_by_y):
            item = ctx_by_y[iy]
            iy += 1
            if _try_add_ctx(item):
                break

    picked_pipe: list[tuple[float, base.NestedHypothesis]] = []
    picked_pipe_sums: list[list[int]] = []
    for sc, _nc0, h_s, s_sums in pipe_ranked:
        if len(picked_pipe) >= top_k_pipe:
            break
        if any(_pearson_abs(s_sums, ps) > 0.98 for ps in picked_pipe_sums):
            continue
        picked_pipe_sums.append(s_sums)
        picked_pipe.append((sc, h_s))

    merged: list[tuple[str, float, base.NestedHypothesis]] = []
    for i in range(max(len(picked_ctx), len(picked_pipe))):
        if i < len(picked_ctx):
            merged.append(("context", picked_ctx[i][0], picked_ctx[i][1]))
        if i < min(4, len(picked_ctx)):
            merged.append(("suffix_context", picked_ctx[i][0], picked_ctx[i][1]))
        if i < len(picked_pipe):
            merged.append(("pipeline", picked_pipe[i][0], picked_pipe[i][1]))
    return merged


# ---------------------------------------------------------------------------
# 4. Native Outer Synthesis Using Frozen P (Context Mode & Pipeline Mode)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _propose_ctx_repairs(
    proposer: base.ExecutionGuidedProposer,
    h: base.NestedHypothesis,
    failing_xs: list[list[int]],
    goal: base.Goal,
    vm: base.OpaqueNestedFocusVM,
    init_mem0_fn: Callable[[list[int]], int],
    *,
    num_samples: int = 20,
    visit_num: int = 1,
    rng_seed: int = 0,
) -> list[base.NestedHypothesis]:
    p_toks = base.tokenize_hypothesis(h)
    t_feats = encode_failing_traces_ctx(h, vm, failing_xs, goal.tension, init_mem0_fn)
    pt = torch.tensor([p_toks], dtype=torch.long)
    tf = torch.tensor([t_feats], dtype=torch.float32)
    h0 = proposer.encode_context(pt, tf)
    bos = proposer.bos_emb.unsqueeze(0)

    proposals: list[base.NestedHypothesis] = []
    seen_prop: set[base.NestedHypothesis] = {h}

    if visit_num == 1:
        h1 = proposer.dec_cell(bos, h0)
        beam_step1 = proposer._expand_conditioned_edits(h1, max_edits=40)
        if beam_step1:
            b_t = torch.tensor([list(e) for e in beam_step1], dtype=torch.long)
            _h2_b, e2_t = proposer.decode_step_greedy(h1.expand(len(beam_step1), -1), proposer.embed_edit(b_t))
            e2_rows = e2_t.tolist()
            for bi, e1 in enumerate(beam_step1):
                c1 = base.apply_edit_sequence(h, [e1], vm)
                if c1 is not None and c1.m_size >= 1 and c1 not in seen_prop:
                    seen_prop.add(c1)
                    proposals.append(c1)
                e2: base.EditTuple = tuple(e2_rows[bi])  # type: ignore[assignment]
                if e2[0] != base.ET_STOP:
                    c2 = base.apply_edit_sequence(h, [e1, e2], vm)
                    if c2 is not None and c2.m_size >= 1 and c2 not in seen_prop:
                        seen_prop.add(c2)
                        proposals.append(c2)

    gen = torch.Generator()
    gen.manual_seed(2000 + rng_seed * 37 + visit_num * 991)
    k_s = num_samples
    h_b = h0.expand(k_s, -1)
    prev_b = bos.expand(k_s, -1)
    sampled_seqs: list[list[base.EditTuple]] = [[] for _ in range(k_s)]
    base_temp = 1.10 + 0.20 * min(3, visit_num - 1)
    for s_i in range(base.MAX_REPAIR_STEPS):
        t_sc = base_temp if s_i == 0 else (base_temp - 0.10)
        h_b, step_t = proposer.decode_step_sample(h_b, prev_b, t_sc, gen)
        rows = step_t.tolist()
        for bi in range(k_s):
            sampled_seqs[bi].append(tuple(rows[bi]))  # type: ignore[arg-type]
        prev_b = proposer.embed_edit(step_t)

    for seq_ed in sampled_seqs:
        cur_h = h
        for ed in seq_ed:
            if ed[0] == base.ET_STOP:
                break
            nxt_h = base.apply_single_edit(cur_h, ed, vm)
            if nxt_h is None or nxt_h.m_size < 1:
                break
            cur_h = nxt_h
            if cur_h not in seen_prop:
                seen_prop.add(cur_h)
                proposals.append(cur_h)
    return proposals


def synthesize_outer_context(
    sub: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    proposer: base.ExecutionGuidedProposer,
    goal: base.Goal,
    active_xs: list[list[int]],
    est_targets: list[int],
    *,
    is_suffix: bool = False,
    max_sec: float = 1.5,
    max_exp: int = 80,
) -> tuple[list[HierarchicalProgram], int]:
    """Synthesize H_outer(x) with mem[0] = sub(x) or per-step mem[0] = sub(x[i:]) using frozen P."""
    t0 = time.perf_counter()
    kind_str = "suffix_context" if is_suffix else "context"

    def _compute_m0(x: list[int]) -> int | list[int]:
        if is_suffix:
            return [base.run_hypothesis(sub, vm, x[i:])[0] for i in range(len(x))]
        return base.run_hypothesis(sub, vm, x)[0]

    s_cache: dict[tuple[int, ...], int | list[int]] = {tuple(x): _compute_m0(x) for x in active_xs}
    init_vals: list[Any] = [s_cache[tuple(x)] for x in active_xs]

    def _m0_fn(x: list[int]) -> int | list[int]:
        tx = tuple(x)
        v = s_cache.get(tx)
        if v is None:
            v = _compute_m0(x)
            s_cache[tx] = v
        return v

    root = base.NestedHypothesis(1, (), (), ())
    jt0, tr0, sep0, sig0, fail0, un0 = eval_hypothesis_ctx(root, vm, goal, active_xs, est_targets, init_vals)
    root_jt = max(1.0, jt0)
    cc0 = base.complexity_cost(root, un0)

    q0: list[Any] = []
    q1: list[Any] = []
    q2: list[Any] = []
    tie = 0

    def _push(h: base.NestedHypothesis, jt: float, tr: float, sep: float, cc: tuple[int, int, int], fxs: list[list[int]], vpen: float = 0.0) -> None:
        nonlocal tie
        norm_tr = min(2.0, tr / root_jt)
        p0 = 0.0 if jt == 0.0 else round(jt + 0.25 * cc[0] + vpen, 4)
        p1 = 0.0 if jt == 0.0 else round(tr + 0.30 * cc[0] + 0.05 * jt + vpen, 4)
        p2 = 0.0 if jt == 0.0 else round(cc[0] - 1.5 * sep + 4.0 * norm_tr + vpen, 4)
        tie += 1
        heapq.heappush(q0, (p0, jt, tr, sep, cc[0], tie, h, fxs))
        heapq.heappush(q1, (p1, jt, tr, sep, cc[0], tie, h, fxs))
        heapq.heappush(q2, (p2, jt, tr, sep, cc[0], tie, h, fxs))

    _push(root, jt0, tr0, sep0, cc0, fail0)
    seen: set[base.NestedHypothesis] = {root}
    best_sig: dict[tuple[Any, ...], tuple[int, int, int]] = {sig0: cc0}
    visits: dict[base.NestedHypothesis, int] = {}
    hits: list[HierarchicalProgram] = []
    exps = 0
    rr = (0, 1, 2)

    while (q0 or q1 or q2) and exps < max_exp and (time.perf_counter() - t0) < max_sec:
        q = (q0, q1, q2)[rr[exps % 3]] or q0 or q1 or q2
        _pr, jt, tr, sep, _c0, _t, h, fxs = heapq.heappop(q)
        pv = visits.get(h, 0)
        if jt > 0.0 and pv >= 2:
            continue
        exps += 1
        if jt == 0.0:
            hits.append(HierarchicalProgram(kind_str, h, sub))
            if len(hits) >= 2:
                break
            continue
        v = pv + 1
        visits[h] = v
        feed = fxs if fxs else active_xs[: base.MAX_PROBES_IN]
        props = _propose_ctx_repairs(proposer, h, feed, goal, vm, _m0_fn, num_samples=16, visit_num=v, rng_seed=exps)
        for cand in props:
            if cand in seen:
                continue
            seen.add(cand)
            c_jt, c_tr, c_sep, c_sig, c_fail, c_un = eval_hypothesis_ctx(cand, vm, goal, active_xs, est_targets, init_vals)
            if c_un > 1:
                continue
            c_cc = base.complexity_cost(cand, c_un)
            if c_jt == 0.0:
                hits.append(HierarchicalProgram(kind_str, cand, sub))
                if len(hits) >= 2:
                    return hits, exps
                continue
            prev_cc = best_sig.get(c_sig)
            if prev_cc is not None and prev_cc[0] + 1 < c_cc[0]:
                continue
            if prev_cc is None or c_cc < prev_cc:
                best_sig[c_sig] = c_cc
            _push(cand, c_jt, c_tr, c_sep, c_cc, c_fail)
        if v < 2:
            _push(h, jt, tr, sep, base.complexity_cost(h, 0), fxs, vpen=1.5 * v)

    return hits, exps


def synthesize_outer_pipeline(
    sub: base.NestedHypothesis,
    vm: base.OpaqueNestedFocusVM,
    proposer: base.ExecutionGuidedProposer,
    goal: base.Goal,
    active_xs: list[list[int]],
    est_targets: list[int],
    *,
    max_sec: float = 1.5,
    max_exp: int = 80,
) -> tuple[list[HierarchicalProgram], int]:
    """Synthesize H_outer(y) where y = scan(sub, x) using the exact frozen proposer P."""
    t0 = time.perf_counter()
    active_ys = [scan_subroutine(sub, vm, x) for x in active_xs]
    # Map transformed stream y -> original x for exact tension evaluation
    y_to_x: dict[tuple[int, ...], list[int]] = {}
    for x, y in zip(active_xs, active_ys):
        ty = tuple(y)
        if ty in y_to_x:
            # Ambiguous mapping (different targets collide to same stream) -> invalid pipeline
            if est_targets[active_xs.index(y_to_x[ty])] != est_targets[active_xs.index(x)]:
                return [], 0
        y_to_x[ty] = x

    def _pipe_tension(y_seq: list[int], out: int) -> float:
        orig_x = y_to_x.get(tuple(y_seq))
        if orig_x is None:
            return 100.0
        return goal.tension(orig_x, out)

    pipe_goal = base.Goal(f"pipe({goal.name})", goal.sample_x, _pipe_tension, [])
    t_cache: dict[tuple[int, int], float] = {}

    root = base.NestedHypothesis(0, (), (), ())
    jt0, tr0, sep0, sig0, fail0, un0 = base.eval_hypothesis_goal(root, vm, pipe_goal, active_ys, est_targets, t_cache)
    root_jt = max(1.0, jt0)
    cc0 = base.complexity_cost(root, un0)

    q0: list[Any] = []
    q1: list[Any] = []
    q2: list[Any] = []
    tie = 0

    def _push(h: base.NestedHypothesis, jt: float, tr: float, sep: float, cc: tuple[int, int, int], fxs: list[list[int]], vpen: float = 0.0) -> None:
        nonlocal tie
        norm_tr = min(2.0, tr / root_jt)
        p0 = 0.0 if jt == 0.0 else round(jt + 0.25 * cc[0] + vpen, 4)
        p1 = 0.0 if jt == 0.0 else round(tr + 0.30 * cc[0] + 0.05 * jt + vpen, 4)
        p2 = 0.0 if jt == 0.0 else round(cc[0] - 1.5 * sep + 4.0 * norm_tr + vpen, 4)
        tie += 1
        heapq.heappush(q0, (p0, jt, tr, sep, cc[0], tie, h, fxs))
        heapq.heappush(q1, (p1, jt, tr, sep, cc[0], tie, h, fxs))
        heapq.heappush(q2, (p2, jt, tr, sep, cc[0], tie, h, fxs))

    _push(root, jt0, tr0, sep0, cc0, fail0)
    seen: set[base.NestedHypothesis] = {root}
    best_sig: dict[tuple[Any, ...], tuple[int, int, int]] = {sig0: cc0}
    visits: dict[base.NestedHypothesis, int] = {}
    hits: list[HierarchicalProgram] = []
    exps = 0
    rr = (0, 1, 2)

    while (q0 or q1 or q2) and exps < max_exp and (time.perf_counter() - t0) < max_sec:
        q = (q0, q1, q2)[rr[exps % 3]] or q0 or q1 or q2
        _pr, jt, tr, sep, _c0, _t, h, fxs = heapq.heappop(q)
        pv = visits.get(h, 0)
        if jt > 0.0 and pv >= 2:
            continue
        exps += 1
        if jt == 0.0:
            hits.append(HierarchicalProgram("pipeline", h, sub))
            if len(hits) >= 2:
                break
            continue
        v = pv + 1
        visits[h] = v
        feed = fxs if fxs else active_ys[: base.MAX_PROBES_IN]
        prop_pairs, _pt, _tf = ttt.propose_repairs_with_edits(proposer, h, feed, pipe_goal, vm, num_samples=16, visit_num=v, rng_seed=exps)
        for cand, _ed in prop_pairs:
            if cand in seen:
                continue
            seen.add(cand)
            c_jt, c_tr, c_sep, c_sig, c_fail, c_un = base.eval_hypothesis_goal(cand, vm, pipe_goal, active_ys, est_targets, t_cache)
            if c_un > 1:
                continue
            c_cc = base.complexity_cost(cand, c_un)
            if c_jt == 0.0:
                hits.append(HierarchicalProgram("pipeline", cand, sub))
                if len(hits) >= 2:
                    return hits, exps
                continue
            prev_cc = best_sig.get(c_sig)
            if prev_cc is not None and prev_cc[0] + 1 < c_cc[0]:
                continue
            if prev_cc is None or c_cc < prev_cc:
                best_sig[c_sig] = c_cc
            _push(cand, c_jt, c_tr, c_sep, c_cc, c_fail)
        if v < 2:
            _push(h, jt, tr, sep, base.complexity_cost(h, 0), fxs, vpen=1.5 * v)

    return hits, exps


# ---------------------------------------------------------------------------
# 5. Phase 4 Unified Living Core (Phase 3 TTT + General Subroutine Crystallization)
# ---------------------------------------------------------------------------
@dataclass
class Phase4Result:
    solved: bool
    kind: str  # "single", "add", "sub", "context", "pipeline", "none"
    expansions: int
    sub_wave_exps: int
    ttt_updates: int
    ood_pass: int
    ood_tot: int
    elapsed_sec: float
    code: str


def run_phase4_core(
    vm: base.OpaqueNestedFocusVM,
    base_proposer: base.ExecutionGuidedProposer,
    goal: base.Goal,
    ood_xs: list[list[int]],
    *,
    enable_subroutines: bool,
    enable_ttt: bool = True,
    max_sec: float = 90.0,
    seed: int = 42,
) -> Phase4Result:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    active_xs = [list(x) for x in goal.seed_xs] if goal.seed_xs else [goal.sample_x(sc, rng) for sc in (2, 3, 3, 4, 4, 5)]

    adapter = ttt.TestTimeAdapter(base_proposer, lr=8e-4, anchor_l2=0.20) if enable_ttt else None
    if adapter is not None:
        adapter.add_distribution_self_play(vm, active_xs, rng, n_progs=20)
        adapter.adapt_step(steps=3, batch_size=64)
    live_proposer = adapter.model if adapter is not None else base_proposer

    root = base.NestedHypothesis(0, (), (), ())
    tie_counter = 0

    def _compute_est_targets(xs: list[list[int]]) -> list[int]:
        return [int(round(base.signed_residual_from_tension(goal.tension, x, 0)[1])) for x in xs]

    est_targets = _compute_est_targets(active_xs)
    t_cache: dict[tuple[int, int], float] = {}
    root_jt = max(1.0, base.eval_hypothesis_goal(root, vm, goal, active_xs, est_targets, t_cache)[0])
    by_vec: dict[tuple[int, ...], tuple[int, base.NestedHypothesis]] = {}

    best_direct_jt = root_jt
    best_direct_out = [0] * len(active_xs)

    def _index_and_check_mitm(h: base.NestedHypothesis, out_vec: tuple[int, ...], c0: int) -> list[HierarchicalProgram]:
        if c0 > 8 or len(set(out_vec)) < 2:
            return []
        hits: list[HierarchicalProgram] = []
        need_plus = tuple(y - a for y, a in zip(est_targets, out_vec))
        need_minus = tuple(a - y for y, a in zip(est_targets, out_vec))
        need_rminus = tuple(a + y for y, a in zip(est_targets, out_vec))

        p_plus = by_vec.get(need_plus)
        if p_plus is not None:
            hits.append(HierarchicalProgram("add", p_plus[1], h))
        p_minus = by_vec.get(need_minus)
        if p_minus is not None:
            hits.append(HierarchicalProgram("sub", h, p_minus[1]))
        p_rminus = by_vec.get(need_rminus)
        if p_rminus is not None:
            hits.append(HierarchicalProgram("sub", p_rminus[1], h))

        prev = by_vec.get(out_vec)
        if prev is None or c0 < prev[0]:
            by_vec[out_vec] = (c0, h)
        return hits

    def _push(
        queues: tuple[list[Any], list[Any], list[Any]],
        h: base.NestedHypothesis,
        jt: float,
        trace_t: float,
        sep_r: float,
        cc: tuple[int, int, int],
        fail_xs: list[list[int]],
        visit_pen: float = 0.0,
    ) -> None:
        nonlocal tie_counter
        norm_tr = min(2.0, trace_t / root_jt)
        p0 = 0.0 if jt == 0.0 else round(jt + 0.25 * cc[0] + visit_pen, 4)
        p1 = 0.0 if jt == 0.0 else round(trace_t + 0.30 * cc[0] + 0.05 * jt + visit_pen, 4)
        p2 = 0.0 if jt == 0.0 else round(cc[0] - 1.5 * sep_r + 4.0 * norm_tr + visit_pen, 4)
        tie_counter += 1
        heapq.heappush(queues[0], (p0, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))
        heapq.heappush(queues[1], (p1, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))
        heapq.heappush(queues[2], (p2, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))

    solved_pool: list[tuple[tuple[int, int, int], HierarchicalProgram]] = []
    solved_set: set[HierarchicalProgram] = set()
    expansions = 0
    sub_wave_exps = 0
    first_solve_exp: int | None = None

    def _register_solve(hp: HierarchicalProgram, exp_now: int) -> None:
        nonlocal first_solve_exp
        if hp not in solved_set:
            if all(goal.tension(x, run_hierarchical(hp, vm, x)) == 0.0 for x in active_xs):
                solved_set.add(hp)
                solved_pool.append((hierarchical_complexity(hp), hp))
                if first_solve_exp is None:
                    first_solve_exp = exp_now

    def _build_frontier(
        seeds: list[base.NestedHypothesis],
    ) -> tuple[tuple[list[Any], list[Any], list[Any]], set[base.NestedHypothesis], dict[tuple[Any, ...], tuple[int, int, int]]]:
        nonlocal root_jt, best_direct_jt, best_direct_out
        by_vec.clear()
        queues: tuple[list[Any], list[Any], list[Any]] = ([], [], [])
        seen_struct: set[base.NestedHypothesis] = set()
        best_sig_cost: dict[tuple[Any, ...], tuple[int, int, int]] = {}
        root_jt = max(1.0, base.eval_hypothesis_goal(root, vm, goal, active_xs, est_targets, t_cache)[0])
        best_direct_jt = root_jt
        best_direct_out = [0] * len(active_xs)
        for h in seeds:
            if h in seen_struct:
                continue
            seen_struct.add(h)
            jt, trace_t, sep_r, sig, fail_xs, unused_r = base.eval_hypothesis_goal(h, vm, goal, active_xs, est_targets, t_cache)
            if unused_r > 1:
                continue
            cc = base.complexity_cost(h, unused_r)
            out_vec = tuple(part[0] for part in sig[3])
            if cc[0] <= 3 and jt < best_direct_jt:
                best_direct_jt = jt
                best_direct_out = list(out_vec)
            if jt > 0.0:
                best_sig_cost[sig] = cc
                for hp_hit in _index_and_check_mitm(h, out_vec, cc[0]):
                    _register_solve(hp_hit, expansions)
            _push(queues, h, jt, trace_t, sep_r, cc, fail_xs)
        return queues, seen_struct, best_sig_cost

    queues, seen_struct, best_sig_cost = _build_frontier([root])
    visits: dict[base.NestedHypothesis, int] = {}
    rr_sched = (0, 1, 2, 1, 2)
    sol: HierarchicalProgram | None = None

    # Subroutine wave trigger: after initial direct exploration, run bounded crystallization wave
    sub_wave_done_for_len = -1
    sub_trigger_exp = 60 if max_sec <= 25.0 else 120
    sub_wave_budget = min(14.0, 0.28 * max_sec)
    per_cand_sec = 0.85 if max_sec <= 25.0 else 1.4

    while (queues[0] or queues[1] or queues[2]) and (time.perf_counter() - t0) < max_sec:
        # Check if it's time to run a bounded Subroutine Crystallization Wave
        if (
            enable_subroutines
            and not solved_pool
            and expansions >= sub_trigger_exp
            and sub_wave_done_for_len < len(active_xs)
            and (time.perf_counter() - t0) < max_sec * 0.70
        ):
            sub_wave_done_for_len = len(active_xs)
            w_t0 = time.perf_counter()
            best_res = [y - b for y, b in zip(est_targets, best_direct_out)]
            cands = harvest_agnostic_subroutines(vm, active_xs, by_vec, rng)
            ranked = rank_subroutine_candidates(cands, active_xs, est_targets, best_res, top_k_ctx=7, top_k_pipe=7)
            for mode, _score, h_sub in ranked:
                if (time.perf_counter() - w_t0) >= sub_wave_budget or (time.perf_counter() - t0) >= max_sec:
                    break
                rem_w = min(per_cand_sec, sub_wave_budget - (time.perf_counter() - w_t0), max_sec - (time.perf_counter() - t0))
                if rem_w < 0.15:
                    break
                if mode == "context":
                    hits, ex = synthesize_outer_context(h_sub, vm, base_proposer, goal, active_xs, est_targets, is_suffix=False, max_sec=rem_w, max_exp=70)
                elif mode == "suffix_context":
                    hits, ex = synthesize_outer_context(h_sub, vm, base_proposer, goal, active_xs, est_targets, is_suffix=True, max_sec=rem_w, max_exp=70)
                else:
                    hits, ex = synthesize_outer_pipeline(h_sub, vm, base_proposer, goal, active_xs, est_targets, max_sec=rem_w, max_exp=70)
                sub_wave_exps += ex
                for hp_hit in hits:
                    _register_solve(hp_hit, expansions)
                if len(solved_pool) >= 2:
                    break
            if solved_pool:
                # Immediately escalate to falsification!
                first_solve_exp = expansions - 40

        q_idx = rr_sched[expansions % len(rr_sched)]
        q = queues[q_idx] or queues[0] or queues[1] or queues[2]
        _prio, jt, trace_t, sep_r, c0, c1, c2, _tid, h, fail_xs = heapq.heappop(q)

        prev_v = visits.get(h, 0)
        if jt > 0.0 and prev_v >= 4:
            continue
        expansions += 1

        if jt == 0.0:
            _register_solve(HierarchicalProgram("single", h, None), expansions)

        should_escalate = bool(solved_pool) and (
            len(solved_pool) >= base.POOL_TARGET
            or (first_solve_exp is not None and expansions - first_solve_exp >= 40)
            or not (queues[0] or queues[1] or queues[2])
        )

        if should_escalate:
            solved_pool.sort(key=lambda item: item[0])
            hp_cand = solved_pool[0][1]
            rivals = [p for _, p in solved_pool[1:]]
            counter_x = falsify_hierarchical(hp_cand, rivals, vm, goal, active_xs, rng)
            if counter_x is None:
                sol = hp_cand
                break

            active_xs.append(counter_x)
            est_targets = _compute_est_targets(active_xs)
            survivors = [(cc, p) for cc, p in solved_pool if goal.tension(counter_x, run_hierarchical(p, vm, counter_x)) == 0.0]
            if survivors:
                solved_pool = survivors
                solved_set = {p for _, p in survivors}
                first_solve_exp = expansions - 40
                continue
            else:
                extra_parts: list[base.NestedHypothesis] = []
                for _, p in solved_pool:
                    extra_parts.append(p.outer)
                    if p.sub is not None:
                        extra_parts.append(p.sub)
                re_seeds = (
                    [root]
                    + extra_parts
                    + [item[8] for item in heapq.nsmallest(120, queues[0])]
                    + [item[8] for item in heapq.nsmallest(120, queues[1])]
                    + [item[8] for item in heapq.nsmallest(80, queues[2])]
                )
                solved_pool = []
                solved_set = set()
                first_solve_exp = None
                queues, seen_struct, best_sig_cost = _build_frontier(re_seeds)
                visits = {}
                continue

        v = prev_v + 1
        visits[h] = v
        feed_xs = fail_xs if fail_xs else active_xs[: base.MAX_PROBES_IN]
        active_prop = live_proposer if (adapter is not None and v % 2 == 0) else base_proposer
        proposed_pairs, _pt, _tf = ttt.propose_repairs_with_edits(
            active_prop, h, feed_xs, goal, vm, num_samples=24, visit_num=v, rng_seed=expansions
        )
        for cand, _ed_seq in proposed_pairs:
            if cand in seen_struct:
                continue
            seen_struct.add(cand)
            c_jt, c_tr, c_sep, c_sig, c_fail, c_unused = base.eval_hypothesis_goal(cand, vm, goal, active_xs, est_targets, t_cache)
            if c_unused > 1:
                continue
            c_cc = base.complexity_cost(cand, c_unused)
            out_vec = tuple(part[0] for part in c_sig[3])
            if c_cc[0] <= 3 and c_jt < best_direct_jt:
                best_direct_jt = c_jt
                best_direct_out = list(out_vec)

            if c_jt == 0.0:
                _register_solve(HierarchicalProgram("single", cand, None), expansions)
                _push(queues, cand, c_jt, c_tr, c_sep, c_cc, c_fail)
                continue

            for hp_hit in _index_and_check_mitm(cand, out_vec, c_cc[0]):
                _register_solve(hp_hit, expansions)

            prev_cc = best_sig_cost.get(c_sig)
            if prev_cc is not None and prev_cc[0] + 1 < c_cc[0]:
                continue
            if prev_cc is None or c_cc < prev_cc:
                best_sig_cost[c_sig] = c_cc
            _push(queues, cand, c_jt, c_tr, c_sep, c_cc, c_fail)

            if adapter is not None and adapter.n_updates < 10 and c_cc[0] <= 7 and len(set(out_vec)) >= 2:
                if _pearson_abs(out_vec, est_targets) >= 0.65:
                    adapter.add_hindsight_program(cand, vm, active_xs, rng)

        if v < 4:
            _push(queues, h, jt, trace_t, sep_r, (c0, c1, c2), fail_xs, visit_pen=1.5 * v)

        if adapter is not None and adapter.n_updates < 10 and expansions % 120 == 0 and len(adapter.buffer) >= 16:
            adapter.adapt_step(steps=2, batch_size=64)

    elapsed = time.perf_counter() - t0
    if sol is None:
        return Phase4Result(
            False, "none", expansions, sub_wave_exps,
            adapter.n_updates if adapter else 0, 0, len(ood_xs), elapsed, ""
        )

    ood_pass = sum(1 for x in ood_xs if goal.tension(x, run_hierarchical(sol, vm, x)) == 0.0)
    return Phase4Result(
        True, sol.kind, expansions, sub_wave_exps,
        adapter.n_updates if adapter else 0, ood_pass, len(ood_xs), elapsed,
        emit_hierarchical_python(sol, vm, f"solve_{goal.name}")
    )


# ---------------------------------------------------------------------------
# 6. Benchmarks: Unseen Hierarchical Synthetic Gate + Real LeetCode Tasks
# ---------------------------------------------------------------------------
def build_unseen_hierarchical_gate(
    vm: base.OpaqueNestedFocusVM, *, n_ctx: int = 5, n_pipe: int = 5, seed: int = 9090
) -> list[tuple[str, base.Goal, list[list[int]]]]:
    """Sample 10 unseen random hierarchical programs (5 Context + 5 Pipeline) from the VM."""
    rng = random.Random(seed)
    tasks: list[tuple[str, base.Goal, list[list[int]]]] = []

    def _sample_x(sc: int, r: random.Random) -> list[int]:
        return [r.randint(1, 10) for _ in range(sc)]

    probe_xs = [_sample_x(sc, rng) for sc in (2, 3, 4, 4, 5, 6)]
    ood_xs = [_sample_x(sc, rng) for sc in [6, 7, 8, 9, 10, 12, 15, 18, 20, 25]]

    # Collect valid compact M=0 subroutines
    m0_ops = vm.ops_for_m(0)
    m0_preds = [pi for pi, p in enumerate(base.ATOMIC_PREDS) if not p.requires_mem]

    def _sample_sub() -> base.NestedHypothesis:
        n_st = rng.choice([1, 2])
        stmts = []
        for _ in range(n_st):
            if rng.random() < 0.55:
                stmts.append(("if", rng.choice(m0_preds), (("op", rng.choice(m0_ops)),), ()))
            else:
                stmts.append(("op", rng.choice(m0_ops)))
        return base.NestedHypothesis(0, tuple(stmts), (), ())

    # 5 Context-Call tasks: mem[0] = sub(x); outer(x) using mem[0]
    ctx_count = 0
    attempts = 0
    while ctx_count < n_ctx and attempts < 400:
        attempts += 1
        h_sub = _sample_sub()
        s_outs = [base.run_hypothesis(h_sub, vm, x)[0] for x in probe_xs]
        if len(set(s_outs)) < 3 or max(abs(v) for v in s_outs) > 80:
            continue
        h_out = base.sample_random_valid_program(1, False, vm, rng)
        if h_out is None or base.total_stmt_count(h_out) > 3:
            continue
        hp = HierarchicalProgram("context", h_out, h_sub)
        outs_hp = [run_hierarchical(hp, vm, x) for x in probe_xs]
        outs_no_sub = [run_hypothesis_ctx(h_out, vm, x, init_mem0=0)[0] for x in probe_xs]
        # Must genuinely depend on sub(x) and produce non-trivial bounded outputs
        if outs_hp == outs_no_sub or len(set(outs_hp)) < 3 or max(abs(v) for v in outs_hp) > 400:
            continue
        if any(abs(run_hierarchical(hp, vm, x)) > 10_000 for x in ood_xs):
            continue
        ctx_count += 1
        name = f"syn_ctx_{ctx_count}"
        goal = base.Goal(
            name,
            _sample_x,
            lambda x, out, _hp=hp: float(abs(out - run_hierarchical(_hp, vm, x))),
            [],
        )
        tasks.append((name, goal, ood_xs))

    # 5 Pipeline-Call tasks: y = scan(sub, x); outer(y)
    pipe_count = 0
    attempts = 0
    while pipe_count < n_pipe and attempts < 400:
        attempts += 1
        h_sub = _sample_sub()
        streams = [scan_subroutine(h_sub, vm, x) for x in probe_xs]
        if all(s == x for s, x in zip(streams, probe_xs)):
            continue
        if len({tuple(s) for s in streams}) < len(probe_xs):
            continue
        h_out = base.sample_random_valid_program(0, False, vm, rng)
        if h_out is None or base.total_stmt_count(h_out) > 3:
            continue
        hp = HierarchicalProgram("pipeline", h_out, h_sub)
        outs_hp = [run_hierarchical(hp, vm, x) for x in probe_xs]
        outs_direct = [base.run_hypothesis(h_out, vm, x)[0] for x in probe_xs]
        if outs_hp == outs_direct or len(set(outs_hp)) < 3 or max(abs(v) for v in outs_hp) > 400:
            continue
        if any(abs(run_hierarchical(hp, vm, x)) > 10_000 for x in ood_xs):
            continue
        pipe_count += 1
        name = f"syn_pipe_{pipe_count}"
        goal = base.Goal(
            name,
            _sample_x,
            lambda x, out, _hp=hp: float(abs(out - run_hierarchical(_hp, vm, x))),
            [],
        )
        tasks.append((name, goal, ood_xs))

    return tasks


def make_lc453_goal() -> tuple[base.Goal, list[list[int]]]:
    """LC 453 — Minimum Moves to Equal Array Elements (Medium): sum(x_i - min(x))."""
    def _ref(nums: list[int]) -> int:
        m = min(nums)
        return sum(v - m for v in nums)

    def _sample(sc: int, rng: random.Random) -> list[int]:
        return [rng.randint(1, 12) for _ in range(sc)]

    ood_rng = random.Random(453)
    ood_xs = [
        [1, 2, 3],       # LC 453 Example 1 -> 3
        [1, 1, 1],       # LC 453 Example 2 -> 0
        [5, 6, 8, 8, 5], # -> 7
        [100, 100, 101], # -> 1
        [10, 1, 10, 10], # -> 27
    ] + [[ood_rng.randint(1, 50) for _ in range(ood_rng.randint(8, 25))] for _ in range(20)]

    goal = base.Goal("lc453_min_moves", _sample, lambda x, out: float(abs(out - _ref(x))), [])
    return goal, ood_xs


def make_count_below_max_goal() -> tuple[base.Goal, list[list[int]]]:
    """2-Pass Global Context: count elements strictly less than max(nums)."""
    def _ref(nums: list[int]) -> int:
        m = max(nums)
        return sum(1 for v in nums if v < m)

    def _sample(sc: int, rng: random.Random) -> list[int]:
        return [rng.randint(1, 8) for _ in range(sc)]

    ood_rng = random.Random(701)
    ood_xs = [
        [1, 2, 3],
        [3, 3, 3],
        [5, 1, 5, 2, 5],
        [10, 1, 2, 3, 4],
        [1, 9, 2, 9, 3, 9],
    ] + [[ood_rng.randint(1, 20) for _ in range(ood_rng.randint(8, 25))] for _ in range(20)]

    goal = base.Goal("count_below_max", _sample, lambda x, out: float(abs(out - _ref(x))), [])
    return goal, ood_xs


def make_sum_prefix_max_goal() -> tuple[base.Goal, list[list[int]]]:
    """2-Stage Stream Pipeline: sum_{i=0}^{n-1} max(nums[0..i])."""
    def _ref(nums: list[int]) -> int:
        mx = 0
        tot = 0
        for v in nums:
            if v > mx:
                mx = v
            tot += mx
        return tot

    def _sample(sc: int, rng: random.Random) -> list[int]:
        return [rng.randint(1, 10) for _ in range(sc)]

    ood_rng = random.Random(702)
    ood_xs = [
        [1, 2, 3],
        [3, 2, 1],
        [4, 1, 5, 2, 3],
        [2, 2, 2, 2],
        [1, 10, 2, 3, 12, 1],
    ] + [[ood_rng.randint(1, 30) for _ in range(ood_rng.randint(8, 25))] for _ in range(20)]

    goal = base.Goal("sum_prefix_max", _sample, lambda x, out: float(abs(out - _ref(x))), [])
    return goal, ood_xs


def main() -> None:
    ckpt_path = "/tmp/nested_proposer_v2.pt"
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    torch.set_num_threads(1)
    vm = base.OpaqueNestedFocusVM(seed=42)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_proposer = base.ExecutionGuidedProposer()
    base_proposer.load_state_dict(ckpt["state_dict"])
    base_proposer.eval()
    for p in base_proposer.parameters():
        p.requires_grad_(False)
    print(f"Loaded frozen Phase 1 proposer: {ckpt_path} ({base_proposer.param_count():,} params)")

    if mode in ("all", "gate"):
        print("\n=== PART 1: Unseen Hierarchical Synthetic Gate (5 Context + 5 Pipeline, pure_goal, 20s cap) ===")
        gate_tasks = build_unseen_hierarchical_gate(vm, n_ctx=5, n_pipe=5, seed=9090)
        b_sol = 0
        s_sol = 0
        print(f"{'Task':<14} | {'Phase3 (NoSub)':<24} | {'Phase4 (Subroutine)':<32}")
        print("-" * 78)
        for name, goal, ood_xs in gate_tasks:
            r_b = run_phase4_core(vm, base_proposer, goal, ood_xs, enable_subroutines=False, max_sec=20.0, seed=42)
            r_s = run_phase4_core(vm, base_proposer, goal, ood_xs, enable_subroutines=True, max_sec=20.0, seed=42)
            b_ok = r_b.solved and r_b.ood_pass == r_b.ood_tot
            s_ok = r_s.solved and r_s.ood_pass == r_s.ood_tot
            b_sol += int(b_ok)
            s_sol += int(s_ok)
            b_str = f"{'PASS' if b_ok else 'FAIL'} ({r_b.kind}, {r_b.elapsed_sec:.1f}s)"
            s_str = f"{'PASS' if s_ok else 'FAIL'} ({r_s.kind}, {r_s.elapsed_sec:.1f}s, {r_s.ood_pass}/{r_s.ood_tot})"
            print(f"{name:<14} | {b_str:<24} | {s_str:<32}", flush=True)
        print("-" * 78)
        print(f"HIERARCHICAL GATE TOTAL: Phase3 = {b_sol}/{len(gate_tasks)} ({100*b_sol/len(gate_tasks):.0f}%) vs Phase4 = {s_sol}/{len(gate_tasks)} ({100*s_sol/len(gate_tasks):.0f}%)", flush=True)

    if mode in ("all", "bench"):
        print("\n=== PART 2: Real Hierarchical Benchmarks (pure_goal, 0 examples, 60s cap) ===")
        real_tasks = [
            ("LC 453 (Min Moves)", *make_lc453_goal(), 60.0),
            ("Count Below Max", *make_count_below_max_goal(), 60.0),
            ("Sum Prefix Max", *make_sum_prefix_max_goal(), 60.0),
        ]
        for label, goal, ood_xs, cap in real_tasks:
            print(f"\n--- {label} (pure_goal, {cap:.0f}s cap) ---", flush=True)
            r_b = run_phase4_core(vm, base_proposer, goal, ood_xs, enable_subroutines=False, max_sec=cap, seed=42)
            r_s = run_phase4_core(vm, base_proposer, goal, ood_xs, enable_subroutines=True, max_sec=cap, seed=42)
            print(f"  Phase3 (NoSub):     Solved={r_b.solved} Kind={r_b.kind:<8} Exp={r_b.expansions:<5} OOD={r_b.ood_pass}/{r_b.ood_tot} Time={r_b.elapsed_sec:.2f}s", flush=True)
            print(f"  Phase4 (Subroutine):Solved={r_s.solved} Kind={r_s.kind:<8} Exp={r_s.expansions}+{r_s.sub_wave_exps} OOD={r_s.ood_pass}/{r_s.ood_tot} Time={r_s.elapsed_sec:.2f}s", flush=True)
            if r_s.solved:
                print(r_s.code, flush=True)

    if mode in ("all", "reg"):
        print("\n=== PART 3: Regression Checks — LC 907 (90s) & LC 2104 (240s) ===")
        rng_lc = random.Random(2026)
        g907 = base.Goal(
            "lc907_sum_subarray_mins",
            lambda sc, r: [r.randint(1, 15) for _ in range(max(1, sc))],
            lambda x, out: float(abs(out - base.lc907_ref(x))),
            [],
        )
        ood907 = [[3, 1, 2, 4], [11, 81, 94, 43, 3]] + [
            [rng_lc.randint(1, 30) for _ in range(rng_lc.randint(10, 25))] for _ in range(25)
        ]
        r907 = run_phase4_core(vm, base_proposer, g907, ood907, enable_subroutines=True, max_sec=90.0, seed=42)
        print(f"  LC 907  (Phase4): Solved={r907.solved} Kind={r907.kind:<8} Exp={r907.expansions}+{r907.sub_wave_exps} OOD={r907.ood_pass}/{r907.ood_tot} Time={r907.elapsed_sec:.2f}s", flush=True)

        g2104 = base.Goal(
            "lc2104_sum_subarray_ranges",
            lambda sc, r: [r.randint(-8, 10) for _ in range(max(1, sc))],
            lambda x, out: float(abs(out - base.lc2104_ref(x))),
            [],
        )
        ood2104 = [[1, 2, 3], [1, 3, 3], [4, -2, -3, 4, 1]] + [
            [rng_lc.randint(-30, 30) for _ in range(rng_lc.randint(10, 25))] for _ in range(25)
        ]
        r2104 = run_phase4_core(vm, base_proposer, g2104, ood2104, enable_subroutines=True, max_sec=240.0, seed=42)
        print(f"  LC 2104 (Phase4): Solved={r2104.solved} Kind={r2104.kind:<8} Exp={r2104.expansions}+{r2104.sub_wave_exps} OOD={r2104.ood_pass}/{r2104.ood_tot} Time={r2104.elapsed_sec:.2f}s", flush=True)

    if mode == "lc42":
        print("\n=== LC 42 — Trapping Rain Water (Hard | pure_goal, 0 examples, 120s cap) ===", flush=True)

        def _lc42_ref(h: list[int]) -> int:
            n = len(h)
            if n < 3:
                return 0
            tot = 0
            lm = 0
            for i in range(n):
                if h[i] > lm:
                    lm = h[i]
                rm = max(h[i:])
                tot += min(lm, rm) - h[i]
            return tot

        def _sample_42(sc: int, r: random.Random) -> list[int]:
            return [r.randint(0, 8) for _ in range(max(3, sc))]

        rng42 = random.Random(4200)
        ood42 = [
            [0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1],  # LC 42 Example 1 -> 6
            [4, 2, 0, 3, 2, 5],                    # LC 42 Example 2 -> 9
            [3, 0, 2, 0, 4],                       # -> 7
            [1, 2, 3, 4, 5],                       # -> 0
            [5, 4, 3, 2, 1],                       # -> 0
        ] + [[rng42.randint(0, 15) for _ in range(rng42.randint(8, 25))] for _ in range(20)]

        g42 = base.Goal("lc42_trapping_rain_water", _sample_42, lambda x, out: float(abs(out - _lc42_ref(x))), [])
        r42 = run_phase4_core(vm, base_proposer, g42, ood42, enable_subroutines=True, max_sec=120.0, seed=42)
        print(
            f"  LC 42 (Phase4): Solved={r42.solved} Kind={r42.kind:<14} Exp={r42.expansions}+{r42.sub_wave_exps} "
            f"OOD={r42.ood_pass}/{r42.ood_tot} Time={r42.elapsed_sec:.2f}s",
            flush=True,
        )
        if r42.solved:
            print(r42.code, flush=True)


if __name__ == "__main__":
    main()
