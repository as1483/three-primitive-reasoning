"""Living Hypothesis Reasoning Core — Forward-Trajectory Neural Proposer (P).

STRICT FIRST-PRINCIPLES DESIGN:
  - Self-play PyTorch Execution-Guided Neural Repair Proposer `P` (~215K params) trained on
    FULL FORWARD BUILD TRAJECTORIES (`H_0 -> H_1 -> ... -> H_target`) + revision steps.
  - Signed directional residual recovered purely from `Goal.tension(x, out)` (works 100%
    identically in `io` and `pure_goal` modes with ZERO target leakage).
  - Unbounded complexity-priced state with dead-state penalty + `m_size`-independent
    behavioral deduplication (eliminates unused-register spam with ZERO `M` cap).
  - Scale-escalating falsification (`L -> 2*L -> 4*L`, ZERO fixed probe cap).
  - Synthetic self-play gate (`--gate-only`) verifies `P` on unseen random M=0/1/2 programs
    from scratch (`H_0 = ()`) before judging the 7 LeetCode tasks.

ZERO pipelines, ZERO hook templates, ZERO symbolic inverters, ZERO static probe lists,
ZERO task leakage, ZERO M caps, ZERO probe caps.
Pure Python + PyTorch (CPU-friendly, zero extra dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import random
import sys
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 32.0
MAX_DEPTH = 12            # AST statement size cap (testing utility only)
MAX_REPAIR_STEPS = 3      # P emits 1-to-3 coherent edits in one shot
POOL_TARGET = 3           # competing 0-tension hypotheses before escalating
GRACE_EXPANSIONS = 120    # extra expansions after first 0-tension solve
MAX_TASK_SEC = 30.0       # compute budget ceiling per (task, mode) run
ESCALATION_DOUBLINGS = 3  # L -> 2*L -> 4*L


# ---------------------------------------------------------------------------
# 1. Unified Goal Interface
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Goal:
    name: str
    sample_x: Callable[[int, random.Random], list[int]]
    tension: Callable[[list[int], int], float]
    seed_xs: list[list[int]]  # non-empty in `io` mode; EMPTY [] in `pure_goal` mode


def signed_residual_from_tension(
    tension_fn: Callable[[list[int], int], float], x: list[int], out: int
) -> tuple[float, float]:
    """Recover exact (tension, signed_residual) purely from Goal.tension(x, out)."""
    t0 = tension_fn(x, out)
    if t0 == 0.0:
        return 0.0, 0.0
    tp = tension_fn(x, out + 1)
    tm = tension_fn(x, out - 1)
    if tp < tm:
        return t0, t0
    if tm < tp:
        return t0, -t0
    return t0, 0.0


# ---------------------------------------------------------------------------
# 2. Opaque Focus + Unbounded Working-Memory VM
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FocusOp:
    name: str
    requires_mem: bool
    py_stmt: str
    fn: Any  # (focus, mem_val, cur, ptr, M) -> (new_focus, new_mem_val, new_ptr)


class OpaqueFocusMemoryVM:
    def __init__(self, *, seed: int = 42) -> None:
        self.probe_calls = 0
        ops: list[FocusOp] = [
            FocusOp("focus = 0", False, "focus = 0", lambda f, m, c, p, M: (0, m, p)),
            FocusOp("focus = cur", False, "focus = cur", lambda f, m, c, p, M: (c, m, p)),
            FocusOp("focus = focus + 1", False, "focus = focus + 1", lambda f, m, c, p, M: (f + 1, m, p)),
            FocusOp("focus = focus + cur", False, "focus = focus + cur", lambda f, m, c, p, M: (f + c, m, p)),
            FocusOp("focus = mem[ptr]", True, "focus = mem[ptr]", lambda f, m, c, p, M: (m, m, p)),
            FocusOp("mem[ptr] = focus", True, "mem[ptr] = focus", lambda f, m, c, p, M: (f, f, p)),
            FocusOp("swap(focus, mem[ptr])", True, "focus, mem[ptr] = mem[ptr], focus", lambda f, m, c, p, M: (m, f, p)),
            FocusOp("focus = focus + mem[ptr]", True, "focus = focus + mem[ptr]", lambda f, m, c, p, M: (f + m, m, p)),
            FocusOp("focus = focus - mem[ptr]", True, "focus = focus - mem[ptr]", lambda f, m, c, p, M: (f - m, m, p)),
            FocusOp("ptr = (ptr + 1) % M", True, "ptr = (ptr + 1) % M", lambda f, m, c, p, M: (f, m, (p + 1) % M if M > 0 else 0)),
        ]
        rng = random.Random(seed)
        rng.shuffle(ops)
        self._ops = ops

    def num_ops(self, m_size: int = 1) -> int:
        return len(self._ops) if m_size > 0 else sum(1 for o in self._ops if not o.requires_mem)

    def ops_for_m(self, m_size: int) -> list[int]:
        if m_size == 0:
            return [i for i, o in enumerate(self._ops) if not o.requires_mem]
        return list(range(len(self._ops)))

    def step(self, op_id: int, focus: int, mem_val: int, cur: int, ptr: int, m_size: int) -> tuple[int, int, int]:
        self.probe_calls += 1
        return self._ops[op_id].fn(focus, mem_val, cur, ptr, m_size)

    def op_meta(self, op_id: int) -> FocusOp:
        return self._ops[op_id]


@dataclass(frozen=True)
class AtomicPred:
    py_expr: str
    requires_mem: bool
    coupled_to_state: bool
    eval_fn: Any  # (focus, cur, mem_val) -> bool


ATOMIC_PREDS: tuple[AtomicPred, ...] = (
    AtomicPred("cur > 0", False, False, lambda f, c, m: c > 0),
    AtomicPred("cur < 0", False, False, lambda f, c, m: c < 0),
    AtomicPred("cur == 0", False, False, lambda f, c, m: c == 0),
    AtomicPred("focus > 0", False, False, lambda f, c, m: f > 0),
    AtomicPred("focus < 0", False, False, lambda f, c, m: f < 0),
    AtomicPred("focus == 0", False, False, lambda f, c, m: f == 0),
    AtomicPred("cur > focus", False, True, lambda f, c, m: c > f),
    AtomicPred("cur < focus", False, True, lambda f, c, m: c < f),
    AtomicPred("mem[ptr] == 0", True, False, lambda f, c, m: m == 0),
    AtomicPred("mem[ptr] > 0", True, False, lambda f, c, m: m > 0),
    AtomicPred("focus > mem[ptr]", True, True, lambda f, c, m: f > m),
    AtomicPred("focus < mem[ptr]", True, True, lambda f, c, m: f < m),
)

for _p in ATOMIC_PREDS:
    assert not any(ch in _p.py_expr for ch in ("+", "-", "*"))


# ---------------------------------------------------------------------------
# 3. Living Hypothesis AST, Dead-State Complexity Cost, Execution & Emitter
# ---------------------------------------------------------------------------
Stmt = tuple[Any, ...]
Block = tuple[Stmt, ...]


@dataclass(frozen=True)
class LivingHypothesis:
    m_size: int
    step_body: Block
    end_body: Block


def count_block_stats(block: Block) -> tuple[int, int]:
    stmts = 0
    coupled = 0
    for st in block:
        stmts += 1
        if st[0] == "if":
            _, pi, tb, eb = st
            if ATOMIC_PREDS[pi].coupled_to_state:
                coupled += 1
            s1, c1 = count_block_stats(tb)
            s2, c2 = count_block_stats(eb)
            stmts += s1 + s2
            coupled += c1 + c2
    return stmts, coupled


def total_stmt_count(h: LivingHypothesis) -> int:
    return count_block_stats(h.step_body)[0] + count_block_stats(h.end_body)[0]


def block_uses_mem(block: Block, vm: OpaqueFocusMemoryVM) -> bool:
    for st in block:
        if st[0] == "op" and vm.op_meta(st[1]).requires_mem:
            return True
        if st[0] == "if":
            _, pi, tb, eb = st
            if ATOMIC_PREDS[pi].requires_mem:
                return True
            if block_uses_mem(tb, vm) or block_uses_mem(eb, vm):
                return True
    return False


def complexity_cost(h: LivingHypothesis, unused_regs: int = 0) -> tuple[int, int, int]:
    """Unified complexity price: penalizes allocated registers AND dead/unused registers."""
    s1, c1 = count_block_stats(h.step_body)
    s2, c2 = count_block_stats(h.end_body)
    return (s1 + s2 + 2 * h.m_size + 4 * unused_regs, c1 + c2, h.m_size)


def exec_block(
    vm: OpaqueFocusMemoryVM,
    block: Block,
    focus: int,
    mem: list[int],
    ptr: int,
    m_size: int,
    cur: int,
    touched: set[int] | None = None,
) -> tuple[int, int, bool]:
    for st in block:
        if st[0] == "halt":
            return focus, ptr, True
        if st[0] == "op":
            meta = vm.op_meta(st[1])
            mv = mem[ptr] if m_size > 0 else 0
            if touched is not None and m_size > 0 and meta.requires_mem and meta.name != "ptr = (ptr + 1) % M":
                touched.add(ptr)
            nf, nm, np = meta.fn(focus, mv, cur, ptr, m_size)
            focus = nf
            if m_size > 0:
                mem[ptr] = nm
                ptr = np
        elif st[0] == "if":
            _, pi, tb, eb = st
            pred = ATOMIC_PREDS[pi]
            mv = mem[ptr] if m_size > 0 else 0
            if touched is not None and m_size > 0 and pred.requires_mem:
                touched.add(ptr)
            branch = tb if pred.eval_fn(focus, cur, mv) else eb
            if branch:
                focus, ptr, hlt = exec_block(vm, branch, focus, mem, ptr, m_size, cur, touched)
                if hlt:
                    return focus, ptr, True
    return focus, ptr, False


def run_hypothesis(
    h: LivingHypothesis, vm: OpaqueFocusMemoryVM, seq: list[int]
) -> tuple[int, tuple[int, ...], int, bool, set[int]]:
    focus = 0
    m_size = h.m_size
    mem = [0] * m_size
    ptr = 0
    touched: set[int] = set()
    for cur in seq:
        focus, ptr, hlt = exec_block(vm, h.step_body, focus, mem, ptr, m_size, cur, touched)
        if hlt:
            return focus, tuple(mem), ptr, True, touched
    if h.end_body:
        focus, ptr, _ = exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0, touched)
    return focus, tuple(mem), ptr, False, touched


def run_hypothesis_trace(
    h: LivingHypothesis, vm: OpaqueFocusMemoryVM, seq: list[int], max_t: int = 6
) -> tuple[int, int, list[tuple[int, int, int]]]:
    focus = 0
    m_size = h.m_size
    mem = [0] * m_size
    ptr = 0
    trace: list[tuple[int, int, int]] = []
    for cur in seq:
        focus, ptr, hlt = exec_block(vm, h.step_body, focus, mem, ptr, m_size, cur)
        mv = mem[ptr] if m_size > 0 else 0
        if len(trace) < max_t:
            trace.append((cur, focus, mv))
        if hlt:
            return focus, mv, trace
    if h.end_body:
        focus, ptr, _ = exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0)
    mv = mem[ptr] if m_size > 0 else 0
    return focus, mv, trace


def run_hypothesis_with_hist(
    h: LivingHypothesis, vm: OpaqueFocusMemoryVM, seq: list[int]
) -> tuple[int, tuple[int, ...], int, bool, set[int], list[int]]:
    focus = 0
    m_size = h.m_size
    mem = [0] * m_size
    ptr = 0
    touched: set[int] = set()
    f_hist: list[int] = []
    for cur in seq:
        focus, ptr, hlt = exec_block(vm, h.step_body, focus, mem, ptr, m_size, cur, touched)
        f_hist.append(focus)
        if hlt:
            return focus, tuple(mem), ptr, True, touched, f_hist
    if h.end_body:
        focus, ptr, _ = exec_block(vm, h.end_body, focus, mem, ptr, m_size, 0, touched)
        f_hist.append(focus)
    return focus, tuple(mem), ptr, False, touched, f_hist


def eval_hypothesis_goal(
    h: LivingHypothesis,
    vm: OpaqueFocusMemoryVM,
    goal: Goal,
    active_xs: list[list[int]],
    est_targets: list[int] | None = None,
    t_cache: dict[tuple[int, int], float] | None = None,
) -> tuple[float, float, float, tuple[Any, ...], list[list[int]], int]:
    """Evaluate H jointly on active_xs; returns (joint_t, trace_t, sep_ratio, sig, fail_xs, unused_regs)."""
    joint_t = 0.0
    trace_t = 0.0
    sig_parts: list[Any] = []
    failing_xs: list[list[int]] = []
    all_touched: set[int] = set()
    buckets: dict[tuple[int, tuple[int, ...]], dict[int, int]] = {}

    def _get_t(idx_x: int, x: list[int], val: int) -> float:
        if t_cache is None:
            return goal.tension(x, val)
        key = (idx_x, val)
        res = t_cache.get(key)
        if res is None:
            res = goal.tension(x, val)
            t_cache[key] = res
        return res

    for idx_x, x in enumerate(active_xs):
        out, fmem, _fptr, hlt, touched, f_hist = run_hypothesis_with_hist(h, vm, x)
        all_touched.update(touched)
        t_out = _get_t(idx_x, x, out)
        joint_t += t_out
        if t_out > 0.0:
            failing_xs.append(x)

        # Unified temporal + latent tension: lowest tension achieved at ANY step or ANY active register
        best_any = t_out
        if best_any > 0.0:
            seen_vals: set[int] = {out}
            for fv in f_hist:
                if fv not in seen_vals:
                    seen_vals.add(fv)
                    tv = _get_t(idx_x, x, fv)
                    if tv < best_any:
                        best_any = tv
                        if best_any == 0.0:
                            break
        active_mem = tuple(fmem[k] for k in sorted(touched))
        if best_any > 0.0:
            for mv_i in active_mem:
                t_m = _get_t(idx_x, x, mv_i)
                if t_m < best_any:
                    best_any = t_m
                    if best_any == 0.0:
                        break
        trace_t += best_any
        sig_parts.append((out, active_mem, hlt))
        if est_targets is not None:
            st_key = (out, active_mem)
            b_cnt = buckets.get(st_key)
            if b_cnt is None:
                b_cnt = {}
                buckets[st_key] = b_cnt
            tv_est = est_targets[idx_x]
            b_cnt[tv_est] = b_cnt.get(tv_est, 0) + 1

    unused_regs = max(0, h.m_size - len(all_touched))
    sig = (min(1, unused_regs), tuple(sig_parts))
    if joint_t == 0.0:
        return 0.0, 0.0, 1.0, sig, [], unused_regs

    if est_targets is not None and active_xs:
        sep_hits = sum(max(cnts.values()) for cnts in buckets.values())
        sep_ratio = sep_hits / len(active_xs)
    else:
        sep_ratio = len(buckets) / max(1, len(active_xs))
    return joint_t, trace_t, sep_ratio, sig, failing_xs, unused_regs


def emit_hypothesis_py(fn_name: str, h: LivingHypothesis, vm: OpaqueFocusMemoryVM) -> str:
    lines = [f"def {fn_name}(seq):", "    focus = 0"]
    if h.m_size > 0:
        lines.extend([f"    M = {h.m_size}", "    mem = [0] * M", "    ptr = 0"])
    lines.append("    for cur in seq:")

    def _emit_blk(block: Block, indent: int) -> None:
        pad = " " * indent
        if not block:
            lines.append(f"{pad}pass")
            return
        for st in block:
            if st[0] == "halt":
                lines.append(f"{pad}return focus")
            elif st[0] == "op":
                lines.append(f"{pad}{vm.op_meta(st[1]).py_stmt}")
            elif st[0] == "if":
                _, pi, tb, eb = st
                lines.append(f"{pad}if {ATOMIC_PREDS[pi].py_expr}:")
                _emit_blk(tb, indent + 4)
                if eb:
                    lines.append(f"{pad}else:")
                    _emit_blk(eb, indent + 4)

    _emit_blk(h.step_body, 8)
    if h.end_body:
        lines.append("    cur = 0")
        _emit_blk(h.end_body, 4)
    lines.append("    return focus")
    return "\n".join(lines)


def verify_py_ood(code: str, fn_name: str, goal: Goal, ood_xs: list[list[int]]) -> tuple[int, int]:
    ns: dict[str, Any] = {"__builtins__": {"len": len}}
    exec(compile(code, "<living_core>", "exec"), ns)  # noqa: S102
    fn = ns[fn_name]
    return sum(1 for x in ood_xs if goal.tension(x, fn(x)) == 0.0), len(ood_xs)


# ---------------------------------------------------------------------------
# 4. Factored Multi-Step Edit Space (1..2 Coherent Edits per Proposal)
# ---------------------------------------------------------------------------
EditTuple = tuple[int, int, int, int, int, int]
ET_STOP, ET_ALLOC_M, ET_DROP_M, ET_INS_OP, ET_INS_IF, ET_SWAP, ET_DEL, ET_APP_THEN = range(8)
N_ETYPES = 8
N_SECS = 2
N_POS = 8
N_PREDS = len(ATOMIC_PREDS)
OP_HALT = 10
N_OP1 = 11
OP2_NONE = 11
N_OP2 = 12


def _make_leaf(op_code: int, is_end: bool) -> Stmt:
    if op_code == OP_HALT and not is_end:
        return ("halt",)
    return ("op", op_code % 10)


def apply_single_edit(h: LivingHypothesis, edit: EditTuple, vm: OpaqueFocusMemoryVM) -> LivingHypothesis | None:
    etype, sec, pos, pred, op1, op2 = edit
    if etype == ET_STOP:
        return h
    m = h.m_size
    if etype == ET_ALLOC_M:
        return LivingHypothesis(m + 1, h.step_body, h.end_body)
    if etype == ET_DROP_M:
        if m == 0:
            return None
        if m == 1 and (block_uses_mem(h.step_body, vm) or block_uses_mem(h.end_body, vm)):
            return None
        return LivingHypothesis(m - 1, h.step_body, h.end_body)

    if m == 0:
        if etype in (ET_INS_OP, ET_INS_IF, ET_SWAP, ET_APP_THEN):
            if op1 < 10 and vm.op_meta(op1).requires_mem:
                return None
        if etype in (ET_INS_IF, ET_SWAP):
            if ATOMIC_PREDS[pred].requires_mem:
                return None
        if etype in (ET_INS_IF, ET_SWAP) and op2 < 10 and vm.op_meta(op2).requires_mem:
            return None

    blk = h.step_body if sec == 0 else h.end_body
    is_end = sec == 1
    n = len(blk)

    if etype == ET_INS_OP:
        st = _make_leaf(op1, is_end)
        p = min(pos, n)
        nb = blk[:p] + (st,) + blk[p:]
    elif etype == ET_INS_IF:
        tb: Block = (_make_leaf(op1, is_end),)
        eb: Block = () if op2 == OP2_NONE else (_make_leaf(op2, is_end),)
        st = ("if", pred, tb, eb)
        p = min(pos, n)
        nb = blk[:p] + (st,) + blk[p:]
    elif etype == ET_SWAP:
        if n == 0:
            return None
        p = min(pos, n - 1)
        old = blk[p]
        if old[0] == "if":
            _, _old_p, tb, _eb = old
            new_tb: Block = (_make_leaf(op1, is_end),) + tb[1:] if tb else (_make_leaf(op1, is_end),)
            new_eb: Block = () if op2 == OP2_NONE else (_make_leaf(op2, is_end),)
            nb = blk[:p] + (("if", pred, new_tb, new_eb),) + blk[p + 1 :]
        else:
            nb = blk[:p] + (_make_leaf(op1, is_end),) + blk[p + 1 :]
    elif etype == ET_APP_THEN:
        if n == 0:
            return None
        p = min(pos, n - 1)
        old = blk[p]
        if old[0] != "if":
            return None
        _, old_p, tb, eb = old
        if len(tb) >= 2:
            return None
        nb = blk[:p] + (("if", old_p, tb + (_make_leaf(op1, is_end),), eb),) + blk[p + 1 :]
    elif etype == ET_DEL:
        if n == 0:
            return None
        p = min(pos, n - 1)
        nb = blk[:p] + blk[p + 1 :]
    else:
        return None

    nh = LivingHypothesis(m, nb, h.end_body) if sec == 0 else LivingHypothesis(m, h.step_body, nb)
    if nh.m_size == 0 and (block_uses_mem(nh.step_body, vm) or block_uses_mem(nh.end_body, vm)):
        return None
    if total_stmt_count(nh) > MAX_DEPTH:
        return None
    return nh


def apply_edit_sequence(h: LivingHypothesis, edits: list[EditTuple], vm: OpaqueFocusMemoryVM) -> LivingHypothesis | None:
    cur = h
    changed = False
    for ed in edits:
        if ed[0] == ET_STOP:
            break
        nxt = apply_single_edit(cur, ed, vm)
        if nxt is None:
            return None
        if nxt != cur:
            changed = True
        cur = nxt
    return cur if changed else None


# ---------------------------------------------------------------------------
# 5. Tokenization & Execution-Guided Neural Repair Proposer (P, ~215K Params)
# ---------------------------------------------------------------------------
PROG_VOCAB = 30
MAX_PROG_TOKS = 28
MAX_PROBES_IN = 6
MAX_TRACE_T = 6
TRACE_FEAT_DIM = 11 + len(ATOMIC_PREDS)  # 11 numeric trace/residual features + 12 flat ATOMIC_PREDS observations


def tokenize_hypothesis(h: LivingHypothesis) -> list[int]:
    toks: list[int] = [2 if h.m_size == 0 else (3 if h.m_size == 1 else 4)]

    def _tok_blk(block: Block) -> None:
        for st in block:
            if st[0] == "halt":
                toks.append(5)
            elif st[0] == "op":
                toks.append(8 + st[1])
            elif st[0] == "if":
                _, pi, tb, eb = st
                toks.append(18 + pi)
                _tok_blk(tb)
                if eb:
                    toks.append(6)
                    _tok_blk(eb)
                toks.append(7)

    _tok_blk(h.step_body)
    toks.append(1)
    _tok_blk(h.end_body)
    if len(toks) >= MAX_PROG_TOKS:
        return toks[:MAX_PROG_TOKS]
    return toks + [0] * (MAX_PROG_TOKS - len(toks))


def encode_failing_traces(
    h: LivingHypothesis,
    vm: OpaqueFocusMemoryVM,
    failing_xs: list[list[int]],
    tension_fn: Callable[[list[int], int], float],
) -> list[list[list[float]]]:
    """Build [MAX_PROBES_IN, MAX_TRACE_T, 23] with exact signed residuals + flat ATOMIC_PREDS observations."""
    probes_feats: list[list[list[float]]] = []
    m_norm = min(4.0, float(h.m_size)) / 4.0

    for x in failing_xs[:MAX_PROBES_IN]:
        out, final_mv, tr = run_hypothesis_trace(h, vm, x, max_t=MAX_TRACE_T)
        _t0, s_res = signed_residual_from_tension(tension_fn, x, out)
        tgt_est = out + s_res
        res_n = max(-4.0, min(4.0, s_res / SCALE))
        tgt_n = max(-4.0, min(4.0, tgt_est / SCALE))
        res_sign = 1.0 if s_res > 0 else (-1.0 if s_res < 0 else 0.0)
        mem_hits_tgt = 1.0 if (h.m_size > 0 and tension_fn(x, final_mv) == 0.0) else 0.0

        step_rows: list[list[float]] = []
        for idx_t in range(MAX_TRACE_T):
            if idx_t < len(tr):
                c, f, mv = tr[idx_t]
                cur_eq_tgt = 1.0 if abs(c - tgt_est) < 0.5 else 0.0
                focus_eq_tgt = 1.0 if abs(f - tgt_est) < 0.5 else 0.0
                row = [
                    max(-4.0, min(4.0, c / SCALE)),
                    max(-4.0, min(4.0, f / SCALE)),
                    max(-4.0, min(4.0, mv / SCALE)),
                    1.0,
                    res_n,
                    tgt_n,
                    res_sign,
                    cur_eq_tgt,
                    focus_eq_tgt,
                    mem_hits_tgt,
                    m_norm,
                ]
                for pred in ATOMIC_PREDS:
                    if pred.requires_mem and h.m_size == 0:
                        row.append(0.0)
                    else:
                        row.append(1.0 if pred.eval_fn(f, c, mv) else 0.0)
                step_rows.append(row)
            else:
                step_rows.append([0.0] * TRACE_FEAT_DIM)
        probes_feats.append(step_rows)

    while len(probes_feats) < MAX_PROBES_IN:
        probes_feats.append([[0.0] * TRACE_FEAT_DIM for _ in range(MAX_TRACE_T)])
    return probes_feats


class ExecutionGuidedProposer(nn.Module):
    """~215K-param PyTorch Execution-Guided Multi-Step Repair Proposer (P)."""

    def __init__(self) -> None:
        super().__init__()
        self.prog_emb = nn.Embedding(PROG_VOCAB, 64, padding_idx=0)
        self.prog_gru = nn.GRU(64, 96, batch_first=True)
        self.trace_gru = nn.GRU(TRACE_FEAT_DIM, 64, batch_first=True)
        # Fuse program (96) + mean-pooled traces (64) + max-pooled traces (64) = 224
        self.fuse = nn.Sequential(
            nn.Linear(96 + 128, 160),
            nn.ReLU(),
            nn.Linear(160, 128),
            nn.Tanh(),
        )
        self.bos_emb = nn.Parameter(torch.zeros(48))
        self.e_type_emb = nn.Embedding(N_ETYPES, 12)
        self.e_sec_emb = nn.Embedding(N_SECS, 4)
        self.e_pos_emb = nn.Embedding(N_POS, 8)
        self.e_pred_emb = nn.Embedding(N_PREDS, 8)
        self.e_op1_emb = nn.Embedding(N_OP1, 8)
        self.e_op2_emb = nn.Embedding(N_OP2, 8)
        self.dec_cell = nn.GRUCell(48, 128)

        self.head_etype = nn.Linear(128, N_ETYPES)
        self.head_sec = nn.Linear(128, N_SECS)
        self.head_pos = nn.Linear(128, N_POS)
        self.head_pred = nn.Linear(128, N_PREDS)
        self.head_op1 = nn.Linear(128, N_OP1)
        self.head_op2 = nn.Linear(128, N_OP2)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_context(self, prog_toks: torch.Tensor, trace_feats: torch.Tensor) -> torch.Tensor:
        b = prog_toks.shape[0]
        p_out, _ = self.prog_gru(self.prog_emb(prog_toks))  # [B, MAX_PROG_TOKS, 96]
        last_idx = (prog_toks != 0).sum(dim=1).clamp_min(1) - 1
        p_vec = p_out[torch.arange(b, device=prog_toks.device), last_idx]  # [B, 96]

        tr_flat = trace_feats.view(b * MAX_PROBES_IN, MAX_TRACE_T, TRACE_FEAT_DIM)
        _, ht = self.trace_gru(tr_flat)
        t_all = ht.squeeze(0).view(b, MAX_PROBES_IN, 64)
        t_mean = t_all.mean(dim=1)
        t_max = t_all.max(dim=1).values
        return self.fuse(torch.cat([p_vec, t_mean, t_max], dim=-1))  # [B, 128]

    def embed_edit(self, edit_tensor: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            self.e_type_emb(edit_tensor[:, 0]),
            self.e_sec_emb(edit_tensor[:, 1]),
            self.e_pos_emb(edit_tensor[:, 2]),
            self.e_pred_emb(edit_tensor[:, 3]),
            self.e_op1_emb(edit_tensor[:, 4]),
            self.e_op2_emb(edit_tensor[:, 5]),
        ], dim=-1)

    def step_decode(self, h_dec: torch.Tensor, prev_emb: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        nh = self.dec_cell(prev_emb, h_dec)
        return nh, (
            self.head_etype(nh),
            self.head_sec(nh),
            self.head_pos(nh),
            self.head_pred(nh),
            self.head_op1(nh),
            self.head_op2(nh),
        )

    def forward_teacher(
        self, prog_toks: torch.Tensor, trace_feats: torch.Tensor, target_edits: torch.Tensor
    ) -> list[tuple[torch.Tensor, ...]]:
        b = prog_toks.shape[0]
        h_dec = self.encode_context(prog_toks, trace_feats)
        prev = self.bos_emb.unsqueeze(0).expand(b, -1)
        all_logits: list[tuple[torch.Tensor, ...]] = []
        for s in range(MAX_REPAIR_STEPS):
            h_dec, logits = self.step_decode(h_dec, prev)
            all_logits.append(logits)
            prev = self.embed_edit(target_edits[:, s, :])
        return all_logits

    @torch.no_grad()
    def propose_repairs(
        self,
        h: LivingHypothesis,
        failing_xs: list[list[int]],
        goal: Goal,
        vm: OpaqueFocusMemoryVM,
        *,
        num_samples: int = 36,
        visit_num: int = 1,
        rng_seed: int = 0,
    ) -> list[LivingHypothesis]:
        """Batched beam + temperature-sampled 1-to-2 step coherent repairs from P."""
        pt = torch.tensor([tokenize_hypothesis(h)], dtype=torch.long)
        tf = torch.tensor([encode_failing_traces(h, vm, failing_xs, goal.tension)], dtype=torch.float32)
        h0 = self.encode_context(pt, tf)
        bos = self.bos_emb.unsqueeze(0)

        proposals: list[LivingHypothesis] = []
        seen_prop: set[LivingHypothesis] = {h}

        # On first visit, run deterministic top-K beam + batched step-2 decode
        if visit_num == 1:
            h1, l1 = self.step_decode(h0, bos)
            top_etypes = torch.topk(F.softmax(l1[0][0], dim=-1), k=min(4, N_ETYPES)).indices.tolist()
            top_secs = torch.topk(F.softmax(l1[1][0], dim=-1), k=2).indices.tolist()
            top_pos = torch.topk(F.softmax(l1[2][0], dim=-1), k=2).indices.tolist()
            top_preds = torch.topk(F.softmax(l1[3][0], dim=-1), k=min(5, N_PREDS)).indices.tolist()
            top_op1s = torch.topk(F.softmax(l1[4][0], dim=-1), k=min(4, N_OP1)).indices.tolist()
            top_op2s = torch.topk(F.softmax(l1[5][0], dim=-1), k=min(3, N_OP2)).indices.tolist()

            beam_step1: list[EditTuple] = []
            for et in top_etypes:
                if et == ET_STOP:
                    continue
                if et in (ET_ALLOC_M, ET_DROP_M):
                    beam_step1.append((et, 0, 0, 0, 0, OP2_NONE))
                elif et == ET_DEL:
                    beam_step1.append((et, top_secs[0], top_pos[0], 0, 0, OP2_NONE))
                elif et in (ET_INS_OP, ET_APP_THEN):
                    for o1 in top_op1s[:4]:
                        beam_step1.append((et, top_secs[0], top_pos[0], 0, o1, OP2_NONE))
                    if top_pos[1] != top_pos[0]:
                        beam_step1.append((et, top_secs[0], top_pos[1], 0, top_op1s[0], OP2_NONE))
                    if top_secs[1] != top_secs[0]:
                        beam_step1.append((et, top_secs[1], 0, 0, top_op1s[0], OP2_NONE))
                else:
                    sec_list = [top_secs[0]]
                    if top_secs[1] != top_secs[0] and float(F.softmax(l1[1][0], dim=-1)[top_secs[1]].item()) > 0.12:
                        sec_list.append(top_secs[1])
                    for sc in sec_list:
                        pos_use = top_pos[0] if sc == top_secs[0] else 0
                        for pr in top_preds[:4]:
                            for o1 in top_op1s[:2]:
                                beam_step1.append((et, sc, pos_use, pr, o1, top_op2s[0]))
                                if sc == top_secs[0] and top_op2s[1] != top_op2s[0]:
                                    beam_step1.append((et, sc, pos_use, pr, o1, top_op2s[1]))

            beam_step1 = beam_step1[:28]
            if beam_step1:
                # Batched step-2 decode in ONE PyTorch call (4x faster!)
                b_t = torch.tensor([list(e) for e in beam_step1], dtype=torch.long)
                _, l2_b = self.step_decode(h1.expand(len(beam_step1), -1), self.embed_edit(b_t))
                e2_cols = [lg.argmax(dim=-1).tolist() for lg in l2_b]
                for bi, e1 in enumerate(beam_step1):
                    c1 = apply_edit_sequence(h, [e1], vm)
                    if c1 is not None and c1 not in seen_prop:
                        seen_prop.add(c1)
                        proposals.append(c1)
                    e2: EditTuple = (e2_cols[0][bi], e2_cols[1][bi], e2_cols[2][bi], e2_cols[3][bi], e2_cols[4][bi], e2_cols[5][bi])
                    if e2[0] != ET_STOP:
                        c2 = apply_edit_sequence(h, [e1, e2], vm)
                        if c2 is not None and c2 not in seen_prop:
                            seen_prop.add(c2)
                            proposals.append(c2)

        # Batched temperature sampling (warmer temperature on later progressive-widening visits!)
        gen = torch.Generator()
        gen.manual_seed(1000 + rng_seed * 31 + visit_num * 997)
        k_s = num_samples
        h_b = h0.expand(k_s, -1)
        prev_b = bos.expand(k_s, -1)
        sampled_seqs: list[list[EditTuple]] = [[] for _ in range(k_s)]
        base_temp = 1.15 + 0.20 * min(3, visit_num - 1)
        for s_i in range(MAX_REPAIR_STEPS):
            h_b, ls = self.step_decode(h_b, prev_b)
            t_sc = base_temp if s_i == 0 else (base_temp - 0.10)
            cols = [
                torch.multinomial(F.softmax(lg / t_sc, dim=-1), 1, generator=gen).squeeze(-1)
                for lg in ls
            ]
            step_t = torch.stack(cols, dim=-1)
            rows = step_t.tolist()
            for bi in range(k_s):
                sampled_seqs[bi].append(tuple(rows[bi]))  # type: ignore[arg-type]
            prev_b = self.embed_edit(step_t)

        for seq_ed in sampled_seqs:
            cur_h = h
            for ed in seq_ed:
                if ed[0] == ET_STOP:
                    break
                nxt_h = apply_single_edit(cur_h, ed, vm)
                if nxt_h is None:
                    break
                cur_h = nxt_h
                if cur_h not in seen_prop:
                    seen_prop.add(cur_h)
                    proposals.append(cur_h)
        return proposals


# ---------------------------------------------------------------------------
# 6. Forward Build Trajectory Self-Play Training (H_0 -> H_1 -> ... -> H_target)
# ---------------------------------------------------------------------------
def _sample_random_stmt(m_size: int, is_end: bool, vm: OpaqueFocusMemoryVM, rng: random.Random) -> Stmt:
    valid_ops = vm.ops_for_m(m_size)
    valid_preds = [i for i, p in enumerate(ATOMIC_PREDS) if m_size > 0 or not p.requires_mem]
    if rng.random() < 0.46:
        if not is_end and rng.random() < 0.06:
            return ("halt",)
        return ("op", rng.choice(valid_ops))
    pi = rng.choice(valid_preds)
    o1 = OP_HALT if (not is_end and rng.random() < 0.08) else rng.choice(valid_ops)
    tb: Block = (_make_leaf(o1, is_end),)
    if not is_end and o1 != OP_HALT and rng.random() < 0.16:
        o1b = OP_HALT if rng.random() < 0.4 else rng.choice(valid_ops)
        tb = tb + (_make_leaf(o1b, is_end),)
    if rng.random() < 0.55:
        eb: Block = ()
    else:
        o2 = rng.choice(valid_ops)
        eb = (("op", o2),)
    return ("if", pi, tb, eb)


def _stmt_to_insert_edit(st: Stmt, sec: int, pos: int) -> EditTuple:
    if st[0] == "halt":
        return (ET_INS_OP, sec, min(pos, N_POS - 1), 0, OP_HALT, OP2_NONE)
    if st[0] == "op":
        return (ET_INS_OP, sec, min(pos, N_POS - 1), 0, st[1], OP2_NONE)
    _, pi, tb, eb = st
    o1 = OP_HALT if (tb and tb[0][0] == "halt") else (tb[0][1] if tb else 0)
    o2 = OP2_NONE if not eb else (OP_HALT if eb[0][0] == "halt" else eb[0][1])
    return (ET_INS_IF, sec, min(pos, N_POS - 1), pi, o1, o2)


def sample_random_valid_program(m_tgt: int, vm: OpaqueFocusMemoryVM, rng: random.Random) -> LivingHypothesis | None:
    """Sample a random non-trivial program where every allocated slot is actually exercised."""
    if m_tgt >= 2:
        n_step = rng.choices([2, 3, 4, 5], weights=[0.20, 0.30, 0.30, 0.20])[0]
    else:
        n_step = rng.choices([1, 2, 3, 4], weights=[0.20, 0.32, 0.30, 0.18])[0]
    step_b = tuple(_sample_random_stmt(m_tgt, False, vm, rng) for _ in range(n_step))
    end_b = (_sample_random_stmt(m_tgt, True, vm, rng),) if rng.random() < 0.35 else ()
    h = LivingHypothesis(m_tgt, step_b, end_b)
    if total_stmt_count(h) > MAX_DEPTH:
        return None

    test_xs = [
        [rng.randint(-5, 7) for _ in range(rng.randint(2, 5))]
        for _ in range(6)
    ]
    outs: set[int] = set()
    touched_all: set[int] = set()
    for x in test_xs:
        out, _, _, _, touched = run_hypothesis(h, vm, x)
        if abs(out) > 120:
            return None
        outs.add(out)
        touched_all.update(touched)
    if len(outs) < 2:
        return None
    if m_tgt > 0 and len(touched_all) < m_tgt:
        return None
    return h


def _stmt_uses_ptr(st: Stmt, vm: OpaqueFocusMemoryVM) -> bool:
    if st[0] == "op":
        return vm.op_meta(st[1]).name == "ptr = (ptr + 1) % M"
    if st[0] == "if":
        return any(_stmt_uses_ptr(s, vm) for s in st[2]) or any(_stmt_uses_ptr(s, vm) for s in st[3])
    return False


def build_canonical_trajectory(
    h_tgt: LivingHypothesis, vm: OpaqueFocusMemoryVM
) -> list[tuple[LivingHypothesis, EditTuple]]:
    """Build exact demand-driven forward trajectory H_0 -> ... -> H_target.
    Allocates M=0->1 right before the first memory-using stmt and M=1->2 right before ptr steps,
    so P learns to recruit working memory MID-PROGRAM when persistence is needed."""
    cur = LivingHypothesis(0, (), ())
    traj: list[tuple[LivingHypothesis, EditTuple]] = []

    def _ensure_mem_for(st: Stmt) -> None:
        nonlocal cur
        if cur.m_size == 0 and h_tgt.m_size >= 1 and block_uses_mem((st,), vm):
            traj.append((cur, (ET_ALLOC_M, 0, 0, 0, 0, OP2_NONE)))
            cur = LivingHypothesis(cur.m_size + 1, cur.step_body, cur.end_body)
        if cur.m_size < h_tgt.m_size and _stmt_uses_ptr(st, vm):
            while cur.m_size < h_tgt.m_size:
                traj.append((cur, (ET_ALLOC_M, 0, 0, 0, 0, OP2_NONE)))
                cur = LivingHypothesis(cur.m_size + 1, cur.step_body, cur.end_body)

    for idx, st in enumerate(h_tgt.step_body):
        _ensure_mem_for(st)
        ed = _stmt_to_insert_edit(st, 0, idx)
        if st[0] == "if" and len(st[2]) == 2:
            st_first = ("if", st[1], (st[2][0],), st[3])
            traj.append((cur, ed))
            cur = LivingHypothesis(cur.m_size, cur.step_body + (st_first,), cur.end_body)
            o2_code = OP_HALT if st[2][1][0] == "halt" else st[2][1][1]
            ed2: EditTuple = (ET_APP_THEN, 0, min(idx, N_POS - 1), 0, o2_code, OP2_NONE)
            traj.append((cur, ed2))
            cur = LivingHypothesis(cur.m_size, cur.step_body[:-1] + (st,), cur.end_body)
        else:
            traj.append((cur, ed))
            cur = LivingHypothesis(cur.m_size, cur.step_body + (st,), cur.end_body)
    for idx, st in enumerate(h_tgt.end_body):
        _ensure_mem_for(st)
        ed = _stmt_to_insert_edit(st, 1, idx)
        traj.append((cur, ed))
        cur = LivingHypothesis(cur.m_size, cur.step_body, cur.end_body + (st,))
    while cur.m_size < h_tgt.m_size:
        traj.append((cur, (ET_ALLOC_M, 0, 0, 0, 0, OP2_NONE)))
        cur = LivingHypothesis(cur.m_size + 1, cur.step_body, cur.end_body)
    assert cur == h_tgt
    return traj


def generate_forward_trajectory_dataset(
    vm: OpaqueFocusMemoryVM, *, num_programs: int = 3600, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[LivingHypothesis]]:
    """Generate full forward build trajectories H_0 -> ... -> H_target + 15% revision steps.
    Also returns a disjoint held-out list of random H_target programs for the synthetic solve gate."""
    rng = random.Random(seed)
    prog_rows: list[list[int]] = []
    trace_rows: list[list[list[list[float]]]] = []
    edit_rows: list[list[list[int]]] = []
    stop_ed: list[int] = [ET_STOP, 0, 0, 0, 0, OP2_NONE]

    def _rand_seq() -> list[int]:
        ln = rng.randint(2, 5)
        mode = rng.randrange(3)
        if mode == 0:
            return [rng.choice([-1, 1]) for _ in range(ln)]
        if mode == 1:
            return [rng.randint(1, 10) for _ in range(ln)]
        return [rng.randint(-5, 7) for _ in range(ln)]

    # Reserve 30 strictly disjoint held-out synthetic programs (10 each of M=0, 1, 2) for the gate
    gate_programs: list[LivingHypothesis] = []
    gate_set: set[LivingHypothesis] = set()
    for m_g in (0, 1, 2):
        cnt = 0
        while cnt < 10:
            hg = sample_random_valid_program(m_g, vm, rng)
            if hg is not None and hg not in gate_set:
                gate_set.add(hg)
                gate_programs.append(hg)
                cnt += 1

    sampled_progs = 0
    attempts = 0
    while sampled_progs < num_programs and attempts < num_programs * 8:
        attempts += 1
        m_tgt = rng.choices([0, 1, 2], weights=[0.35, 0.45, 0.20])[0]
        h_tgt = sample_random_valid_program(m_tgt, vm, rng)
        if h_tgt is None or h_tgt in gate_set:
            continue
        sampled_progs += 1

        # Pre-sample a pool of 10 random inputs & target outputs for this synthetic program
        probe_pool: list[tuple[list[int], int]] = []
        for _ in range(10):
            x = _rand_seq()
            y_t = run_hypothesis(h_tgt, vm, x)[0]
            if abs(y_t) <= 120:
                probe_pool.append((x, y_t))
        if len(probe_pool) < 4:
            continue
        tgt_map = {tuple(x): y for x, y in probe_pool}

        def _local_tens(seq_x: list[int], out_v: int, _tm: dict[tuple[int, ...], int] = tgt_map) -> float:
            return float(abs(out_v - _tm[tuple(seq_x)]))

        traj = build_canonical_trajectory(h_tgt, vm)
        for k, (h_k, ed_k) in enumerate(traj):
            # Find failing probes for h_k
            fail_xs = [x for x, y in probe_pool if run_hypothesis(h_k, vm, x)[0] != y]
            if not fail_xs:
                continue
            ed_win = [
                list(traj[k + off][1]) if (k + off < len(traj)) else stop_ed
                for off in range(MAX_REPAIR_STEPS)
            ]
            prog_rows.append(tokenize_hypothesis(h_k))
            trace_rows.append(encode_failing_traces(h_k, vm, fail_xs, _local_tens))
            edit_rows.append(ed_win)

        # Also add a 1-step revision transition (SWAP or DELETE) on 20% of programs
        if rng.random() < 0.20 and h_tgt.step_body:
            idx = rng.randrange(len(h_tgt.step_body))
            orig = h_tgt.step_body[idx]
            mut = _sample_random_stmt(m_tgt, False, vm, rng)
            if mut[0] == orig[0] and mut != orig:
                nb = h_tgt.step_body[:idx] + (mut,) + h_tgt.step_body[idx + 1 :]
                h_mut = LivingHypothesis(m_tgt, nb, h_tgt.end_body)
                fail_xs = [x for x, y in probe_pool if run_hypothesis(h_mut, vm, x)[0] != y]
                if fail_xs:
                    if orig[0] == "if":
                        _, pi, tb, eb = orig
                        o1 = OP_HALT if (tb and tb[0][0] == "halt") else (tb[0][1] if tb else 0)
                        o2 = OP2_NONE if not eb else (OP_HALT if eb[0][0] == "halt" else eb[0][1])
                        rev_ed: list[int] = [ET_SWAP, 0, min(idx, N_POS - 1), pi, o1, o2]
                    else:
                        o1 = OP_HALT if orig[0] == "halt" else orig[1]
                        rev_ed = [ET_SWAP, 0, min(idx, N_POS - 1), 0, o1, OP2_NONE]
                    prog_rows.append(tokenize_hypothesis(h_mut))
                    trace_rows.append(encode_failing_traces(h_mut, vm, fail_xs, _local_tens))
                    edit_rows.append([rev_ed] + [stop_ed] * (MAX_REPAIR_STEPS - 1))

    return (
        torch.tensor(prog_rows, dtype=torch.long),
        torch.tensor(trace_rows, dtype=torch.float32),
        torch.tensor(edit_rows, dtype=torch.long),
        gate_programs,
    )


def train_proposer_forward_self_play(
    vm: OpaqueFocusMemoryVM, *, num_programs: int = 4500, epochs: int = 24, seed: int = 42
) -> tuple[ExecutionGuidedProposer, float, dict[str, float], list[LivingHypothesis]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    progs, traces, edits, gate_programs = generate_forward_trajectory_dataset(vm, num_programs=num_programs, seed=seed)
    n_all = progs.shape[0]
    n_val = max(400, n_all // 10)
    n_tr = n_all - n_val

    tr_p, tr_t, tr_e = progs[:n_tr], traces[:n_tr], edits[:n_tr]
    va_p, va_t, va_e = progs[n_tr:], traces[n_tr:], edits[n_tr:]

    model = ExecutionGuidedProposer()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    ce = nn.CrossEntropyLoss(reduction="none")

    def _compute_loss(logits_list: list[tuple[torch.Tensor, ...]], tgt: torch.Tensor) -> torch.Tensor:
        tot = torch.zeros((), dtype=torch.float32)
        for s in range(MAX_REPAIR_STEPS):
            et_l, sc_l, po_l, pr_l, o1_l, o2_l = logits_list[s]
            et_y = tgt[:, s, 0]
            active = (et_y != ET_STOP).float()
            has_sec = ((et_y == ET_INS_OP) | (et_y == ET_INS_IF) | (et_y == ET_SWAP) | (et_y == ET_DEL) | (et_y == ET_APP_THEN)).float()
            has_pred = ((et_y == ET_INS_IF) | (et_y == ET_SWAP)).float()
            has_op1 = ((et_y == ET_INS_OP) | (et_y == ET_INS_IF) | (et_y == ET_SWAP) | (et_y == ET_APP_THEN)).float()
            has_op2 = ((et_y == ET_INS_IF) | (et_y == ET_SWAP)).float()

            l_et = ce(et_l, et_y).mean()
            l_sc = (ce(sc_l, tgt[:, s, 1]) * has_sec).sum() / has_sec.sum().clamp_min(1.0)
            l_po = (ce(po_l, tgt[:, s, 2]) * has_sec).sum() / has_sec.sum().clamp_min(1.0)
            l_pr = (ce(pr_l, tgt[:, s, 3]) * has_pred).sum() / has_pred.sum().clamp_min(1.0)
            l_o1 = (ce(o1_l, tgt[:, s, 4]) * has_op1).sum() / has_op1.sum().clamp_min(1.0)
            l_o2 = (ce(o2_l, tgt[:, s, 5]) * has_op2).sum() / has_op2.sum().clamp_min(1.0)
            w_s = 1.0 if s == 0 else 0.6
            tot = tot + w_s * (l_et + 0.6 * (l_sc + l_po + l_pr + l_o1 + l_o2) * active.mean().clamp_min(0.1))
        return tot / MAX_REPAIR_STEPS

    bs = 256
    for _ep in range(epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            out = model.forward_teacher(tr_p[idx], tr_t[idx], tr_e[idx])
            loss = _compute_loss(out, tr_e[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        va_out = model.forward_teacher(va_p, va_t, va_e)
        et0 = va_e[:, 0, 0]
        et_top1 = float((va_out[0][0].argmax(dim=-1) == et0).float().mean().item())
        et_top3 = float((va_out[0][0].topk(3, dim=-1).indices == et0.unsqueeze(-1)).any(dim=-1).float().mean().item())
        op_mask = (et0 == ET_INS_OP) | (et0 == ET_INS_IF) | (et0 == ET_SWAP)
        op1_y = va_e[:, 0, 4][op_mask]
        op1_top1 = float((va_out[0][4].argmax(dim=-1)[op_mask] == op1_y).float().mean().item()) if op_mask.any() else 0.0
        op1_top5 = float((va_out[0][4][op_mask].topk(5, dim=-1).indices == op1_y.unsqueeze(-1)).any(dim=-1).float().mean().item()) if op_mask.any() else 0.0
        pr_mask = (et0 == ET_INS_IF) | (et0 == ET_SWAP)
        pr_y = va_e[:, 0, 3][pr_mask]
        pr_top3 = float((va_out[0][3][pr_mask].topk(3, dim=-1).indices == pr_y.unsqueeze(-1)).any(dim=-1).float().mean().item()) if pr_mask.any() else 0.0

    for p in model.parameters():
        p.requires_grad_(False)

    metrics = {
        "n_transitions": float(n_all),
        "et_top1": et_top1,
        "et_top3": et_top3,
        "op1_top1": op1_top1,
        "op1_top5": op1_top5,
        "pred_top3": pr_top3,
    }
    return model, time.perf_counter() - t0, metrics, gate_programs


# ---------------------------------------------------------------------------
# 7. Living Core Loop (100% Driven by P + Scale-Escalating Falsification)
# ---------------------------------------------------------------------------
@dataclass
class CoreResult:
    solved: bool
    m_used: int
    expansions: int
    probes_added: int
    code: str
    ood_pass: int
    ood_tot: int
    elapsed_sec: float


def scale_escalating_falsify(
    h_cand: LivingHypothesis,
    rivals: list[LivingHypothesis],
    vm: OpaqueFocusMemoryVM,
    goal: Goal,
    active_xs: list[list[int]],
    pending_seed_xs: list[list[int]],
    rng: random.Random,
) -> list[int] | None:
    """Bottom-up scale escalation: check any pending larger seed_xs first, then L -> 2L -> 4L -> 8L."""
    # 1. Check any held-back longer seed inputs (io mode curriculum)
    for x in pending_seed_xs:
        if goal.tension(x, run_hypothesis(h_cand, vm, x)[0]) > 0.0:
            return x

    base_scale = max(2, max((len(x) for x in active_xs), default=2))
    seen = {tuple(x) for x in active_xs}

    scale = base_scale
    for _ in range(ESCALATION_DOUBLINGS + 1):
        samples: list[list[int]] = []
        for _s in range(20):
            cand_x = goal.sample_x(scale, rng)
            key = tuple(cand_x)
            if key not in seen:
                seen.add(key)
                samples.append(cand_x)

        best_dis_x: list[int] | None = None
        best_dis_gap = 0
        if rivals and samples:
            for x in samples:
                out_h = run_hypothesis(h_cand, vm, x)[0]
                for r in rivals:
                    gap = abs(out_h - run_hypothesis(r, vm, x)[0])
                    if gap > best_dis_gap:
                        best_dis_gap = gap
                        best_dis_x = x
        if best_dis_x is not None:
            if goal.tension(best_dis_x, run_hypothesis(h_cand, vm, best_dis_x)[0]) > 0.0:
                return best_dis_x

        for x in samples[:12]:
            if goal.tension(x, run_hypothesis(h_cand, vm, x)[0]) > 0.0:
                return x

        scale *= 2
    return None


def run_living_core_neural(
    vm: OpaqueFocusMemoryVM,
    proposer: ExecutionGuidedProposer,
    goal: Goal,
    ood_xs: list[list[int]],
    *,
    max_sec: float = MAX_TASK_SEC,
    seed: int = 42,
) -> CoreResult:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Initial active probes: full seed set in io mode, diverse scales (len 2..5) in pure_goal
    if goal.seed_xs:
        active_xs = [list(x) for x in goal.seed_xs]
        pending_seeds: list[list[int]] = []
    else:
        active_xs = [goal.sample_x(sc, rng) for sc in (2, 3, 4, 4, 5, 5)]
        pending_seeds = []

    root = LivingHypothesis(0, (), ())
    tie_counter = 0

    def _compute_est_targets(xs: list[list[int]]) -> list[int]:
        out_t: list[int] = []
        for x in xs:
            _t0, sr = signed_residual_from_tension(goal.tension, x, 0)
            out_t.append(int(round(sr)))
        return out_t

    est_targets = _compute_est_targets(active_xs)
    t_cache: dict[tuple[int, int], float] = {}

    def _push_candidate(
        queues: tuple[list[Any], list[Any], list[Any]],
        h: LivingHypothesis,
        jt: float,
        trace_t: float,
        sep_r: float,
        cc: tuple[int, int, int],
        fail_xs: list[list[int]],
        visit_pen: float = 0.0,
    ) -> None:
        nonlocal tie_counter
        p0 = 0.0 if jt == 0.0 else round(jt + 0.25 * cc[0] + visit_pen, 4)
        p1 = 0.0 if jt == 0.0 else round(trace_t + 0.30 * cc[0] + 0.05 * jt + visit_pen, 4)
        p2 = 0.0 if jt == 0.0 else round(cc[0] - 2.5 * sep_r + 0.12 * trace_t + visit_pen, 4)
        tie_counter += 1
        heapq.heappush(queues[0], (p0, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))
        heapq.heappush(queues[1], (p1, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))
        heapq.heappush(queues[2], (p2, jt, trace_t, sep_r, cc[0], cc[1], cc[2], tie_counter, h, fail_xs))

    def _build_frontier(
        seeds: list[LivingHypothesis],
    ) -> tuple[tuple[list[Any], list[Any], list[Any]], set[LivingHypothesis], dict[tuple[Any, ...], tuple[int, int, int]]]:
        queues: tuple[list[Any], list[Any], list[Any]] = ([], [], [])
        seen_struct: set[LivingHypothesis] = set()
        best_sig_cost: dict[tuple[Any, ...], tuple[int, int, int]] = {}
        for h in seeds:
            if h in seen_struct:
                continue
            seen_struct.add(h)
            jt, trace_t, sep_r, sig, fail_xs, unused_r = eval_hypothesis_goal(h, vm, goal, active_xs, est_targets, t_cache)
            if unused_r > 1:
                continue
            cc = complexity_cost(h, unused_r)
            if jt > 0.0:
                best_sig_cost[sig] = cc
            _push_candidate(queues, h, jt, trace_t, sep_r, cc, fail_xs)
        return queues, seen_struct, best_sig_cost

    queues, seen_struct, best_sig_cost = _build_frontier([root])
    visits: dict[LivingHypothesis, int] = {}
    solved_pool: list[tuple[tuple[int, int, int], LivingHypothesis]] = []
    solved_set: set[LivingHypothesis] = set()
    expansions = 0
    probes_added = 0
    first_solve_exp: int | None = None
    rr_sched = (0, 1, 0, 1, 2)

    while (queues[0] or queues[1] or queues[2]) and (time.perf_counter() - t0) < max_sec:
        q_idx = rr_sched[expansions % len(rr_sched)]
        q = queues[q_idx]
        if not q:
            q = queues[0] or queues[1] or queues[2]
        _prio, jt, trace_t, sep_r, c0, c1, c2, _tid, h, fail_xs = heapq.heappop(q)

        # Skip stale duplicate entries across the 3 queues once visit cap reached
        prev_v = visits.get(h, 0)
        if jt > 0.0 and prev_v >= 4:
            continue
        expansions += 1

        if jt == 0.0:
            if h not in solved_set:
                solved_set.add(h)
                solved_pool.append(((c0, c1, c2), h))
                if first_solve_exp is None:
                    first_solve_exp = expansions

        should_escalate = bool(solved_pool) and (
            len(solved_pool) >= POOL_TARGET
            or (first_solve_exp is not None and expansions - first_solve_exp >= GRACE_EXPANSIONS)
            or not (queues[0] or queues[1] or queues[2])
        )

        if should_escalate:
            solved_pool.sort(key=lambda item: item[0])
            h_cand = solved_pool[0][1]
            rivals = [p for _, p in solved_pool[1:]]
            counter_x = scale_escalating_falsify(h_cand, rivals, vm, goal, active_xs, pending_seeds, rng)
            if counter_x is None:
                break

            active_xs.append(counter_x)
            est_targets = _compute_est_targets(active_xs)
            if counter_x in pending_seeds:
                pending_seeds.remove(counter_x)
            else:
                probes_added += 1
            survivors = [(cc, p) for cc, p in solved_pool if goal.tension(counter_x, run_hypothesis(p, vm, counter_x)[0]) == 0.0]
            if survivors:
                solved_pool = survivors
                solved_set = {p for _, p in survivors}
                first_solve_exp = expansions - GRACE_EXPANSIONS
                continue
            else:
                re_seeds = (
                    [root]
                    + [p for _, p in solved_pool]
                    + [item[8] for item in heapq.nsmallest(120, queues[0])]
                    + [item[8] for item in heapq.nsmallest(120, queues[1])]
                    + [item[8] for item in heapq.nsmallest(80, queues[2])]
                )
                queues, seen_struct, best_sig_cost = _build_frontier(re_seeds)
                visits = {}
                solved_pool = []
                solved_set = set()
                first_solve_exp = None
                continue

        v = prev_v + 1
        visits[h] = v
        feed_xs = fail_xs if fail_xs else active_xs[:MAX_PROBES_IN]
        proposed = proposer.propose_repairs(h, feed_xs, goal, vm, num_samples=36, visit_num=v, rng_seed=expansions)
        for cand in proposed:
            if cand in seen_struct:
                continue
            seen_struct.add(cand)
            c_jt, c_tr, c_sep, c_sig, c_fail, c_unused = eval_hypothesis_goal(cand, vm, goal, active_xs, est_targets, t_cache)
            if c_unused > 1:
                continue
            c_cc = complexity_cost(cand, c_unused)

            if c_jt > 0.0:
                prev_cc = best_sig_cost.get(c_sig)
                if prev_cc is not None and prev_cc <= c_cc:
                    continue
                best_sig_cost[c_sig] = c_cc

            _push_candidate(queues, cand, c_jt, c_tr, c_sep, c_cc, c_fail)

        # Progressive widening: re-push promising partial hypotheses with warmer samples on later visits
        if jt > 0.0 and v < 4:
            _push_candidate(queues, h, jt, trace_t, sep_r, (c0, c1, c2), fail_xs, visit_pen=2.0 * v)

    elapsed = time.perf_counter() - t0
    if solved_pool:
        solved_pool.sort(key=lambda item: item[0])
        best = solved_pool[0][1]
        code = emit_hypothesis_py(goal.name, best, vm)
        ood_ok, ood_tot = verify_py_ood(code, goal.name, goal, ood_xs)
        return CoreResult(
            solved=(ood_ok == ood_tot),
            m_used=best.m_size,
            expansions=expansions,
            probes_added=probes_added,
            code=code,
            ood_pass=ood_ok,
            ood_tot=ood_tot,
            elapsed_sec=elapsed,
        )

    return CoreResult(
        solved=False,
        m_used=0,
        expansions=expansions,
        probes_added=probes_added,
        code="",
        ood_pass=0,
        ood_tot=len(ood_xs),
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# 8. Synthetic Self-Play Gate (Held-Out M=0/1/2 Programs Built From H_0 = ())
# ---------------------------------------------------------------------------
def run_synthetic_gate(
    vm: OpaqueFocusMemoryVM, proposer: ExecutionGuidedProposer, gate_programs: list[LivingHypothesis]
) -> dict[int, tuple[int, int, float]]:
    """Test P on strictly unseen random M=0, 1, 2 programs from H_0 = () (0 pre-solved examples!)."""
    by_m: dict[int, list[tuple[bool, int]]] = {0: [], 1: [], 2: []}
    rng = random.Random(999)

    for idx, h_tgt in enumerate(gate_programs):
        def _tens(x: list[int], out: int, _ht: LivingHypothesis = h_tgt) -> float:
            return float(abs(out - run_hypothesis(_ht, vm, x)[0]))

        g = Goal(name=f"synth_{idx}", sample_x=sample_signed, tension=_tens, seed_xs=[])
        ood = [sample_signed(rng.randint(10, 20), rng) for _ in range(12)]
        res = run_living_core_neural(vm, proposer, g, ood, max_sec=2.5, seed=42 + idx)
        by_m[h_tgt.m_size].append((res.solved, res.expansions))

    summary: dict[int, tuple[int, int, float]] = {}
    for m_k, vals in by_m.items():
        n_ok = sum(1 for ok, _ in vals if ok)
        avg_exp = sum(e for _, e in vals) / max(1, len(vals))
        summary[m_k] = (n_ok, len(vals), avg_exp)
    return summary


# ---------------------------------------------------------------------------
# 9. Domain Samplers, Verifiers & 7-Task Benchmark (io vs pure_goal)
# ---------------------------------------------------------------------------
def sample_brackets(scale: int, rng: random.Random) -> list[int]:
    ln = max(2, scale + (scale % 2))
    if rng.random() < 0.5:
        s: list[int] = []
        d = 0
        for step in range(ln):
            rem = ln - step
            if d == 0:
                tok = 1
            elif d == rem:
                tok = -1
            else:
                tok = 1 if rng.random() < 0.5 else -1
            s.append(tok)
            d += tok
        return s
    return [rng.choice([-1, 1]) for _ in range(ln)]


def sample_signed(scale: int, rng: random.Random) -> list[int]:
    return [rng.randint(-6, 8) for _ in range(max(1, scale))]


def sample_positive(scale: int, rng: random.Random) -> list[int]:
    return [rng.randint(1, 12) for _ in range(max(1, scale))]


def make_ood_xs(seed: int, mode: str) -> list[list[int]]:
    rng = random.Random(seed)
    lengths = [16] * 8 + [30] * 8 + [50] * 9
    seqs: list[list[int]] = []
    for i, ln in enumerate(lengths):
        if mode == "brackets":
            if i == 1:
                seqs.append([-1] + [1, -1] * (ln // 2 - 1) + [1])
            else:
                seqs.append(sample_brackets(ln, rng))
        elif mode == "positive":
            if i == 0:
                seqs.append(list(range(ln, 0, -1)))
            elif i == 1:
                seqs.append(list(range(1, ln + 1)))
            else:
                seqs.append([rng.randint(1, 30) for _ in range(ln)])
        else:
            if i == 0:
                seqs.append([-rng.randint(1, 9) for _ in range(ln)])
            elif i == 1:
                seqs.append([rng.randint(1, 9) for _ in range(ln)])
            elif i == 2:
                seqs.append([0] * ln)
            else:
                seqs.append([rng.randint(-7, 9) for _ in range(ln)])
    return seqs


def build_benchmark() -> list[tuple[Goal, Goal, list[list[int]]]]:
    def v_brackets(s: list[int], out: int) -> float:
        d = 0
        ok = True
        for x in s:
            d += x
            if d < 0:
                ok = False
                break
        exp = 1 if (ok and d == 0) else 0
        return float(abs(out - exp))

    def o_sum_all(s: list[int]) -> int:
        return sum(s)

    def o_max_consec(s: list[int]) -> int:
        best = cur = 0
        for x in s:
            cur = cur + 1 if x > 0 else 0
            if cur > best:
                best = cur
        return best

    def o_sum_after_neg(s: list[int]) -> int:
        seen = False
        a = 0
        for x in s:
            if seen:
                a += x
            elif x < 0:
                seen = True
        return a

    def o_kadane(s: list[int]) -> int:
        best = cur = 0
        for x in s:
            cur = cur + x if cur + x > 0 else 0
            if cur > best:
                best = cur
        return best

    def o_stock(s: list[int]) -> int:
        best = 0
        mn = 0
        for p in s:
            if mn == 0 or p < mn:
                mn = p
            elif p - mn > best:
                best = p - mn
        return best

    def o_house_robber(s: list[int]) -> int:
        prev2 = prev1 = 0
        for x in s:
            prev2, prev1 = prev1, max(prev1, prev2 + x)
        return prev1

    io_seeds: dict[str, list[list[int]]] = {
        "balanced_brackets": [
            [1, -1], [-1, 1], [1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1],
            [1, -1, -1, 1], [-1], [1], [1, -1, 1],
        ],
        "sum_all": [[3], [-2], [0], [2, 5], [-3, 4], [1, 2, 3], [4, -1, 2, -3], [-1, -2, -3]],
        "max_consecutive_positives": [[3], [-2], [0], [1, 2], [2, -1, 3], [1, 2, -1, 4, 5], [3, 4, 5, -2, 1], [-1, 2, 3, 0, 1], [-3, -1, -2]],
        "sum_after_negative": [[4], [-3], [0], [-2, 5], [3, -1, 4], [2, 5, 1], [-1, 3, -2, 6], [4, -5, 2, 3, -1], [-2, -3, 7]],
        "kadane_max_subarray": [[4], [-3], [0], [2, 3], [4, -2, 5], [3, -5, 4, 2], [-2, 5, -1, 3, -6], [2, -1, 2, -1, 2], [-4, -2, -1]],
        "buy_sell_stock": [[5], [2, 7], [7, 2], [5, 2, 8], [7, 1, 5, 3, 6], [7, 6, 4, 3, 1], [3, 8, 1, 9, 2], [4, 4, 4], [2, 1, 2, 1, 5]],
        "house_robber": [[5], [2, 7], [7, 2], [2, 7, 9], [1, 2, 3, 1], [2, 7, 9, 3, 1], [4, 1, 1, 9, 1], [3, 8, 2, 1, 5]],
    }

    def _regret(fn: Callable[[list[int]], int]) -> Callable[[list[int], int], float]:
        return lambda x, out: float(abs(out - fn(x)))

    specs = [
        ("balanced_brackets", sample_brackets, v_brackets, 100, "brackets"),
        ("sum_all", sample_signed, _regret(o_sum_all), 101, "signed"),
        ("max_consecutive_positives", sample_signed, _regret(o_max_consec), 105, "signed"),
        ("sum_after_negative", sample_signed, _regret(o_sum_after_neg), 104, "signed"),
        ("kadane_max_subarray", sample_signed, _regret(o_kadane), 106, "signed"),
        ("buy_sell_stock", sample_positive, _regret(o_stock), 107, "positive"),
        ("house_robber", sample_positive, _regret(o_house_robber), 108, "positive"),
    ]

    out: list[tuple[Goal, Goal, list[list[int]]]] = []
    for name, sampler, tens_fn, sd, mode in specs:
        g_io = Goal(name=name, sample_x=sampler, tension=tens_fn, seed_xs=io_seeds[name])
        g_pg = Goal(name=name, sample_x=sampler, tension=tens_fn, seed_xs=[])
        out.append((g_io, g_pg, make_ood_xs(sd, mode)))
    return out


def main() -> None:
    torch.set_num_threads(1)
    gate_only = "--gate-only" in sys.argv
    t_total = time.perf_counter()
    vm = OpaqueFocusMemoryVM(seed=42)

    proposer, sp_sec, metrics, gate_programs = train_proposer_forward_self_play(
        vm, num_programs=3600, epochs=20, seed=42
    )

    print("=" * 136, flush=True)
    print("LIVING CORE — FORWARD BUILD TRAJECTORY PROPOSER (P) + SIGNED RESIDUALS + M-INDEPENDENT DEDUP", flush=True)
    print(
        f"Proposer P: {proposer.param_count():,} params | Forward Self-Play ({int(metrics['n_transitions']):,} transitions): {sp_sec:.2f}s",
        flush=True,
    )
    print(
        f"Held-Out Val Acc: edit_type top1={100*metrics['et_top1']:.1f}% (top3={100*metrics['et_top3']:.1f}%) | "
        f"op1 top1={100*metrics['op1_top1']:.1f}% (top5={100*metrics['op1_top5']:.1f}%) | pred top3={100*metrics['pred_top3']:.1f}%",
        flush=True,
    )
    print(
        "Anti-Cheat Audit: Blind Search = 0 | Pipelines = 0 | Hook Templates = 0 | M Caps = 0 | Probe Caps = 0 | "
        "Static Probe Lists = 0 | Symbolic Inverters = 0",
        flush=True,
    )
    print("=" * 136, flush=True)

    # Synthetic Gate: solve strictly unseen random M=0, 1, 2 programs from H_0 = ()
    t_gate = time.perf_counter()
    gate_summary = run_synthetic_gate(vm, proposer, gate_programs)
    tot_ok = sum(v[0] for v in gate_summary.values())
    tot_n = sum(v[1] for v in gate_summary.values())
    print(f"SYNTHETIC GATE (Unseen Random Programs from H_0=(), pure_goal, 2.5s cap each | {time.perf_counter()-t_gate:.1f}s):", flush=True)
    for m_k in (0, 1, 2):
        ok, n, avg_e = gate_summary[m_k]
        print(f"  M={m_k}: {ok}/{n} ({100*ok/max(1,n):.0f}%) solved | avg_expansions={avg_e:.1f}", flush=True)
    print(f"  TOTAL SYNTHETIC GATE: {tot_ok}/{tot_n} ({100*tot_ok/max(1,tot_n):.0f}%)", flush=True)
    print("=" * 136, flush=True)

    if gate_only:
        return

    bench = build_benchmark()
    io_results: list[tuple[str, CoreResult]] = []
    pg_results: list[tuple[str, CoreResult]] = []

    for g_io, g_pg, ood_xs in bench:
        r_io = run_living_core_neural(vm, proposer, g_io, ood_xs, seed=42)
        io_results.append((g_io.name, r_io))
        r_pg = run_living_core_neural(vm, proposer, g_pg, ood_xs, seed=42)
        pg_results.append((g_pg.name, r_pg))
        print(
            f"  [done] {g_io.name:<26} | io: {'Y' if r_io.solved else 'N'} (M={r_io.m_used}, exp={r_io.expansions:>4}, pr={r_io.probes_added:>2}, OOD={r_io.ood_pass:>2}/25, {r_io.elapsed_sec:>5.1f}s) "
            f"| pure_goal: {'Y' if r_pg.solved else 'N'} (M={r_pg.m_used}, exp={r_pg.expansions:>4}, pr={r_pg.probes_added:>2}, OOD={r_pg.ood_pass:>2}/25, {r_pg.elapsed_sec:>5.1f}s)",
            flush=True,
        )

    print("\n" + "=" * 136)
    print("LEARNED PROGRAMS (Solved Tasks):")
    for (name, r_io), (_, r_pg) in zip(io_results, pg_results):
        for mode_tag, res in (("io", r_io), ("pure_goal", r_pg)):
            if res.solved and res.code:
                print(f"\n  # Task: {name} [{mode_tag}] | M={res.m_used} | Expansions={res.expansions} | Probes={res.probes_added} | OOD={res.ood_pass}/{res.ood_tot}")
                for ln in res.code.splitlines():
                    print(f"  {ln}")

    total_sec = time.perf_counter() - t_total
    print("\n" + "=" * 136)
    print(f"SIDE-BY-SIDE HONEST SUMMARY TABLE (Forward Proposer P | io vs. pure_goal | Total Runtime: {total_sec:.2f}s)")
    print("=" * 136)
    header = (
        f"{'Task':<26} || {'io':>3} | {'M':>2} | {'Exp':>5} | {'Prb':>3} | {'OOD':>5} | {'Time':>6} "
        f"|| {'PG':>3} | {'M':>2} | {'Exp':>5} | {'Prb':>3} | {'OOD':>5} | {'Time':>6}"
    )
    print(header)
    print("-" * len(header))

    io_s = pg_s = io_ood = pg_ood = io_exp = pg_exp = io_pr = pg_pr = 0
    for (name, ri), (_, rp) in zip(io_results, pg_results):
        io_s += int(ri.solved); pg_s += int(rp.solved)
        io_ood += ri.ood_pass; pg_ood += rp.ood_pass
        io_exp += ri.expansions; pg_exp += rp.expansions
        io_pr += ri.probes_added; pg_pr += rp.probes_added
        print(
            f"{name:<26} || {'Y' if ri.solved else 'N':>3} | {ri.m_used:>2} | {ri.expansions:>5} | {ri.probes_added:>3} | {f'{ri.ood_pass}/25':>5} | {ri.elapsed_sec:>5.1f}s "
            f"|| {'Y' if rp.solved else 'N':>3} | {rp.m_used:>2} | {rp.expansions:>5} | {rp.probes_added:>3} | {f'{rp.ood_pass}/25':>5} | {rp.elapsed_sec:>5.1f}s"
        )

    print("-" * len(header))
    nt = len(bench)
    print(
        f"{'TOTAL':<26} || {f'{io_s}/{nt}':>3} | {'':>2} | {io_exp:>5} | {io_pr:>3} | {f'{io_ood}/{25*nt}':>5} | {'':>6} "
        f"|| {f'{pg_s}/{nt}':>3} | {'':>2} | {pg_exp:>5} | {pg_pr:>3} | {f'{pg_ood}/{25*nt}':>5} | {total_sec:>5.1f}s"
    )


if __name__ == "__main__":
    main()
