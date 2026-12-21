"""Pure First-Principles Living Reasoning Core — Zero Crutches, GPU + Multi-Core Ready.

STRICT FIRST-PRINCIPLES ARCHITECTURE (ONLY THE 3 PRIMITIVES + ONLINE HINDSIGHT):
  1. Substrate (Clean 3-Address Register Machine):
     - Local registers r0..r{M-1} (M=1..4 allocated on demand; r0 is return register).
     - 4 pure symmetric 3-address ops: SET (d = a), ADD (d = a + b), SUB (d = a - b), MUL (d = a * b)
       over atoms {0, 1, cur, r0..r{M-1}}.
     - 3 pure zero-arithmetic comparisons: >, <, == over {0, cur, r0..r{M-1}}.
     - Single clean loop structure (outer over i, optional inner over j in range(i, n), end_body).
     - ZERO hardcoded max/min/range ops, ZERO context/suffix/pipeline/MITM wrapper templates.
  2. Probing = ONLY Neural Proposer P (Pure Neural Beam + Sampling):
     - Trained 100% on random VM self-play forward build trajectories (including on-demand
       mid-program register allocation, Act->Guard, and shuffled statement order; ZERO benchmark tasks).
     - Pure neural top-K beam decoding over P's own logits + batched exploratory sampling.
     - ZERO hand-coded edit macros (no Coherent Register Birth, no Dataflow Liveness,
       no untouched-reg injector, no brute-force guard sweep, no subroutine enumerator/OLS ranker).
  3. Boundary = Full Latent Temporal Boundary + Scale-Escalating Falsification:
     - Direct tension `jt`: sum_x tension(x, r0_final(x)).
     - Latent Temporal tension `trace_t`: sum_x min_{t, k < M} tension(x, r_k(t)) across ALL
       active registers at EVERY execution tick.
     - 12-check Scale-Escalating Falsification (L -> 2L -> 4L -> 8L).
  4. Persistence = Clean 2-Axis Frontier + Dual-Proposer Online Hindsight TTT (P_live):
     - Two un-tuned queues: q0 = Direct (jt + 0.25*c0), q1 = Latent Temporal (trace_t + 0.25*c0).
     - Alternating (0, 1) pop schedule; optional L2-anchored label-free hindsight TTT (`P_live`).

Usage:
  # Train on GPU (auto-detects CUDA) with multi-core trajectory generation, then run Gate 1 + Gate 2:
  python3 test_pure_living_core.py all --n-programs 140000 --epochs 20 --hidden 256 --ckpt pure_proposer_140k.pt
  # Or run Gate 1 / Gate 2 from a saved checkpoint:
  python3 test_pure_living_core.py gate  --ckpt pure_proposer_140k.pt
  python3 test_pure_living_core.py bench --ckpt pure_proposer_140k.pt
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import heapq
import multiprocessing as mp
import os
import random
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 32.0
MAX_M = 4
MAX_DEPTH = 10
MAX_REPAIR_STEPS = 3
MAX_PROBES_IN = 4
MAX_TRACE_T = 24
POOL_TARGET = 3
ESCALATION_DOUBLINGS = 3
VAL_CLAMP = 10**12


# ---------------------------------------------------------------------------
# 1. Unified Goal Interface
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Goal:
    name: str
    sample_x: Callable[[int, random.Random], list[int]]
    tension: Callable[[list[int], int], float]
    seed_xs: list[list[int]]


def signed_residual_from_tension(
    tension_fn: Callable[[list[int], int], float], x: list[int], out: int
) -> tuple[float, float]:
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
# 2. Clean 3-Address Register Machine (4 Pure Ops, 3 Pure Comparisons)
# ---------------------------------------------------------------------------
OP_SET = 0
OP_ADD = 1
OP_SUB = 2
OP_MUL = 3
N_OPS = 4
OP_SYMS = ("=", "+", "-", "*")

# Atoms for 3-address operands: 0 = const 0, 1 = const 1, 2 = cur, 3..6 = r0..r3
ATOM_ZERO = 0
ATOM_ONE = 1
ATOM_CUR = 2
N_ATOMS = 3 + MAX_M  # 7

# Comparisons: 0 = '>', 1 = '<', 2 = '=='
CMP_GT = 0
CMP_LT = 1
CMP_EQ = 2
N_CMP = 3
CMP_SYMS = (">", "<", "==")

# Comparison atoms: 0 = const 0, 1 = cur, 2..5 = r0..r3
N_CMP_ATOMS = 2 + MAX_M  # 6

Stmt = tuple[Any, ...]
Block = tuple[Stmt, ...]


@dataclass(frozen=True)
class PureHypothesis:
    m_size: int        # 1..MAX_M
    outer_body: Block  # sec 0: for i in range(n): cur = seq[i]
    inner_body: Block  # sec 1: optional for j in range(i, n): cur = seq[j]
    end_body: Block    # sec 2: after loops, cur = 0


def _atom_valid(a: int, m_size: int) -> bool:
    return 0 <= a < 3 + m_size


def _cmp_atom_valid(a: int, m_size: int) -> bool:
    return 0 <= a < 2 + m_size


def _op_valid(op: int, dst: int, a: int, b: int, m_size: int) -> bool:
    if not (0 <= op < N_OPS and 0 <= dst < m_size and _atom_valid(a, m_size)):
        return False
    if op == OP_SET:
        return a != 3 + dst
    if not _atom_valid(b, m_size):
        return False
    if a in (ATOM_ZERO, ATOM_ONE) and b in (ATOM_ZERO, ATOM_ONE):
        return False
    if op in (OP_ADD, OP_SUB) and b == ATOM_ZERO:
        return False
    if op == OP_MUL and (a in (ATOM_ZERO, ATOM_ONE) or b in (ATOM_ZERO, ATOM_ONE)):
        return False
    if op == OP_SUB and a == b:
        return False
    return True


def _canon_op(op: int, dst: int, a: int, b: int) -> Stmt:
    if op == OP_SET:
        return ("op", op, dst, a, 0)
    if op in (OP_ADD, OP_MUL) and a > b:
        a, b = b, a
    return ("op", op, dst, a, b)


def _cmp_valid(cm: int, lh: int, rh: int, m_size: int) -> bool:
    return 0 <= cm < N_CMP and _cmp_atom_valid(lh, m_size) and _cmp_atom_valid(rh, m_size) and lh != rh


def count_block_stmts(block: Block) -> int:
    return sum(2 if st[0] == "if" else 1 for st in block)


def total_stmt_count(h: PureHypothesis) -> int:
    return count_block_stmts(h.outer_body) + count_block_stmts(h.inner_body) + count_block_stmts(h.end_body)


def complexity_cost(h: PureHypothesis, unused_regs: int = 0) -> tuple[int, int, int]:
    st = total_stmt_count(h)
    nested_pen = 1 if h.inner_body else 0
    return (st + (h.m_size - 1) + nested_pen + unused_regs, h.m_size, st)


def _read_atom(a: int, regs: list[int], cur: int, touched: set[int] | None) -> int:
    if a == ATOM_ZERO:
        return 0
    if a == ATOM_ONE:
        return 1
    if a == ATOM_CUR:
        return cur
    ri = a - 3
    if touched is not None:
        touched.add(ri)
    return regs[ri]


def _read_cmp_atom(a: int, regs: list[int], cur: int, touched: set[int] | None) -> int:
    if a == 0:
        return 0
    if a == 1:
        return cur
    ri = a - 2
    if touched is not None:
        touched.add(ri)
    return regs[ri]


def _exec_op(st: Stmt, regs: list[int], cur: int, touched: set[int] | None) -> None:
    _, op, dst, a, b = st
    if touched is not None:
        touched.add(dst)
    va = _read_atom(a, regs, cur, touched)
    if op == OP_SET:
        v = va
    else:
        vb = _read_atom(b, regs, cur, touched)
        if op == OP_ADD:
            v = va + vb
        elif op == OP_SUB:
            v = va - vb
        else:
            v = va * vb
    if v > VAL_CLAMP:
        v = VAL_CLAMP
    elif v < -VAL_CLAMP:
        v = -VAL_CLAMP
    regs[dst] = v


def exec_block(block: Block, regs: list[int], cur: int, touched: set[int] | None = None) -> None:
    for st in block:
        if st[0] == "op":
            _exec_op(st, regs, cur, touched)
        else:
            _, cm, lh, rh, inner_op = st
            lv = _read_cmp_atom(lh, regs, cur, touched)
            rv = _read_cmp_atom(rh, regs, cur, touched)
            cond = (lv > rv) if cm == CMP_GT else ((lv < rv) if cm == CMP_LT else (lv == rv))
            if cond:
                _exec_op(inner_op, regs, cur, touched)


def run_hypothesis(h: PureHypothesis, seq: list[int]) -> tuple[int, tuple[int, ...], set[int]]:
    regs = [0] * h.m_size
    touched: set[int] = set()
    n = len(seq)
    has_in = bool(h.inner_body)
    for i in range(n):
        exec_block(h.outer_body, regs, seq[i], touched)
        if has_in:
            for j in range(i, n):
                exec_block(h.inner_body, regs, seq[j], touched)
    if h.end_body:
        exec_block(h.end_body, regs, 0, touched)
    return regs[0], tuple(regs), touched


def run_hypothesis_latent(h: PureHypothesis, seq: list[int]) -> tuple[int, tuple[int, ...], set[int], set[int]]:
    """Run h and collect ALL intermediate values produced in ANY active register across ALL ticks."""
    regs = [0] * h.m_size
    touched: set[int] = set()
    seen_vals: set[int] = {0}
    n = len(seq)
    has_in = bool(h.inner_body)
    for i in range(n):
        exec_block(h.outer_body, regs, seq[i], touched)
        for rv in regs:
            seen_vals.add(rv)
        if has_in:
            for j in range(i, n):
                exec_block(h.inner_body, regs, seq[j], touched)
                for rv in regs:
                    seen_vals.add(rv)
    if h.end_body:
        exec_block(h.end_body, regs, 0, touched)
        for rv in regs:
            seen_vals.add(rv)
    return regs[0], tuple(regs), touched, seen_vals


def run_hypothesis_trace(
    h: PureHypothesis, seq: list[int], max_t: int = MAX_TRACE_T
) -> tuple[int, tuple[int, ...], list[tuple[int, int, int, int, int, float]]]:
    regs = [0] * h.m_size
    m_sz = h.m_size
    trace: list[tuple[int, int, int, int, int, float]] = []
    n = len(seq)
    has_in = bool(h.inner_body)

    def _pad4() -> tuple[int, int, int, int]:
        return (regs[0], regs[1] if m_sz > 1 else 0, regs[2] if m_sz > 2 else 0, regs[3] if m_sz > 3 else 0)

    for i in range(n):
        c_i = seq[i]
        exec_block(h.outer_body, regs, c_i)
        if not has_in and len(trace) < max_t:
            r0, r1, r2, r3 = _pad4()
            trace.append((c_i, r0, r1, r2, r3, 1.0))
        if has_in:
            for j in range(i, n):
                c_j = seq[j]
                exec_block(h.inner_body, regs, c_j)
                if len(trace) < max_t:
                    r0, r1, r2, r3 = _pad4()
                    trace.append((c_j, r0, r1, r2, r3, 1.0 if j == i else 0.0))
    if h.end_body:
        exec_block(h.end_body, regs, 0)
    return regs[0], tuple(regs), trace


def _fmt_atom(a: int) -> str:
    return "0" if a == 0 else ("1" if a == 1 else ("cur" if a == 2 else f"r{a - 3}"))


def _fmt_catom(a: int) -> str:
    return "0" if a == 0 else ("cur" if a == 1 else f"r{a - 2}")


def _fmt_op(st: Stmt) -> str:
    _, op, dst, a, b = st
    if op == OP_SET:
        return f"r{dst} = {_fmt_atom(a)}"
    return f"r{dst} = {_fmt_atom(a)} {OP_SYMS[op]} {_fmt_atom(b)}"


def emit_hypothesis_py(fn_name: str, h: PureHypothesis) -> str:
    lines = [f"def {fn_name}(seq):"]
    lines.append("    " + ", ".join(f"r{k} = 0" for k in range(h.m_size)))

    def _emit_blk(blk: Block, ind: str) -> None:
        for st in blk:
            if st[0] == "op":
                lines.append(f"{ind}{_fmt_op(st)}")
            else:
                _, cm, lh, rh, iop = st
                lines.append(f"{ind}if {_fmt_catom(lh)} {CMP_SYMS[cm]} {_fmt_catom(rh)}:")
                lines.append(f"{ind}    {_fmt_op(iop)}")

    if h.outer_body or h.inner_body:
        lines.append("    for i in range(len(seq)):")
        lines.append("        cur = seq[i]")
        _emit_blk(h.outer_body, "        ")
        if h.inner_body:
            lines.append("        for j in range(i, len(seq)):")
            lines.append("            cur = seq[j]")
            _emit_blk(h.inner_body, "            ")
    if h.end_body:
        lines.append("    cur = 0")
        _emit_blk(h.end_body, "    ")
    lines.append("    return r0")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Clean Reversible Edit Space
# ---------------------------------------------------------------------------
ET_STOP = 0
ET_ALLOC_R = 1
ET_INS_OP = 2
ET_INS_IF = 3
ET_WRAP_IF = 4
ET_SWAP_OP = 5
ET_DEL = 6
N_ETYPES = 7
N_SECS = 3
N_POS = 8

# EditTuple: (etype, sec, pos, op, dst, a, b, cm, lh, rh)
EditTuple = tuple[int, int, int, int, int, int, int, int, int, int]
STOP_EDIT: EditTuple = (ET_STOP, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def _get_sec(h: PureHypothesis, sec: int) -> Block:
    return h.outer_body if sec == 0 else (h.inner_body if sec == 1 else h.end_body)


def _with_sec(h: PureHypothesis, m: int, sec: int, blk: Block) -> PureHypothesis:
    if sec == 0:
        return PureHypothesis(m, blk, h.inner_body, h.end_body)
    if sec == 1:
        return PureHypothesis(m, h.outer_body, blk, h.end_body)
    return PureHypothesis(m, h.outer_body, h.inner_body, blk)


def apply_single_edit(h: PureHypothesis, ed: EditTuple) -> PureHypothesis | None:
    et, sec, pos, op, dst, a, b, cm, lh, rh = ed
    if et == ET_STOP:
        return h
    if et == ET_ALLOC_R:
        if h.m_size >= MAX_M:
            return None
        return PureHypothesis(h.m_size + 1, h.outer_body, h.inner_body, h.end_body)
    if sec < 0 or sec >= N_SECS:
        return None
    m = h.m_size
    blk = _get_sec(h, sec)
    n = len(blk)

    if et == ET_INS_OP:
        if not _op_valid(op, dst, a, b, m):
            return None
        p = min(pos, n)
        nb = blk[:p] + (_canon_op(op, dst, a, b),) + blk[p:]
    elif et == ET_INS_IF:
        if not _cmp_valid(cm, lh, rh, m) or not _op_valid(op, dst, a, b, m):
            return None
        p = min(pos, n)
        nb = blk[:p] + (("if", cm, lh, rh, _canon_op(op, dst, a, b)),) + blk[p:]
    elif et == ET_WRAP_IF:
        if n == 0 or not _cmp_valid(cm, lh, rh, m):
            return None
        p = min(pos, n - 1)
        if blk[p][0] != "op":
            return None
        nb = blk[:p] + (("if", cm, lh, rh, blk[p]),) + blk[p + 1 :]
    elif et == ET_SWAP_OP:
        if n == 0 or not _op_valid(op, dst, a, b, m):
            return None
        p = min(pos, n - 1)
        nop = _canon_op(op, dst, a, b)
        if blk[p][0] == "op":
            nb = blk[:p] + (nop,) + blk[p + 1 :]
        else:
            _, oc, ol, orh, _ = blk[p]
            nb = blk[:p] + (("if", oc, ol, orh, nop),) + blk[p + 1 :]
    elif et == ET_DEL:
        if n == 0:
            return None
        p = min(pos, n - 1)
        nb = blk[:p] + blk[p + 1 :]
    else:
        return None

    nh = _with_sec(h, m, sec, nb)
    if total_stmt_count(nh) > MAX_DEPTH:
        return None
    return nh


def apply_edit_sequence(h: PureHypothesis, edits: list[EditTuple]) -> PureHypothesis | None:
    cur = h
    changed = False
    for ed in edits:
        if ed[0] == ET_STOP:
            break
        nxt = apply_single_edit(cur, ed)
        if nxt is None:
            return None
        if nxt != cur:
            changed = True
        cur = nxt
    return cur if changed else None


# ---------------------------------------------------------------------------
# 4. Tokenization, Trace Encoding & Pure Neural Proposer (Batched Top-K Beam + Sampling)
# ---------------------------------------------------------------------------
PROG_VOCAB = 36
MAX_PROG_LEN = 60
TRACE_FEAT_DIM = 34


def tokenize_hypothesis(h: PureHypothesis) -> list[int]:
    toks: list[int] = [29 + max(1, min(MAX_M, h.m_size))]

    def _eb(blk: Block) -> None:
        for st in blk:
            if st[0] == "op":
                _, op, d, a, b = st
                toks.extend([3, 6 + op, 10 + d, 14 + a, 14 + b])
            else:
                _, cm, lh, rh, iop = st
                _, op, d, a, b = iop
                toks.extend([4, 21 + cm, 24 + lh, 24 + rh, 3, 6 + op, 10 + d, 14 + a, 14 + b, 5])

    _eb(h.outer_body)
    toks.append(1)
    _eb(h.inner_body)
    toks.append(2)
    _eb(h.end_body)
    return toks[:MAX_PROG_LEN] + [0] * max(0, MAX_PROG_LEN - len(toks))


def encode_failing_traces(
    h: PureHypothesis, failing_xs: list[list[int]], tension_fn: Callable[[list[int], int], float]
) -> list[list[list[float]]]:
    sc = SCALE
    m_sz = h.m_size
    m_norm = m_sz / float(MAX_M)
    probes: list[list[list[float]]] = []
    for x in failing_xs[:MAX_PROBES_IN]:
        out_v, _regs, tr = run_hypothesis_trace(h, x, max_t=MAX_TRACE_T)
        _t0, s_res = signed_residual_from_tension(tension_fn, x, out_v)
        tgt_est = out_v + s_res
        res_n = max(-4.0, min(4.0, s_res / sc))
        tgt_n = max(-4.0, min(4.0, tgt_est / sc))
        res_sign = 1.0 if s_res > 0 else (-1.0 if s_res < 0 else 0.0)
        any_hit_mid = 1.0 if any(
            abs(rv - tgt_est) < 0.5 for (_, r0, r1, r2, r3, _) in tr for rv in (r0, r1, r2, r3)[:m_sz]
        ) else 0.0

        rows: list[list[float]] = []
        for idx_t in range(MAX_TRACE_T):
            if idx_t < len(tr):
                c, r0, r1, r2, r3, is_ob = tr[idx_t]
                rows.append([
                    max(-4.0, min(4.0, c / sc)),
                    max(-4.0, min(4.0, r0 / sc)),
                    max(-4.0, min(4.0, r1 / sc)),
                    max(-4.0, min(4.0, r2 / sc)),
                    max(-4.0, min(4.0, r3 / sc)),
                    1.0,
                    is_ob,
                    res_n,
                    tgt_n,
                    res_sign,
                    1.0 if abs(c - tgt_est) < 0.5 else 0.0,
                    1.0 if abs(r0 - tgt_est) < 0.5 else 0.0,
                    1.0 if (m_sz > 1 and abs(r1 - tgt_est) < 0.5) else 0.0,
                    1.0 if (m_sz > 2 and abs(r2 - tgt_est) < 0.5) else 0.0,
                    1.0 if (m_sz > 3 and abs(r3 - tgt_est) < 0.5) else 0.0,
                    any_hit_mid,
                    m_norm,
                    1.0 if c > 0 else 0.0,
                    1.0 if c < 0 else 0.0,
                    1.0 if c == 0 else 0.0,
                    1.0 if r0 > 0 else 0.0,
                    1.0 if r0 == 0 else 0.0,
                    1.0 if c > r0 else 0.0,
                    1.0 if c < r0 else 0.0,
                    1.0 if (m_sz > 1 and c > r1) else 0.0,
                    1.0 if (m_sz > 1 and c < r1) else 0.0,
                    1.0 if (m_sz > 2 and c > r2) else 0.0,
                    1.0 if (m_sz > 2 and c < r2) else 0.0,
                    1.0 if (m_sz > 1 and r0 > r1) else 0.0,
                    1.0 if (m_sz > 1 and r0 < r1) else 0.0,
                    1.0 if (m_sz > 2 and r1 > r2) else 0.0,
                    1.0 if (m_sz > 2 and r1 < r2) else 0.0,
                    1.0 if (m_sz > 2 and r2 > r0) else 0.0,
                    1.0 if (m_sz > 3 and r3 > r0) else 0.0,
                ])
            else:
                rows.append([0.0] * TRACE_FEAT_DIM)
        probes.append(rows)
    while len(probes) < MAX_PROBES_IN:
        probes.append([[0.0] * TRACE_FEAT_DIM for _ in range(MAX_TRACE_T)])
    return probes


class PureNeuralProposer(nn.Module):
    """Execution-Guided Factored Autoregressive Proposer (configurable `hidden`, default 256 -> ~740K params)."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        p_h = hidden // 2
        t_h = hidden // 2
        self.prog_emb = nn.Embedding(PROG_VOCAB, 64, padding_idx=0)
        self.prog_gru = nn.GRU(64, p_h, batch_first=True)
        self.trace_gru = nn.GRU(TRACE_FEAT_DIM, t_h, batch_first=True)
        self.fuse = nn.Sequential(
            nn.Linear(p_h + 2 * t_h, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Edit embeddings (sum = 80 dims)
        self.emb_et = nn.Embedding(N_ETYPES, 10)
        self.emb_sc = nn.Embedding(N_SECS, 6)
        self.emb_po = nn.Embedding(N_POS, 6)
        self.emb_op = nn.Embedding(N_OPS, 8)
        self.emb_ds = nn.Embedding(MAX_M, 8)
        self.emb_a = nn.Embedding(N_ATOMS, 10)
        self.emb_b = nn.Embedding(N_ATOMS, 10)
        self.emb_cm = nn.Embedding(N_CMP, 6)
        self.emb_lh = nn.Embedding(N_CMP_ATOMS, 8)
        self.emb_rh = nn.Embedding(N_CMP_ATOMS, 8)
        self.bos_emb = nn.Parameter(torch.zeros(80))
        self.dec_cell = nn.GRUCell(80, hidden)

        # Factored conditioned heads
        self.head_et = nn.Linear(hidden, N_ETYPES)
        self.head_sc = nn.Linear(hidden + 10, N_SECS)
        self.head_po = nn.Linear(hidden + 10 + 6, N_POS)
        self.head_op = nn.Linear(hidden + 10 + 6 + 6, N_OPS)
        self.head_ds = nn.Linear(hidden + 10 + 6 + 8, MAX_M)
        self.head_a = nn.Linear(hidden + 10 + 8 + 8, N_ATOMS)
        self.head_b = nn.Linear(hidden + 10 + 8 + 8 + 10, N_ATOMS)
        self.head_cm = nn.Linear(hidden + 10 + 6 + 6, N_CMP)
        self.head_lh = nn.Linear(hidden + 10 + 6, N_CMP_ATOMS)
        self.head_rh = nn.Linear(hidden + 10 + 6 + 8, N_CMP_ATOMS)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_edit(self, ed_t: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.emb_et(ed_t[..., 0]),
                self.emb_sc(ed_t[..., 1]),
                self.emb_po(ed_t[..., 2]),
                self.emb_op(ed_t[..., 3]),
                self.emb_ds(ed_t[..., 4]),
                self.emb_a(ed_t[..., 5]),
                self.emb_b(ed_t[..., 6]),
                self.emb_cm(ed_t[..., 7]),
                self.emb_lh(ed_t[..., 8]),
                self.emb_rh(ed_t[..., 9]),
            ],
            dim=-1,
        )

    def encode_context(self, prog_toks: torch.Tensor, trace_feats: torch.Tensor) -> torch.Tensor:
        _, h_p = self.prog_gru(self.prog_emb(prog_toks))
        h_p = h_p.squeeze(0)
        b, p_n, t_n, f_d = trace_feats.shape
        flat = trace_feats.view(b * p_n, t_n, f_d)
        t_out, _ = self.trace_gru(flat)
        valid = flat[:, :, 5] > 0.5
        lengths = valid.long().sum(dim=1).clamp_min(1) - 1
        idx_last = lengths.view(-1, 1, 1).expand(-1, 1, t_out.size(-1))
        h_last = t_out.gather(1, idx_last).squeeze(1)
        h_tr = (h_last * valid.any(dim=1).float().unsqueeze(-1)).view(b, p_n, -1)
        return self.fuse(torch.cat([h_p, h_tr.mean(dim=1), h_tr.max(dim=1).values], dim=-1))

    def _heads_teacher(self, h: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        e_et = self.emb_et(y[:, 0])
        e_sc = self.emb_sc(y[:, 1])
        e_po = self.emb_po(y[:, 2])
        e_op = self.emb_op(y[:, 3])
        e_ds = self.emb_ds(y[:, 4])
        e_a = self.emb_a(y[:, 5])
        e_cm = self.emb_cm(y[:, 7])
        e_lh = self.emb_lh(y[:, 8])
        return (
            self.head_et(h),
            self.head_sc(torch.cat([h, e_et], dim=-1)),
            self.head_po(torch.cat([h, e_et, e_sc], dim=-1)),
            self.head_op(torch.cat([h, e_et, e_sc, e_po], dim=-1)),
            self.head_ds(torch.cat([h, e_et, e_sc, e_op], dim=-1)),
            self.head_a(torch.cat([h, e_et, e_op, e_ds], dim=-1)),
            self.head_b(torch.cat([h, e_et, e_op, e_ds, e_a], dim=-1)),
            self.head_cm(torch.cat([h, e_et, e_sc, e_po], dim=-1)),
            self.head_lh(torch.cat([h, e_et, e_cm], dim=-1)),
            self.head_rh(torch.cat([h, e_et, e_cm, e_lh], dim=-1)),
        )

    def forward_teacher(
        self, prog_toks: torch.Tensor, trace_feats: torch.Tensor, tgt_edits: torch.Tensor
    ) -> list[tuple[torch.Tensor, ...]]:
        h = self.encode_context(prog_toks, trace_feats)
        prev = self.bos_emb.unsqueeze(0).expand(prog_toks.size(0), -1)
        out: list[tuple[torch.Tensor, ...]] = []
        for s in range(MAX_REPAIR_STEPS):
            h = self.dec_cell(prev, h)
            out.append(self._heads_teacher(h, tgt_edits[:, s, :]))
            prev = self.embed_edit(tgt_edits[:, s, :])
        return out

    @torch.no_grad()
    def decode_step_greedy(self, h_prev: torch.Tensor, prev_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dec_cell(prev_emb, h_prev)
        et = self.head_et(h).argmax(dim=-1)
        e_et = self.emb_et(et)
        sc = self.head_sc(torch.cat([h, e_et], dim=-1)).argmax(dim=-1)
        e_sc = self.emb_sc(sc)
        po = self.head_po(torch.cat([h, e_et, e_sc], dim=-1)).argmax(dim=-1)
        e_po = self.emb_po(po)
        op = self.head_op(torch.cat([h, e_et, e_sc, e_po], dim=-1)).argmax(dim=-1)
        e_op = self.emb_op(op)
        ds = self.head_ds(torch.cat([h, e_et, e_sc, e_op], dim=-1)).argmax(dim=-1)
        e_ds = self.emb_ds(ds)
        a = self.head_a(torch.cat([h, e_et, e_op, e_ds], dim=-1)).argmax(dim=-1)
        e_a = self.emb_a(a)
        b = self.head_b(torch.cat([h, e_et, e_op, e_ds, e_a], dim=-1)).argmax(dim=-1)
        cm = self.head_cm(torch.cat([h, e_et, e_sc, e_po], dim=-1)).argmax(dim=-1)
        e_cm = self.emb_cm(cm)
        lh = self.head_lh(torch.cat([h, e_et, e_cm], dim=-1)).argmax(dim=-1)
        e_lh = self.emb_lh(lh)
        rh = self.head_rh(torch.cat([h, e_et, e_cm, e_lh], dim=-1)).argmax(dim=-1)
        return h, torch.stack([et, sc, po, op, ds, a, b, cm, lh, rh], dim=-1)

    @torch.no_grad()
    def decode_step_sample(
        self, h_prev: torch.Tensor, prev_emb: torch.Tensor, temp: float, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dec_cell(prev_emb, h_prev)
        inv_t = 1.0 / max(0.25, temp)

        def _s(logits: torch.Tensor) -> torch.Tensor:
            return torch.multinomial(F.softmax(logits * inv_t, dim=-1), 1, generator=gen).squeeze(-1)

        et = _s(self.head_et(h))
        e_et = self.emb_et(et)
        sc = _s(self.head_sc(torch.cat([h, e_et], dim=-1)))
        e_sc = self.emb_sc(sc)
        po = _s(self.head_po(torch.cat([h, e_et, e_sc], dim=-1)))
        e_po = self.emb_po(po)
        op = _s(self.head_op(torch.cat([h, e_et, e_sc, e_po], dim=-1)))
        e_op = self.emb_op(op)
        ds = _s(self.head_ds(torch.cat([h, e_et, e_sc, e_op], dim=-1)))
        e_ds = self.emb_ds(ds)
        a = _s(self.head_a(torch.cat([h, e_et, e_op, e_ds], dim=-1)))
        e_a = self.emb_a(a)
        b = _s(self.head_b(torch.cat([h, e_et, e_op, e_ds, e_a], dim=-1)))
        cm = _s(self.head_cm(torch.cat([h, e_et, e_sc, e_po], dim=-1)))
        e_cm = self.emb_cm(cm)
        lh = _s(self.head_lh(torch.cat([h, e_et, e_cm], dim=-1)))
        e_lh = self.emb_lh(lh)
        rh = _s(self.head_rh(torch.cat([h, e_et, e_cm, e_lh], dim=-1)))
        return h, torch.stack([et, sc, po, op, ds, a, b, cm, lh, rh], dim=-1)

    @torch.no_grad()
    def expand_top_k_edits(self, h1: torch.Tensor, *, max_edits: int = 44) -> list[EditTuple]:
        """Pure batched neural top-K beam decoding over P's own conditioned logits (ZERO crutches)."""
        lp_et = F.log_softmax(self.head_et(h1)[0], dim=-1)
        out: list[EditTuple] = []
        seen: set[EditTuple] = set()

        def _add(ed: EditTuple) -> None:
            if ed not in seen and len(out) < max_edits:
                seen.add(ed)
                out.append(ed)

        # 1. ALLOC_R (purely by P's own probability)
        if lp_et[ET_ALLOC_R].item() > -4.0:
            _add((ET_ALLOC_R, 0, 0, 0, 0, 0, 0, 0, 0, 0))

        # Batched top-(sec, pos) for edit types 2..6
        ets_t = torch.tensor([ET_INS_OP, ET_INS_IF, ET_WRAP_IF, ET_SWAP_OP, ET_DEL], dtype=torch.long)
        e_ets = self.emb_et(ets_t)
        h_5 = h1.expand(5, -1)
        lp_scs = F.log_softmax(self.head_sc(torch.cat([h_5, e_ets], dim=-1)), dim=-1)

        def _top_sp(et_idx: int, k_sc: int = 2, k_po: int = 2) -> list[tuple[float, int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
            e_et = e_ets[et_idx : et_idx + 1]
            sc_ids = torch.topk(lp_scs[et_idx], min(k_sc, N_SECS)).indices
            e_sc_b = self.emb_sc(sc_ids)
            h_k = h1.expand(len(sc_ids), -1)
            lp_po_b = F.log_softmax(self.head_po(torch.cat([h_k, e_et.expand(len(sc_ids), -1), e_sc_b], dim=-1)), dim=-1)
            res = []
            for i_s, sc_v in enumerate(sc_ids.tolist()):
                top_p = torch.topk(lp_po_b[i_s], min(k_po, N_POS)).indices.tolist()
                for po_v in top_p:
                    res.append((lp_scs[et_idx, sc_v].item() + lp_po_b[i_s, po_v].item(), sc_v, po_v, e_et, e_sc_b[i_s : i_s + 1], self.emb_po(torch.tensor([po_v]))))
            res.sort(key=lambda t: t[0], reverse=True)
            return res

        # 2. INS_OP & SWAP_OP (batched over top op/dst/a/b)
        for et_idx, et, quota in ((0, ET_INS_OP, 16), (3, ET_SWAP_OP, 6)):
            cands: list[tuple[float, EditTuple]] = []
            for sp_lp, sc, po, e_et, e_sc, e_po in _top_sp(et_idx, 2, 2)[:3]:
                lp_op = F.log_softmax(self.head_op(torch.cat([h1, e_et, e_sc, e_po], dim=-1))[0], dim=-1)
                op_ids = torch.topk(lp_op, 3).indices
                e_op_b = self.emb_op(op_ids)
                lp_ds_b = F.log_softmax(self.head_ds(torch.cat([h1.expand(3, -1), e_et.expand(3, -1), e_sc.expand(3, -1), e_op_b], dim=-1)), dim=-1)
                for i_o, op_v in enumerate(op_ids.tolist()):
                    ds_ids = torch.topk(lp_ds_b[i_o], 2).indices
                    e_ds_b = self.emb_ds(ds_ids)
                    lp_a_b = F.log_softmax(self.head_a(torch.cat([h1.expand(2, -1), e_et.expand(2, -1), e_op_b[i_o : i_o + 1].expand(2, -1), e_ds_b], dim=-1)), dim=-1)
                    for i_d, ds_v in enumerate(ds_ids.tolist()):
                        a_ids = torch.topk(lp_a_b[i_d], 2).indices
                        if op_v == OP_SET:
                            for a_v in a_ids.tolist():
                                cands.append((sp_lp + lp_op[op_v].item() + lp_ds_b[i_o, ds_v].item() + lp_a_b[i_d, a_v].item(), (et, sc, po, op_v, ds_v, a_v, 0, 0, 0, 0)))
                        else:
                            e_a_b = self.emb_a(a_ids)
                            lp_b_b = F.log_softmax(
                                self.head_b(torch.cat([h1.expand(2, -1), e_et.expand(2, -1), e_op_b[i_o : i_o + 1].expand(2, -1), e_ds_b[i_d : i_d + 1].expand(2, -1), e_a_b], dim=-1)),
                                dim=-1,
                            )
                            for i_a, a_v in enumerate(a_ids.tolist()):
                                for b_v in torch.topk(lp_b_b[i_a], 2).indices.tolist():
                                    cands.append((sp_lp + lp_op[op_v].item() + lp_ds_b[i_o, ds_v].item() + lp_a_b[i_d, a_v].item() + lp_b_b[i_a, b_v].item(), (et, sc, po, op_v, ds_v, a_v, b_v, 0, 0, 0)))
            cands.sort(key=lambda t: t[0], reverse=True)
            for _, ed in cands[:quota]:
                _add(ed)

        # 3. WRAP_IF
        cands_w: list[tuple[float, EditTuple]] = []
        for sp_lp, sc, po, e_et, e_sc, e_po in _top_sp(2, 2, 2)[:3]:
            lp_cm = F.log_softmax(self.head_cm(torch.cat([h1, e_et, e_sc, e_po], dim=-1))[0], dim=-1)
            cm_ids = torch.topk(lp_cm, 2).indices
            e_cm_b = self.emb_cm(cm_ids)
            lp_lh_b = F.log_softmax(self.head_lh(torch.cat([h1.expand(2, -1), e_et.expand(2, -1), e_cm_b], dim=-1)), dim=-1)
            for i_c, cm_v in enumerate(cm_ids.tolist()):
                lh_ids = torch.topk(lp_lh_b[i_c], 3).indices
                e_lh_b = self.emb_lh(lh_ids)
                lp_rh_b = F.log_softmax(self.head_rh(torch.cat([h1.expand(3, -1), e_et.expand(3, -1), e_cm_b[i_c : i_c + 1].expand(3, -1), e_lh_b], dim=-1)), dim=-1)
                for i_l, lh_v in enumerate(lh_ids.tolist()):
                    for rh_v in torch.topk(lp_rh_b[i_l], 2).indices.tolist():
                        cands_w.append((sp_lp + lp_cm[cm_v].item() + lp_lh_b[i_c, lh_v].item() + lp_rh_b[i_l, rh_v].item(), (ET_WRAP_IF, sc, po, 0, 0, 0, 0, cm_v, lh_v, rh_v)))
        cands_w.sort(key=lambda t: t[0], reverse=True)
        for _, ed in cands_w[:10]:
            _add(ed)

        # 4. INS_IF
        cands_if: list[tuple[float, EditTuple]] = []
        for sp_lp, sc, po, e_et, e_sc, e_po in _top_sp(1, 2, 2)[:2]:
            lp_op = F.log_softmax(self.head_op(torch.cat([h1, e_et, e_sc, e_po], dim=-1))[0], dim=-1)
            lp_cm = F.log_softmax(self.head_cm(torch.cat([h1, e_et, e_sc, e_po], dim=-1))[0], dim=-1)
            top_ops = []
            for op_v in torch.topk(lp_op, 2).indices.tolist():
                e_op = self.emb_op(torch.tensor([op_v]))
                ds_v = self.head_ds(torch.cat([h1, e_et, e_sc, e_op], dim=-1))[0].argmax().item()
                e_ds = self.emb_ds(torch.tensor([ds_v]))
                a_v = self.head_a(torch.cat([h1, e_et, e_op, e_ds], dim=-1))[0].argmax().item()
                b_v = 0 if op_v == OP_SET else self.head_b(torch.cat([h1, e_et, e_op, e_ds, self.emb_a(torch.tensor([a_v]))], dim=-1))[0].argmax().item()
                top_ops.append((lp_op[op_v].item(), op_v, ds_v, a_v, b_v))
            top_cmps = []
            for cm_v in torch.topk(lp_cm, 2).indices.tolist():
                e_cm = self.emb_cm(torch.tensor([cm_v]))
                lh_v = self.head_lh(torch.cat([h1, e_et, e_cm], dim=-1))[0].argmax().item()
                rh_v = self.head_rh(torch.cat([h1, e_et, e_cm, self.emb_lh(torch.tensor([lh_v]))], dim=-1))[0].argmax().item()
                top_cmps.append((lp_cm[cm_v].item(), cm_v, lh_v, rh_v))
            for olp, op_v, ds_v, a_v, b_v in top_ops:
                for clp, cm_v, lh_v, rh_v in top_cmps:
                    cands_if.append((sp_lp + olp + clp, (ET_INS_IF, sc, po, op_v, ds_v, a_v, b_v, cm_v, lh_v, rh_v)))
        cands_if.sort(key=lambda t: t[0], reverse=True)
        for _, ed in cands_if[:8]:
            _add(ed)

        # 5. DEL
        for _lp, sc, po, _e1, _e2, _e3 in _top_sp(4, 2, 1)[:2]:
            _add((ET_DEL, sc, po, 0, 0, 0, 0, 0, 0, 0))

        return out


@torch.no_grad()
def propose_pure(
    proposer: PureNeuralProposer,
    h: PureHypothesis,
    failing_xs: list[list[int]],
    goal: Goal,
    *,
    num_samples: int = 32,
    visit_num: int = 1,
    rng_seed: int = 0,
) -> list[PureHypothesis]:
    """PURE Neural Probing: Top-K Beam Decoding on visit 1 + Batched Sampling (ZERO hand-coded macros!)."""
    p_toks = tokenize_hypothesis(h)
    t_feats = encode_failing_traces(h, failing_xs, goal.tension)
    pt = torch.tensor([p_toks], dtype=torch.long)
    tf = torch.tensor([t_feats], dtype=torch.float32)
    h0 = proposer.encode_context(pt, tf)
    bos = proposer.bos_emb.unsqueeze(0)

    props: list[PureHypothesis] = []
    seen: set[PureHypothesis] = {h}

    # 1. Pure Neural Top-K Beam Decoding (step 1 + greedy step 2)
    if visit_num == 1:
        h1 = proposer.dec_cell(bos, h0)
        beam1 = proposer.expand_top_k_edits(h1, max_edits=44)
        if beam1:
            b_t = torch.tensor([list(e) for e in beam1], dtype=torch.long)
            h2_b, e2_t = proposer.decode_step_greedy(h1.expand(len(beam1), -1), proposer.embed_edit(b_t))
            e2_rows = e2_t.tolist()
            for bi, e1 in enumerate(beam1):
                c1 = apply_edit_sequence(h, [e1])
                if c1 is not None and c1 not in seen:
                    seen.add(c1)
                    props.append(c1)
                if e1[0] == ET_ALLOC_R:
                    for e2s in proposer.expand_top_k_edits(h2_b[bi : bi + 1], max_edits=16):
                        c2 = apply_edit_sequence(h, [e1, e2s])
                        if c2 is not None and c2 not in seen:
                            seen.add(c2)
                            props.append(c2)
                else:
                    e2: EditTuple = tuple(e2_rows[bi])  # type: ignore[assignment]
                    if e2[0] != ET_STOP:
                        c2 = apply_edit_sequence(h, [e1, e2])
                        if c2 is not None and c2 not in seen:
                            seen.add(c2)
                            props.append(c2)

    # 2. Pure Batched Exploratory Sampling
    gen = torch.Generator()
    gen.manual_seed(1000 + rng_seed * 31 + visit_num * 997)
    t_base = 1.05 + 0.18 * min(3, visit_num - 1)
    h_b = h0.expand(num_samples, -1)
    prev_b = bos.expand(num_samples, -1)
    seqs: list[list[EditTuple]] = [[] for _ in range(num_samples)]
    for _ in range(MAX_REPAIR_STEPS):
        h_b, step_t = proposer.decode_step_sample(h_b, prev_b, t_base, gen)
        rows = step_t.tolist()
        for bi in range(num_samples):
            seqs[bi].append(tuple(rows[bi]))  # type: ignore[arg-type]
        prev_b = proposer.embed_edit(step_t)
    for seq_ed in seqs:
        cur_h = h
        for ed in seq_ed:
            if ed[0] == ET_STOP:
                break
            nxt = apply_single_edit(cur_h, ed)
            if nxt is None:
                break
            cur_h = nxt
            if cur_h not in seen:
                seen.add(cur_h)
                props.append(cur_h)
    return props


# ---------------------------------------------------------------------------
# 5. Memory-Efficient Multi-Core Pure Random Self-Play Generator & CUDA Trainer
# ---------------------------------------------------------------------------
def sample_random_valid_program(m_tgt: int, is_nested: bool, rng: random.Random) -> PureHypothesis | None:
    def _rand_op(m: int) -> Stmt:
        for _ in range(20):
            op = rng.choices(range(N_OPS), weights=[0.28, 0.30, 0.28, 0.14])[0]
            ds = rng.randrange(m)
            a = rng.randrange(3 + m)
            b = 0 if op == OP_SET else rng.randrange(3 + m)
            if _op_valid(op, ds, a, b, m):
                return _canon_op(op, ds, a, b)
        return _canon_op(OP_ADD, 0, 3, ATOM_CUR)

    def _rand_stmt(m: int) -> Stmt:
        op_st = _rand_op(m)
        if rng.random() < 0.45:
            for _ in range(20):
                cm = rng.randrange(N_CMP)
                lh = rng.randrange(2 + m)
                rh = rng.randrange(2 + m)
                if _cmp_valid(cm, lh, rh, m):
                    return ("if", cm, lh, rh, op_st)
        return op_st

    if is_nested:
        outer = tuple(_rand_stmt(m_tgt) for _ in range(rng.choice([1, 2])))
        inner = tuple(_rand_stmt(m_tgt) for _ in range(rng.choice([2, 3])))
        end = ()
    else:
        outer = tuple(_rand_stmt(m_tgt) for _ in range(rng.choice([2, 3, 4])))
        inner = ()
        end = (_rand_stmt(m_tgt),) if rng.random() < 0.15 else ()

    h = PureHypothesis(m_tgt, outer, inner, end)
    return h if total_stmt_count(h) <= MAX_DEPTH else None


def _stmt_max_reg(st: Stmt) -> int:
    def _op_max(op_st: Stmt) -> int:
        _, op, d, a, b = op_st
        mx = d
        if a >= 3:
            mx = max(mx, a - 3)
        if op != OP_SET and b >= 3:
            mx = max(mx, b - 3)
        return mx

    if st[0] == "op":
        return _op_max(st)
    _, _cm, lh, rh, iop = st
    mx = _op_max(iop)
    if lh >= 2:
        mx = max(mx, lh - 2)
    if rh >= 2:
        mx = max(mx, rh - 2)
    return mx


def build_on_demand_trajectory(h_tgt: PureHypothesis, rng: random.Random) -> list[tuple[PureHypothesis, EditTuple]]:
    cur = PureHypothesis(1, (), (), ())
    traj: list[tuple[PureHypothesis, EditTuple]] = []
    for sec, blk in ((0, h_tgt.outer_body), (1, h_tgt.inner_body), (2, h_tgt.end_body)):
        if not blk:
            continue
        indices = list(range(len(blk)))
        if rng.random() < 0.50 and len(indices) > 1:
            rng.shuffle(indices)
        placed: list[int] = []
        for idx in indices:
            st = blk[idx]
            need_m = _stmt_max_reg(st) + 1
            while cur.m_size < need_m:
                ed_a: EditTuple = (ET_ALLOC_R, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                nxt = apply_single_edit(cur, ed_a)
                if nxt is None:
                    return traj
                traj.append((cur, ed_a))
                cur = nxt
            pos = sum(1 for pi in placed if pi < idx)
            if st[0] == "op":
                _, op, d, a, b = st
                ed: EditTuple = (ET_INS_OP, sec, pos, op, d, a, b, 0, 0, 0)
                nxt = apply_single_edit(cur, ed)
                if nxt is None:
                    return traj
                traj.append((cur, ed))
                cur = nxt
            else:
                _, cm, lh, rh, iop = st
                _, op, d, a, b = iop
                if rng.random() < 0.50:
                    ed1: EditTuple = (ET_INS_OP, sec, pos, op, d, a, b, 0, 0, 0)
                    nxt1 = apply_single_edit(cur, ed1)
                    if nxt1 is None:
                        return traj
                    traj.append((cur, ed1))
                    cur = nxt1
                    ed2: EditTuple = (ET_WRAP_IF, sec, pos, 0, 0, 0, 0, cm, lh, rh)
                    nxt2 = apply_single_edit(cur, ed2)
                    if nxt2 is None:
                        return traj
                    traj.append((cur, ed2))
                    cur = nxt2
                else:
                    ed = (ET_INS_IF, sec, pos, op, d, a, b, cm, lh, rh)
                    nxt = apply_single_edit(cur, ed)
                    if nxt is None:
                        return traj
                    traj.append((cur, ed))
                    cur = nxt
            placed.append(idx)
    return traj


def _gen_worker_chunk(args: tuple[int, int, set[PureHypothesis]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Generate a chunk of random self-play trajectories and return compact uint8/float16 tensors."""
    n_target, worker_seed, gate_set = args
    rng = random.Random(worker_seed)
    p_rows: list[list[int]] = []
    t_rows: list[list[list[list[float]]]] = []
    e_rows: list[list[list[int]]] = []
    gen = 0
    att = 0
    while gen < n_target and att < n_target * 6:
        att += 1
        is_n = rng.random() < 0.48
        m_t = rng.choices([2, 3, 4], weights=[0.45, 0.40, 0.15])[0] if is_n else rng.choices([1, 2, 3], weights=[0.30, 0.45, 0.25])[0]
        h_star = sample_random_valid_program(m_t, is_n, rng)
        if h_star is None or h_star in gate_set:
            continue
        xs = [[rng.randint(-4, 9) for _ in range(sc)] for sc in (2, 3, 4, 4)]
        outs = {tuple(x): run_hypothesis(h_star, x)[0] for x in xs}
        if len(set(outs.values())) < 2 or max(abs(v) for v in outs.values()) > 2000:
            continue

        def _tens(sx: list[int], ov: int, _o: dict[tuple[int, ...], int] = outs) -> float:
            return float(abs(ov - _o[tuple(sx)]))

        traj = build_on_demand_trajectory(h_star, rng)
        if not traj:
            continue
        gen += 1
        for k, (h_k, _) in enumerate(traj):
            fxs = [x for x in xs if run_hypothesis(h_k, x)[0] != outs[tuple(x)]]
            if not fxs:
                continue
            ew = [list(traj[k + o][1]) if (k + o < len(traj)) else list(STOP_EDIT) for o in range(MAX_REPAIR_STEPS)]
            p_rows.append(tokenize_hypothesis(h_k))
            t_rows.append(encode_failing_traces(h_k, fxs, _tens))
            e_rows.append(ew)

    return (
        torch.tensor(p_rows, dtype=torch.uint8),
        torch.tensor(t_rows, dtype=torch.float16),
        torch.tensor(e_rows, dtype=torch.uint8),
        gen,
    )


def train_pure_proposer(
    *,
    n_programs: int = 14000,
    epochs: int = 20,
    hidden: int = 256,
    batch_size: int | None = None,
    workers: int | None = None,
    seed: int = 2026,
    ckpt_path: str = "/tmp/pure_living_proposer_v1.pt",
) -> tuple[PureNeuralProposer, list[tuple[str, PureHypothesis]]]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if batch_size is None:
        batch_size = 1024 if device.type == "cuda" else 512
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2)))

    # Disjoint Unseen Synthetic Gate (20 random programs: 10 single, 10 nested across M=1..3)
    gate_progs: list[tuple[str, PureHypothesis]] = []
    gate_set: set[PureHypothesis] = set()
    probe_g = [[rng.randint(-4, 8) for _ in range(sc)] for sc in (3, 4, 4, 5)]

    def _nt(h: PureHypothesis, xs: list[list[int]]) -> bool:
        outs = [run_hypothesis(h, x)[0] for x in xs]
        return len(set(outs)) >= 2 and max(abs(v) for v in outs) <= 2000

    for lbl, m_choices, is_n, target_n in [
        ("single_M1", [1], False, 5),
        ("single_M23", [2, 3], False, 5),
        ("nested_M2", [2], True, 5),
        ("nested_M3", [3], True, 5),
    ]:
        cnt = 0
        while cnt < target_n:
            h = sample_random_valid_program(rng.choice(m_choices), is_n, rng)
            if h is None or h in gate_set or not _nt(h, probe_g):
                continue
            gate_set.add(h)
            gate_progs.append((lbl, h))
            cnt += 1

    print(f"Generating {n_programs:,} pure random self-play programs using {workers} worker(s)...", flush=True)
    # Split into smaller sub-chunks so peak RAM stays tiny even at 140,000 programs!
    n_chunks = max(workers, (n_programs + 1999) // 2000)
    per_chunk = (n_programs + n_chunks - 1) // n_chunks
    chunk_args = [(min(per_chunk, max(1, n_programs - i * per_chunk)), seed + 10007 * (i + 1), gate_set) for i in range(n_chunks)]

    if workers > 1 and n_chunks > 1:
        with mp.Pool(processes=workers) as pool:
            results = pool.map(_gen_worker_chunk, chunk_args)
    else:
        results = [_gen_worker_chunk(a) for a in chunk_args]

    p_all = torch.cat([r[0] for r in results], dim=0)
    t_all = torch.cat([r[1] for r in results], dim=0)
    e_all = torch.cat([r[2] for r in results], dim=0)
    gen_tot = sum(r[3] for r in results)
    del results

    n_tot = p_all.size(0)
    mem_mb = (p_all.nbytes + t_all.nbytes + e_all.nbytes) / (1024 * 1024)
    print(f"Generated {n_tot:,} steps from {gen_tot:,} random progs in {time.perf_counter()-t0:.1f}s (dataset RAM: {mem_mb:.1f} MB)", flush=True)

    perm = torch.randperm(n_tot)
    n_val = max(512, min(4096, n_tot // 15))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = PureNeuralProposer(hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss(reduction="none")

    print(f"Training PureNeuralProposer ({model.param_count():,} params, hidden={hidden}) on {device} (bs={batch_size}, epochs={epochs})...", flush=True)
    t_tr0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = tr_idx[torch.randperm(len(tr_idx))]
        ep_loss = 0.0
        nb = 0
        for b0 in range(0, len(order), batch_size):
            bi = order[b0 : b0 + batch_size]
            pb = p_all[bi].to(device=device, dtype=torch.long, non_blocking=True)
            tb = t_all[bi].to(device=device, dtype=torch.float32, non_blocking=True)
            eb = e_all[bi].to(device=device, dtype=torch.long, non_blocking=True)
            opt.zero_grad()
            ll = model.forward_teacher(pb, tb, eb)
            tot = torch.zeros((), dtype=torch.float32, device=device)
            for s in range(MAX_REPAIR_STEPS):
                l_et, l_sc, l_po, l_op, l_ds, l_a, l_b, l_cm, l_lh, l_rh = ll[s]
                ety = eb[:, s, 0]
                h_sec = (ety >= ET_INS_OP).float()
                h_op = ((ety == ET_INS_OP) | (ety == ET_INS_IF) | (ety == ET_SWAP_OP)).float()
                h_b = h_op * (eb[:, s, 3] != OP_SET).float()
                h_cm = ((ety == ET_INS_IF) | (ety == ET_WRAP_IF)).float()
                ls = (
                    ce(l_et, ety).mean()
                    + 0.65 * (ce(l_sc, eb[:, s, 1]) * h_sec).sum() / h_sec.sum().clamp_min(1.0)
                    + 0.55 * (ce(l_po, eb[:, s, 2]) * h_sec).sum() / h_sec.sum().clamp_min(1.0)
                    + 0.70 * (ce(l_op, eb[:, s, 3]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (ce(l_ds, eb[:, s, 4]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (ce(l_a, eb[:, s, 5]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (ce(l_b, eb[:, s, 6]) * h_b).sum() / h_b.sum().clamp_min(1.0)
                    + 0.60 * (ce(l_cm, eb[:, s, 7]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                    + 0.60 * (ce(l_lh, eb[:, s, 8]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                    + 0.60 * (ce(l_rh, eb[:, s, 9]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                )
                tot = tot + (1.0 if s == 0 else 0.55) * ls
            loss = tot / MAX_REPAIR_STEPS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            ep_loss += loss.item()
            nb += 1
        sched.step()
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            model.eval()
            with torch.no_grad():
                vp = p_all[val_idx].to(device=device, dtype=torch.long)
                vt = t_all[val_idx].to(device=device, dtype=torch.float32)
                ve = e_all[val_idx].to(device=device, dtype=torch.long)
                vl = model.forward_teacher(vp, vt, ve)[0]
                vy = ve[:, 0, :]
                et_a = (vl[0].argmax(-1) == vy[:, 0]).float().mean().item()
                ms = vy[:, 0] >= ET_INS_OP
                sc_a = (vl[1][ms].argmax(-1) == vy[ms, 1]).float().mean().item()
                mo = (vy[:, 0] == ET_INS_OP) | (vy[:, 0] == ET_INS_IF) | (vy[:, 0] == ET_SWAP_OP)
                op_a = (vl[3][mo].argmax(-1) == vy[mo, 3]).float().mean().item()
                ds_a = (vl[4][mo].argmax(-1) == vy[mo, 4]).float().mean().item()
                a_a = (vl[5][mo].argmax(-1) == vy[mo, 5]).float().mean().item()
            print(
                f"  ep {ep:2d}/{epochs} | loss={ep_loss/max(1,nb):.3f} | "
                f"val et={et_a:.1%} sec={sc_a:.1%} op={op_a:.1%} dst={ds_a:.1%} a={a_a:.1%} | {time.perf_counter()-t_tr0:.1f}s",
                flush=True,
            )

    model = model.to("cpu").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.save({"state_dict": model.state_dict(), "hidden": hidden, "gate_progs": gate_progs}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path} ({os.path.getsize(ckpt_path)/(1024*1024):.2f} MB) | total {time.perf_counter()-t0:.1f}s", flush=True)
    torch.set_num_threads(1)
    return model, gate_progs


# ---------------------------------------------------------------------------
# 6. Online Hindsight TTT Adapter (Pure Dual-Proposer Portfolio)
# ---------------------------------------------------------------------------
class PureTTTAdapter:
    def __init__(self, base_p: PureNeuralProposer, *, lr: float = 8e-4, anchor_l2: float = 0.20) -> None:
        self.model = copy.deepcopy(base_p)
        self.anchor_l2 = anchor_l2
        self._params: list[nn.Parameter] = []
        self._anchors: list[torch.Tensor] = []
        for name, p in self.model.named_parameters():
            if name.startswith(("fuse.", "dec_cell.", "head_", "bos_emb")):
                p.requires_grad_(True)
                self._params.append(p)
                self._anchors.append(p.detach().clone())
            else:
                p.requires_grad_(False)
        self.opt = torch.optim.Adam(self._params, lr=lr)
        self.ce = nn.CrossEntropyLoss(reduction="none")
        self.buf: list[tuple[list[int], list[list[list[float]]], list[list[int]]]] = []
        self.seen: set[PureHypothesis] = set()
        self.n_updates = 0

    def add_hindsight(self, h_star: PureHypothesis, active_xs: list[list[int]], rng: random.Random) -> None:
        if h_star in self.seen or total_stmt_count(h_star) < 2:
            return
        self.seen.add(h_star)
        outs = {tuple(x): run_hypothesis(h_star, x)[0] for x in active_xs}
        if len(set(outs.values())) < 2 or max(abs(v) for v in outs.values()) > 2000:
            return

        def _ht(sx: list[int], ov: int, _o: dict[tuple[int, ...], int] = outs) -> float:
            return float(abs(ov - _o[tuple(sx)]))

        traj = build_on_demand_trajectory(h_star, rng)
        for k, (hk, _) in enumerate(traj):
            fxs = [x for x in active_xs if run_hypothesis(hk, x)[0] != outs[tuple(x)]]
            if not fxs:
                continue
            ew = [list(traj[k + o][1]) if (k + o < len(traj)) else list(STOP_EDIT) for o in range(MAX_REPAIR_STEPS)]
            self.buf.append((tokenize_hypothesis(hk), encode_failing_traces(hk, fxs, _ht), ew))
        if len(self.buf) > 320:
            self.buf = self.buf[-256:]

    def adapt(self, *, steps: int = 2, batch_size: int = 48) -> None:
        if len(self.buf) < 16:
            return
        self.model.train()
        p_t = torch.tensor([r[0] for r in self.buf], dtype=torch.long)
        tr_t = torch.tensor([r[1] for r in self.buf], dtype=torch.float32)
        e_t = torch.tensor([r[2] for r in self.buf], dtype=torch.long)
        n = len(self.buf)
        for _ in range(steps):
            idx = torch.randperm(n)[: min(batch_size, n)]
            self.opt.zero_grad()
            ll = self.model.forward_teacher(p_t[idx], tr_t[idx], e_t[idx])
            tgt = e_t[idx]
            tot = torch.zeros((), dtype=torch.float32)
            for s in range(MAX_REPAIR_STEPS):
                l_et, l_sc, l_po, l_op, l_ds, l_a, l_b, l_cm, l_lh, l_rh = ll[s]
                ety = tgt[:, s, 0]
                h_sec = (ety >= ET_INS_OP).float()
                h_op = ((ety == ET_INS_OP) | (ety == ET_INS_IF) | (ety == ET_SWAP_OP)).float()
                h_b = h_op * (tgt[:, s, 3] != OP_SET).float()
                h_cm = ((ety == ET_INS_IF) | (ety == ET_WRAP_IF)).float()
                ls = (
                    self.ce(l_et, ety).mean()
                    + 0.65 * (self.ce(l_sc, tgt[:, s, 1]) * h_sec).sum() / h_sec.sum().clamp_min(1.0)
                    + 0.55 * (self.ce(l_po, tgt[:, s, 2]) * h_sec).sum() / h_sec.sum().clamp_min(1.0)
                    + 0.70 * (self.ce(l_op, tgt[:, s, 3]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (self.ce(l_ds, tgt[:, s, 4]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (self.ce(l_a, tgt[:, s, 5]) * h_op).sum() / h_op.sum().clamp_min(1.0)
                    + 0.65 * (self.ce(l_b, tgt[:, s, 6]) * h_b).sum() / h_b.sum().clamp_min(1.0)
                    + 0.60 * (self.ce(l_cm, tgt[:, s, 7]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                    + 0.60 * (self.ce(l_lh, tgt[:, s, 8]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                    + 0.60 * (self.ce(l_rh, tgt[:, s, 9]) * h_cm).sum() / h_cm.sum().clamp_min(1.0)
                )
                tot = tot + (1.0 if s == 0 else 0.55) * ls
            anc = sum(((p - a) ** 2).mean() for p, a in zip(self._params, self._anchors))
            loss = (tot / MAX_REPAIR_STEPS) + self.anchor_l2 * anc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._params, 1.0)
            self.opt.step()
        self.model.eval()
        self.n_updates += 1


# ---------------------------------------------------------------------------
# 7. Pure 2-Queue Living Core (Boundary + Persistence + Probing — ZERO Crutches)
# ---------------------------------------------------------------------------
def eval_pure(h: PureHypothesis, goal: Goal, active_xs: list[list[int]]) -> tuple[float, float, tuple[Any, ...], list[list[int]], int]:
    jt = 0.0
    trace_t = 0.0
    fail_xs: list[list[int]] = []
    sig_parts: list[tuple[int, tuple[int, ...]]] = []
    all_touched: set[int] = set()
    for x in active_xs:
        out, regs_t, touched, seen_vals = run_hypothesis_latent(h, x)
        all_touched.update(touched)
        sig_parts.append((out, regs_t))
        tv = goal.tension(x, out)
        jt += tv
        best_lt = tv
        if best_lt > 0.0:
            for sv in seen_vals:
                if sv != out:
                    st = goal.tension(x, sv)
                    if st < best_lt:
                        best_lt = st
                        if best_lt == 0.0:
                            break
        trace_t += best_lt
        if tv > 0.0:
            fail_xs.append(x)
    unused = max(0, (h.m_size - 1) - len(all_touched - {0}))
    sig = (h.m_size, bool(h.inner_body), bool(h.end_body), tuple(sig_parts))
    return jt, trace_t, sig, fail_xs, unused


def falsify_pure(
    h: PureHypothesis, rivals: list[PureHypothesis], goal: Goal, active_xs: list[list[int]], rng: random.Random
) -> list[int] | None:
    base_len = max([2] + [len(x) for x in active_xs])
    active_set = {tuple(x) for x in active_xs}
    for d in range(ESCALATION_DOUBLINGS + 1):
        scale = min(48, base_len * (2**d))
        for _ in range(12):
            x = goal.sample_x(scale, rng)
            if tuple(x) in active_set:
                continue
            out = run_hypothesis(h, x)[0]
            if goal.tension(x, out) > 0.0:
                return x
            for r in rivals[:3]:
                if run_hypothesis(r, x)[0] != out and goal.tension(x, out) > 0.0:
                    return x
    return None


@dataclass
class PureResult:
    solved: bool
    expansions: int
    ttt_updates: int
    ood_pass: int
    ood_tot: int
    elapsed_sec: float
    code: str


def run_pure_core(
    base_proposer: PureNeuralProposer,
    goal: Goal,
    ood_xs: list[list[int]],
    *,
    enable_ttt: bool = True,
    max_sec: float = 60.0,
    seed: int = 42,
) -> PureResult:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    active_xs = [list(x) for x in goal.seed_xs] if goal.seed_xs else [goal.sample_x(sc, rng) for sc in (3, 3, 4, 4, 5, 5)]
    adapter = PureTTTAdapter(base_proposer) if enable_ttt else None
    live_p = adapter.model if adapter is not None else base_proposer

    root = PureHypothesis(1, (), (), ())
    tie = 0

    def _push(q0: list[Any], q1: list[Any], h: PureHypothesis, jt: float, tr: float, cc: tuple[int, int, int], fxs: list[list[int]], vp: float = 0.0) -> None:
        nonlocal tie
        tie += 1
        p0 = 0.0 if jt == 0.0 else round(jt + 0.25 * cc[0] + vp, 4)
        p1 = 0.0 if jt == 0.0 else round(tr + 0.25 * cc[0] + vp, 4)
        heapq.heappush(q0, (p0, jt, tr, cc[0], cc[1], cc[2], tie, h, fxs))
        heapq.heappush(q1, (p1, jt, tr, cc[0], cc[1], cc[2], tie, h, fxs))

    def _build(seeds: list[PureHypothesis]) -> tuple[list[Any], list[Any], set[PureHypothesis], dict[tuple[Any, ...], tuple[int, int, int]]]:
        q0: list[Any] = []
        q1: list[Any] = []
        seen: set[PureHypothesis] = set()
        bsig: dict[tuple[Any, ...], tuple[int, int, int]] = {}
        for h in seeds:
            if h in seen:
                continue
            seen.add(h)
            jt, tr, sig, fxs, un = eval_pure(h, goal, active_xs)
            if un > 1:
                continue
            cc = complexity_cost(h, un)
            if jt > 0.0:
                bsig[sig] = cc
            _push(q0, q1, h, jt, tr, cc, fxs)
        return q0, q1, seen, bsig

    q0, q1, seen, bsig = _build([root])
    visits: dict[PureHypothesis, int] = {}
    solved_pool: list[tuple[tuple[int, int, int], PureHypothesis]] = []
    solved_set: set[PureHypothesis] = set()
    first_solve: int | None = None
    exps = 0
    sol: PureHypothesis | None = None

    while (q0 or q1) and (time.perf_counter() - t0) < max_sec:
        q = (q0 if exps % 2 == 0 else q1) or q0 or q1
        _pr, jt, tr, c0, c1, c2, _tid, h, fxs = heapq.heappop(q)
        pv = visits.get(h, 0)
        if jt > 0.0 and pv >= 4:
            continue
        exps += 1
        if jt == 0.0 and h not in solved_set:
            solved_set.add(h)
            solved_pool.append(((c0, c1, c2), h))
            if first_solve is None:
                first_solve = exps

        if solved_pool and (len(solved_pool) >= POOL_TARGET or (first_solve is not None and exps - first_solve >= 30) or not (q0 or q1)):
            solved_pool.sort(key=lambda it: it[0])
            hc = solved_pool[0][1]
            rivals = [p for _, p in solved_pool[1:]]
            cx = falsify_pure(hc, rivals, goal, active_xs, rng)
            if cx is None:
                sol = hc
                break
            active_xs.append(cx)
            surv = [(cc, p) for cc, p in solved_pool if goal.tension(cx, run_hypothesis(p, cx)[0]) == 0.0]
            if surv:
                solved_pool, solved_set = surv, {p for _, p in surv}
                first_solve = exps - 30
                continue
            re_seeds = [root] + [p for _, p in solved_pool] + [it[7] for it in heapq.nsmallest(100, q0)] + [it[7] for it in heapq.nsmallest(100, q1)]
            solved_pool, solved_set, first_solve = [], set(), None
            q0, q1, seen, bsig = _build(re_seeds)
            visits = {}
            continue

        v = pv + 1
        visits[h] = v
        feed = fxs if fxs else active_xs[:MAX_PROBES_IN]
        prop_now = live_p if (adapter is not None and v % 2 == 0) else base_proposer
        for cand in propose_pure(prop_now, h, feed, goal, num_samples=32, visit_num=v, rng_seed=exps):
            if cand in seen:
                continue
            seen.add(cand)
            c_jt, c_tr, c_sig, c_fail, c_un = eval_pure(cand, goal, active_xs)
            if c_un > 1:
                continue
            c_cc = complexity_cost(cand, c_un)
            if c_jt == 0.0:
                if cand not in solved_set:
                    solved_set.add(cand)
                    solved_pool.append((c_cc, cand))
                    if first_solve is None:
                        first_solve = exps
                _push(q0, q1, cand, c_jt, c_tr, c_cc, c_fail)
                continue
            prev_cc = bsig.get(c_sig)
            if prev_cc is not None and (prev_cc[0] == c_cc[0] or prev_cc[0] + 1 < c_cc[0]):
                continue
            if prev_cc is None or c_cc < prev_cc:
                bsig[c_sig] = c_cc
            _push(q0, q1, cand, c_jt, c_tr, c_cc, c_fail)
            if adapter is not None and adapter.n_updates < 10 and c_cc[0] <= 6 and (c_jt < jt or c_tr < tr):
                adapter.add_hindsight(cand, active_xs, rng)
        if v < 4:
            _push(q0, q1, h, jt, tr, (c0, c1, c2), fxs, vp=1.5 * v)
        if adapter is not None and adapter.n_updates < 10 and exps % 120 == 0 and len(adapter.buf) >= 16:
            adapter.adapt(steps=2, batch_size=48)

    elapsed = time.perf_counter() - t0
    if sol is None:
        return PureResult(False, exps, adapter.n_updates if adapter else 0, 0, len(ood_xs), elapsed, "")
    ood_ok = sum(1 for x in ood_xs if goal.tension(x, run_hypothesis(sol, x)[0]) == 0.0)
    return PureResult(True, exps, adapter.n_updates if adapter else 0, ood_ok, len(ood_xs), elapsed, emit_hypothesis_py(f"solve_{goal.name}", sol))


# ---------------------------------------------------------------------------
# 8. Honest Benchmarks (Unseen Synthetic Gate + Real Algorithmic Tasks)
# ---------------------------------------------------------------------------
def build_real_tasks() -> list[tuple[str, Goal, list[list[int]], float]]:
    rng = random.Random(2026)

    def _kadane(a: list[int]) -> int:
        best = cur = 0
        for v in a:
            cur = max(0, cur + v)
            best = max(best, cur)
        return best

    def _rob(a: list[int]) -> int:
        p2 = p1 = 0
        for v in a:
            p2, p1 = p1, max(p1, p2 + v)
        return p1

    def _lc907(a: list[int]) -> int:
        tot = 0
        for i in range(len(a)):
            mn = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                tot += mn
        return tot

    def _lc2104(a: list[int]) -> int:
        tot = 0
        for i in range(len(a)):
            mn = mx = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                if a[j] > mx:
                    mx = a[j]
                tot += mx - mn
        return tot

    def _lc84(a: list[int]) -> int:
        best = 0
        for i in range(len(a)):
            mn = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                best = max(best, mn * (j - i + 1))
        return best

    ood_pos = [[rng.randint(1, 20) for _ in range(rng.randint(8, 20))] for _ in range(25)]
    ood_mix = [[rng.randint(-15, 15) for _ in range(rng.randint(8, 20))] for _ in range(25)]

    return [
        ("sum_all", Goal("sum_all", lambda s, r: [r.randint(-8, 10) for _ in range(s)], lambda x, o: float(abs(o - sum(x))), []), ood_mix, 20.0),
        ("kadane_max_subarray", Goal("kadane", lambda s, r: [r.randint(-6, 8) for _ in range(s)], lambda x, o: float(abs(o - _kadane(x))), []), ood_mix, 45.0),
        ("house_robber", Goal("house_robber", lambda s, r: [r.randint(1, 10) for _ in range(s)], lambda x, o: float(abs(o - _rob(x))), []), ood_pos, 45.0),
        ("LC 907 (Subarray Mins)", Goal("lc907", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc907(x))), []), [[3, 1, 2, 4], [11, 81, 94, 43, 3]] + ood_pos, 90.0),
        ("LC 2104 (Subarray Ranges)", Goal("lc2104", lambda s, r: [r.randint(-6, 8) for _ in range(s)], lambda x, o: float(abs(o - _lc2104(x))), []), [[1, 2, 3], [1, 3, 3], [4, -2, -3, 4, 1]] + ood_mix, 120.0),
        ("LC 84 (Largest Rect, Hard)", Goal("lc84", lambda s, r: [r.randint(1, 8) for _ in range(s)], lambda x, o: float(abs(o - _lc84(x))), []), [[2, 1, 5, 6, 2, 3], [2, 4]] + ood_pos, 120.0),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure First-Principles Living Reasoning Core")
    parser.add_argument("mode", nargs="?", default="all", choices=["all", "train", "gate", "bench"])
    parser.add_argument("--n-programs", type=int, default=14000, help="Number of random self-play programs to generate")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--hidden", type=int, default=256, help="Proposer hidden width (192=~380K, 256=~740K, 384=~1.6M)")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: 1024 on CUDA, 512 on CPU)")
    parser.add_argument("--workers", type=int, default=None, help="CPU workers for trajectory generation")
    parser.add_argument("--ckpt", type=str, default="/tmp/pure_living_proposer_v1.pt", help="Checkpoint path")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    if args.mode in ("all", "train"):
        model, gate_progs = train_pure_proposer(
            n_programs=args.n_programs,
            epochs=args.epochs,
            hidden=args.hidden,
            batch_size=args.batch_size,
            workers=args.workers,
            seed=args.seed,
            ckpt_path=args.ckpt,
        )
    else:
        torch.set_num_threads(1)
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model = PureNeuralProposer(hidden=ckpt.get("hidden", 192))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        gate_progs = ckpt["gate_progs"]
        print(f"Loaded PureNeuralProposer: {args.ckpt} ({model.param_count():,} params, hidden={model.hidden})", flush=True)

    if args.mode in ("all", "train", "gate"):
        print("\n=== GATE 1: Disjoint Unseen Synthetic Gate (20 Random Programs, pure_goal, 15s cap) ===", flush=True)
        rng_o = random.Random(999)
        ood_s = [[rng_o.randint(-4, 8) for _ in range(rng_o.randint(5, 10))] for _ in range(12)]
        by_lbl: dict[str, list[int]] = {}
        tot_ok = 0
        for idx, (lbl, h_tgt) in enumerate(gate_progs):
            g = Goal(f"gate_{idx}", lambda sc, r: [r.randint(-4, 8) for _ in range(sc)], lambda x, o, _h=h_tgt: float(abs(o - run_hypothesis(_h, x)[0])), [])
            res = run_pure_core(model, g, ood_s, enable_ttt=True, max_sec=15.0, seed=42 + idx)
            ok = res.solved and res.ood_pass == res.ood_tot
            tot_ok += int(ok)
            by_lbl.setdefault(lbl, []).append(int(ok))
            print(f"  [{idx:2d}] {lbl:<11} | {'PASS' if ok else 'FAIL'} | exp={res.expansions:4d} | ttt={res.ttt_updates} | {res.elapsed_sec:.2f}s", flush=True)
        print("-" * 72)
        for lbl, vals in by_lbl.items():
            print(f"  {lbl:<11}: {sum(vals)}/{len(vals)} ({100*sum(vals)/len(vals):.0f}%)")
        print(f"UNSEEN SYNTHETIC GATE TOTAL: {tot_ok}/{len(gate_progs)} ({100*tot_ok/len(gate_progs):.0f}%)", flush=True)

    if args.mode in ("all", "bench"):
        print("\n=== GATE 2: Real Algorithmic Benchmarks (pure_goal, 0 examples, ZERO crutches) ===", flush=True)
        for name, g, ood, cap in build_real_tasks():
            res = run_pure_core(model, g, ood, enable_ttt=True, max_sec=cap, seed=42)
            print(
                f"  {name:<26} | Solved={str(res.solved):<5} | Exp={res.expansions:4d} | TTT={res.ttt_updates:2d} | "
                f"OOD={res.ood_pass:2d}/{res.ood_tot:2d} | Time={res.elapsed_sec:6.2f}s",
                flush=True,
            )
            if res.solved:
                print(res.code, flush=True)


if __name__ == "__main__":
    main()
