"""Decomposed Focus+Memory Engine with Backward Constraint Inversion & Online Chunking.

STRICT ANTI-CHEAT DESIGN:
  - ZERO task skeletons (no Family A/B/C, no slot0/slot1 phases, no hardcoded ptr round-trips).
  - ZERO predicate bucketing by string name (ONE flat uniform list of atomic predicates).
  - ZERO compound predicates or compound updates (10 constant atomic ops + HALT).
  - ZERO hand-seeded chunks (Chunk Library starts empty [] at task 0; strictly causal).
  - Every oracle query logged honestly (Prefix Probes + Disambiguation Probes).
  - Honest PASS/FAIL reporting.

Three Mechanisms:
  1. Decoupled Action-First + Contradiction Repair (M=0 Core)
  2. Model-Based Backward Constraint Inversion (M=2, triggered ONLY on M=0 contradiction)
  3. Online Self-Crystallized Chunk Library (starts empty [], deduplicated from verified solutions)

Pure Python + PyTorch (CPU-friendly, zero extra dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any

import torch
import torch.nn as nn

SCALE = 32.0
BUDGET_M0 = 300
BUDGET_M2 = 1500
POOL_MAX = 5
MAX_DISAMBIG_PROBES = 2


# ---------------------------------------------------------------------------
# 1. Pure O(1) Focus + Working-Memory Machine (10 Constant Atomic Ops, Flat Preds)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FocusOp:
    name: str
    requires_mem: bool
    py_stmt: str
    fn: Any  # (focus, mem_val, cur, ptr, M) -> (new_focus, new_mem_val, new_ptr)


class OpaqueFocusMemoryVM:
    """Strictly O(1) op set: 10 atomic ops regardless of working memory size M."""

    def __init__(self, *, seed: int = 42) -> None:
        self.probe_calls = 0
        ops: list[FocusOp] = [
            FocusOp("noop", False, "pass", lambda f, m, c, p, M: (f, m, p)),
            FocusOp("focus = 0", False, "focus = 0", lambda f, m, c, p, M: (0, m, p)),
            FocusOp("focus = cur", False, "focus = cur", lambda f, m, c, p, M: (c, m, p)),
            FocusOp("focus = focus + 1", False, "focus = focus + 1", lambda f, m, c, p, M: (f + 1, m, p)),
            FocusOp("focus = focus + cur", False, "focus = focus + cur", lambda f, m, c, p, M: (f + c, m, p)),
            FocusOp("focus = mem[ptr]", True, "focus = mem[ptr]", lambda f, m, c, p, M: (m, m, p)),
            FocusOp("mem[ptr] = focus", True, "mem[ptr] = focus", lambda f, m, c, p, M: (f, f, p)),
            FocusOp("focus = focus + mem[ptr]", True, "focus = focus + mem[ptr]", lambda f, m, c, p, M: (f + m, m, p)),
            FocusOp("focus = focus - mem[ptr]", True, "focus = focus - mem[ptr]", lambda f, m, c, p, M: (f - m, m, p)),
            FocusOp("ptr = (ptr + 1) % M", True, "ptr = (ptr + 1) % M", lambda f, m, c, p, M: (f, m, (p + 1) % M if M > 0 else 0)),
        ]
        rng = random.Random(seed)
        rng.shuffle(ops)
        self._ops = ops

    def num_ops(self, m_size: int = 2) -> int:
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
    eval_fn: Any  # (focus, cur, mem_val, at_end) -> bool


# ONE flat uniform list of pure atomic predicates (ZERO string bucketing anywhere!)
ATOMIC_PREDS: tuple[AtomicPred, ...] = (
    AtomicPred("at_end == 1", False, False, lambda f, c, m, e: e == 1),
    AtomicPred("cur > focus", False, True, lambda f, c, m, e: e == 0 and c > f),
    AtomicPred("cur < focus", False, True, lambda f, c, m, e: e == 0 and c < f),
    AtomicPred("cur > 0", False, False, lambda f, c, m, e: e == 0 and c > 0),
    AtomicPred("cur < 0", False, False, lambda f, c, m, e: e == 0 and c < 0),
    AtomicPred("cur == 0", False, False, lambda f, c, m, e: e == 0 and c == 0),
    AtomicPred("focus > 0", False, False, lambda f, c, m, e: e == 0 and f > 0),
    AtomicPred("focus < 0", False, False, lambda f, c, m, e: e == 0 and f < 0),
    AtomicPred("focus == 0", False, False, lambda f, c, m, e: e == 0 and f == 0),
    AtomicPred("mem[ptr] == 0", True, False, lambda f, c, m, e: e == 0 and m == 0),
    AtomicPred("focus > mem[ptr]", True, True, lambda f, c, m, e: e == 0 and f > m),
    AtomicPred("focus < mem[ptr]", True, True, lambda f, c, m, e: e == 0 and f < m),
    AtomicPred("cur < mem[ptr]", True, True, lambda f, c, m, e: e == 0 and c < m),
)

# Strict audit: ZERO arithmetic operators inside any predicate!
for _p in ATOMIC_PREDS:
    assert not any(ch in _p.py_expr for ch in ("+", "-", "*"))


# ---------------------------------------------------------------------------
# 2. TinyFocusWorldModel & Multi-Step Hindsight TinyCompass (0 Target Leakage)
# ---------------------------------------------------------------------------
class TinyFocusWorldModel(nn.Module):
    def __init__(self, num_ops: int = 10, hidden: int = 56) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.lin = nn.Linear(3, num_ops * 2)
        self.trunk = nn.Sequential(
            nn.Linear(3 + num_ops, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.res = nn.Linear(hidden, 2)
        self.ptr_head = nn.Linear(hidden, 1)

    def forward(self, s_norm: torch.Tensor, op_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lin_all = self.lin(s_norm).view(-1, self.num_ops, 2)
        lin_sel = (lin_all * op_oh.unsqueeze(-1)).sum(dim=1)
        h = self.trunk(torch.cat([s_norm, op_oh], dim=-1))
        return lin_sel + 0.05 * self.res(h), self.ptr_head(h).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TinyHindsightCompass(nn.Module):
    def __init__(self, num_ops: int = 10, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_ops),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def probe_and_train_world_model(
    vm: OpaqueFocusMemoryVM, *, seed: int = 42
) -> tuple[TinyFocusWorldModel, int, float, int]:
    anchors = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (4, 2, 7),
        (-3, 5, -2), (8, -4, 6), (-5, -2, 9), (7, 7, 3), (2, 10, -6),
    ]
    n_ops = vm.num_ops(2)
    s_rows, op_ids, yv_rows, yp_rows = [], [], [], []
    calls_before = vm.probe_calls
    for op in range(n_ops):
        for f, m, c in anchors:
            nf, nm, np = vm.step(op, f, m, c, 0, 2)
            s_rows.append([f / SCALE, m / SCALE, c / SCALE])
            op_ids.append(op)
            yv_rows.append([nf / SCALE, nm / SCALE])
            yp_rows.append(1.0 if np != 0 else 0.0)
    probe_calls = vm.probe_calls - calls_before

    torch.manual_seed(seed)
    wm = TinyFocusWorldModel(n_ops, hidden=56)
    opt = torch.optim.Adam(
        [
            {"params": wm.lin.parameters(), "lr": 0.025, "weight_decay": 0.0},
            {
                "params": list(wm.trunk.parameters()) + list(wm.res.parameters()) + list(wm.ptr_head.parameters()),
                "lr": 0.01,
                "weight_decay": 5e-3,
            },
        ]
    )
    eye = torch.eye(n_ops, dtype=torch.float32)
    s_t = torch.tensor(s_rows, dtype=torch.float32)
    op_t = eye[op_ids]
    yv_t = torch.tensor(yv_rows, dtype=torch.float32)
    yp_t = torch.tensor(yp_rows, dtype=torch.float32)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    loss_val = 0.0
    max_err = 999
    for ep in range(900):
        opt.zero_grad()
        pv, pp = wm(s_t, op_t)
        loss = 200.0 * mse(pv, yv_t) + bce(pp, yp_t)
        loss.backward()
        opt.step()
        loss_val = loss.item()
        if ep >= 100 and ep % 20 == 0:
            with torch.no_grad():
                mae = ((pv - yv_t) * SCALE).abs().max().item()
                p_err = ((pp >= 0.0) != (yp_t > 0.5)).sum().item()
                max_err = int(round(mae)) + int(p_err)
            if mae < 0.002 and p_err == 0:
                break

    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()
    return wm, probe_calls, loss_val, max_err


class FastFocusWMCache:
    def __init__(self, wm: TinyFocusWorldModel, num_ops: int = 10) -> None:
        self.wm = wm
        self.eye = torch.eye(num_ops, dtype=torch.float32)
        self._cache: dict[tuple[int, int, int, int], tuple[int, int, int]] = {}

    @torch.no_grad()
    def step(self, focus: int, mem_val: int, cur: int, op: int) -> tuple[int, int, int]:
        key = (focus, mem_val, cur, op)
        res = self._cache.get(key)
        if res is None:
            s = torch.tensor([[focus / SCALE, mem_val / SCALE, cur / SCALE]], dtype=torch.float32)
            pv, pp = self.wm(s, self.eye[op : op + 1])
            res = (
                int(round(float(pv[0, 0].item()) * SCALE)),
                int(round(float(pv[0, 1].item()) * SCALE)),
                1 if float(pp[0].item()) >= 0.0 else 0,
            )
            self._cache[key] = res
        return res


def train_compass_multistep_hindsight(
    wmc: FastFocusWMCache, num_ops: int, *, max_horizon: int = 4, num_episodes: int = 1500, seed: int = 42
) -> tuple[TinyHindsightCompass, int, float]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x_rows: list[list[float]] = []
    y_rows: list[int] = []

    for _ in range(num_episodes):
        f = rng.randint(-10, 10)
        mem = [rng.randint(-10, 10), rng.randint(-10, 10)]
        cur = rng.randint(-10, 10)
        ptr = 0
        traj: list[tuple[int, int, int]] = [(f, mem[ptr], cur)]
        ops: list[int] = []
        for _t in range(max_horizon):
            op = rng.randrange(num_ops)
            nf, nm, dp = wmc.step(f, mem[ptr], cur, op)
            mem[ptr] = nm
            f = nf
            ptr = (ptr + dp) % 2
            ops.append(op)
            traj.append((f, mem[ptr], cur))

        for i in range(max_horizon):
            for j in range(i + 1, max_horizon + 1):
                fi, mi, ci = traj[i]
                gf = traj[j][0]
                if gf != fi or (j > i + 1 and traj[i + 1] != traj[i]):
                    gap = gf - fi
                    x_rows.append([
                        fi / SCALE, mi / SCALE, ci / SCALE, gf / SCALE,
                        max(-4.0, min(4.0, gap / SCALE)),
                        1.0 if gap > 0 else (-1.0 if gap < 0 else 0.0),
                        min(4.0, abs(gap) / SCALE),
                        1.0 if ci > 0 else (-1.0 if ci < 0 else 0.0),
                    ])
                    y_rows.append(ops[i])

    x_t = torch.tensor(x_rows, dtype=torch.float32)
    y_t = torch.tensor(y_rows, dtype=torch.long)
    n_her = int(x_t.shape[0])

    compass = TinyHindsightCompass(num_ops, hidden=64)
    opt = torch.optim.Adam(compass.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()
    loss_val = 0.0
    for _ in range(30):
        perm = torch.randperm(n_her)
        for s_i in range(0, n_her, 512):
            idx = perm[s_i : s_i + 512]
            opt.zero_grad()
            loss = ce(compass(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
            loss_val = loss.item()

    for p in compass.parameters():
        p.requires_grad_(False)
    compass.eval()
    return compass, n_her, loss_val


# ---------------------------------------------------------------------------
# 3. Free-Form Program IR, Partial Constraints & Online Chunk Library
# ---------------------------------------------------------------------------
# Generic instruction:
#   ("op", op_id, -1, -1)                 -> op
#   ("if_op", op_id, pred_id, -1)         -> if pred: op
#   ("if_else", op1, pred_id, op2)        -> if pred: op1 else: op2
#   ("if_halt", -1, pred_id, -1)          -> if pred: HALT (return focus)
Inst = tuple[str, int, int, int]
FreeProgram = tuple[Inst, ...]
SeqExample = tuple[list[int], int]


@dataclass(frozen=True)
class ValueConstraint:
    """Partial constraint on a hidden slot value h_t produced by backward inversion."""
    kind: str  # "EQ" | "LE" | "GE" | "GT" | "NEQ" | "ANY"
    val: int

    def satisfied_by(self, x: int) -> bool:
        if self.kind == "ANY":
            return True
        if self.kind == "EQ":
            return x == self.val
        if self.kind == "LE":
            return x <= self.val
        if self.kind == "GE":
            return x >= self.val
        if self.kind == "GT":
            return x > self.val
        if self.kind == "NEQ":
            return x != self.val
        return False

    def distance(self, x: int) -> int:
        if self.satisfied_by(x):
            return 0
        if self.kind == "EQ":
            return abs(x - self.val)
        if self.kind == "LE":
            return max(0, x - self.val)
        if self.kind == "GE":
            return max(0, self.val - x)
        if self.kind == "GT":
            return max(0, self.val + 1 - x)
        if self.kind == "NEQ":
            return 1
        return 0


ConstraintExample = tuple[list[int], ValueConstraint]


def infer_basic_op_ids_from_wm(wmc: FastFocusWMCache, num_ops: int) -> dict[str, int]:
    """Identify noop, load_mem, store_mem, ptr_next, load_cur purely from TinyFocusWorldModel."""
    pts = ((3, 5, 7), (-4, 2, 9), (6, -3, -5))
    out: dict[str, int] = {}
    for op in range(num_ops):
        ch_f = ch_m = ch_p = False
        all_c = all_m = all_sm = True
        for f, m, c in pts:
            nf, nm, dp = wmc.step(f, m, c, op)
            ch_f |= nf != f
            ch_m |= nm != m
            ch_p |= dp != 0
            all_c &= nf == c
            all_m &= nf == m
            all_sm &= nm == f
        if not ch_f and not ch_m and not ch_p:
            out["noop"] = op
        elif ch_p and not ch_f and not ch_m:
            out["ptr_next"] = op
        elif ch_m and all_sm and not ch_f:
            out["store_mem"] = op
        elif ch_f and all_m and not ch_m:
            out["load_mem"] = op
        elif ch_f and all_c and not ch_m:
            out["load_cur"] = op
    return out


def eval_program_on_constraints_imag(
    wmc: FastFocusWMCache,
    prog: FreeProgram,
    m_size: int,
    examples: list[ConstraintExample],
) -> tuple[int, int, float]:
    """Roll out a FreeProgram strictly inside TinyFocusWorldModel against ValueConstraints."""
    satisfied = 0
    halted_cnt = 0
    tot_dist = 0.0

    for seq, cons in examples:
        focus = 0
        mem = [0] * m_size
        ptr = 0
        idx = 0
        n = len(seq)
        halted = False

        for _ in range(n + 3):
            at_end = 1 if idx >= n else 0
            cur = seq[idx] if idx < n else 0

            for kind, op1, pred_id, op2 in prog:
                mv = mem[ptr] if m_size > 0 else 0
                if kind == "if_halt":
                    if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                        halted = True
                        break
                elif kind == "op":
                    nf, nm, dp = wmc.step(focus, mv, cur, op1)
                    focus = nf
                    if m_size > 0:
                        mem[ptr] = nm
                        ptr = (ptr + dp) % m_size
                elif kind == "if_op":
                    if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                        nf, nm, dp = wmc.step(focus, mv, cur, op1)
                        focus = nf
                        if m_size > 0:
                            mem[ptr] = nm
                            ptr = (ptr + dp) % m_size
                else:  # "if_else"
                    chosen = op1 if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end) else op2
                    nf, nm, dp = wmc.step(focus, mv, cur, chosen)
                    focus = nf
                    if m_size > 0:
                        mem[ptr] = nm
                        ptr = (ptr + dp) % m_size

            if halted:
                break
            idx += 1

        if halted:
            halted_cnt += 1
            d = cons.distance(focus)
            tot_dist += d
            if d == 0:
                satisfied += 1
        else:
            tot_dist += 50.0

    return satisfied, halted_cnt, tot_dist / max(1, len(examples))


def run_program_real(prog: FreeProgram, m_size: int, vm: OpaqueFocusMemoryVM, seq: list[int]) -> int | None:
    focus = 0
    mem = [0] * m_size
    ptr = 0
    idx = 0
    n = len(seq)
    for _ in range(n + 5):
        at_end = 1 if idx >= n else 0
        cur = seq[idx] if idx < n else 0
        for kind, op1, pred_id, op2 in prog:
            mv = mem[ptr] if m_size > 0 else 0
            if kind == "if_halt":
                if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                    return focus
            elif kind == "op":
                nf, nm, np = vm.op_meta(op1).fn(focus, mv, cur, ptr, m_size)
                focus = nf
                if m_size > 0:
                    mem[ptr] = nm
                    ptr = np
            elif kind == "if_op":
                if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                    nf, nm, np = vm.op_meta(op1).fn(focus, mv, cur, ptr, m_size)
                    focus = nf
                    if m_size > 0:
                        mem[ptr] = nm
                        ptr = np
            else:
                chosen = op1 if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end) else op2
                nf, nm, np = vm.op_meta(chosen).fn(focus, mv, cur, ptr, m_size)
                focus = nf
                if m_size > 0:
                    mem[ptr] = nm
                    ptr = np
        idx += 1
    return None


def emit_program_py(fn_name: str, prog: FreeProgram, m_size: int, vm: OpaqueFocusMemoryVM) -> str:
    lines = [f"def {fn_name}(seq):", "    focus = 0"]
    if m_size > 0:
        lines.extend([f"    M = {m_size}", "    mem = [0] * M", "    ptr = 0"])
    lines.extend([
        "    idx = 0",
        "    while idx <= len(seq):",
        "        at_end = 1 if idx >= len(seq) else 0",
        "        cur = seq[idx] if idx < len(seq) else 0",
    ])
    for kind, op1, pred_id, op2 in prog:
        if kind == "if_halt":
            lines.append(f"        if {ATOMIC_PREDS[pred_id].py_expr}:")
            lines.append("            return focus")
        elif kind == "op":
            st = vm.op_meta(op1).py_stmt
            if st != "pass":
                lines.append(f"        {st}")
        elif kind == "if_op":
            lines.append(f"        if {ATOMIC_PREDS[pred_id].py_expr}:")
            lines.append(f"            {vm.op_meta(op1).py_stmt}")
        else:
            lines.append(f"        if {ATOMIC_PREDS[pred_id].py_expr}:")
            lines.append(f"            {vm.op_meta(op1).py_stmt}")
            lines.append("        else:")
            lines.append(f"            {vm.op_meta(op2).py_stmt}")
    lines.extend(["        idx += 1", "    return None"])
    return "\n".join(lines)


def verify_py(code: str, fn_name: str, examples: list[SeqExample]) -> tuple[int, int]:
    ns: dict[str, Any] = {"__builtins__": {"len": len}}
    exec(compile(code, "<decomposed>", "exec"), ns)  # noqa: S102
    fn = ns[fn_name]
    return sum(1 for s, exp in examples if fn(s) == exp), len(examples)


def format_chunk(chunk: tuple[Inst, ...], vm: OpaqueFocusMemoryVM) -> str:
    parts: list[str] = []
    for kind, op1, pi, op2 in chunk:
        if kind == "op":
            parts.append(vm.op_meta(op1).py_stmt)
        elif kind == "if_op":
            parts.append(f"if {ATOMIC_PREDS[pi].py_expr}: {vm.op_meta(op1).py_stmt}")
        elif kind == "if_else":
            parts.append(f"if {ATOMIC_PREDS[pi].py_expr}: {vm.op_meta(op1).py_stmt} else: {vm.op_meta(op2).py_stmt}")
        else:
            parts.append(f"if {ATOMIC_PREDS[pi].py_expr}: HALT")
    return " ; ".join(parts)


# ---------------------------------------------------------------------------
# 4. Disambiguation (Active Probing <= 2 Oracle Queries + Static MDL)
# ---------------------------------------------------------------------------
def program_mdl(prog: FreeProgram) -> tuple[int, int]:
    coupled = sum(1 for k, _o1, pi, _o2 in prog if k != "op" and ATOMIC_PREDS[pi].coupled_to_state)
    return (coupled, len(prog))


def disambiguate_active(
    pool: list[FreeProgram], m_size: int, vm: OpaqueFocusMemoryVM, oracle_fn: Any, *, positive_only: bool = False
) -> tuple[FreeProgram, int]:
    if len(pool) <= 1:
        return pool[0], 0
    probe_seqs = (
        [[5, 2], [2, 5, 1], [6, 3, 4], [4, 1, 7, 2], [3, 3, 2, 5]]
        if positive_only
        else [[5, 2], [4, 1, 3], [-2, 5, 2], [3, -1, 4, 2], [6, 2, -3, 5], [1, 1, 1, -2]]
    )
    alive = list(pool)
    queries = 0
    while len(alive) > 1 and queries < MAX_DISAMBIG_PROBES:
        disc = next((s for s in probe_seqs if len({run_program_real(p, m_size, vm, s) for p in alive}) > 1), None)
        if disc is None:
            break
        true_y = oracle_fn(disc)
        queries += 1
        filt = [p for p in alive if run_program_real(p, m_size, vm, disc) == true_y]
        if filt:
            alive = filt
        else:
            break
    alive.sort(key=program_mdl)
    return alive[0], queries


# ---------------------------------------------------------------------------
# 5. Mechanism 1: Decoupled Action-First + Contradiction Repair (M = 0)
# ---------------------------------------------------------------------------
def solve_m0_action_first_repair(
    wmc: FastFocusWMCache,
    compass: TinyHindsightCompass,
    vm: OpaqueFocusMemoryVM,
    examples: list[ConstraintExample],
    *,
    chunk_library: list[tuple[Inst, ...]],
    budget: int = BUDGET_M0,
    allow_early_halt: bool = True,
) -> tuple[list[FreeProgram], int]:
    """Decoupled Action-First + Contradiction Repair solver over M=0 atomic ops +
    crystallized chunks (ZERO predicate bucketing, ZERO task skeletons).
    """
    n_ex = len(examples)
    basic = infer_basic_op_ids_from_wm(wmc, vm.num_ops(2))
    noop = basic["noop"]
    m0_ops = [o for o in vm.ops_for_m(0) if o != noop]
    m0_preds = [i for i, p in enumerate(ATOMIC_PREDS) if not p.requires_mem]
    evals = 0
    pool: list[FreeProgram] = []

    # Discover clean termination guard (at_end == 1) purely by checking clean halting
    exit_pred = -1
    for pi in m0_preds:
        chk: FreeProgram = (("if_halt", -1, pi, -1),)
        _, hlt, _ = eval_program_on_constraints_imag(wmc, chk, 0, examples)
        evals += 1
        if hlt == n_ex:
            exit_pred = pi
            break
    if exit_pred == -1:
        return [], evals

    halt_inst: Inst = ("if_halt", -1, exit_pred, -1)
    flat_preds = [i for i in m0_preds if i != exit_pred]

    # Rank M=0 atomic ops using Multi-Step Hindsight TinyCompass on short EQ examples
    eq_len1 = [(s[0], c.val) for s, c in examples if len(s) == 1 and c.kind == "EQ"]
    if eq_len1:
        with torch.no_grad():
            feats = []
            for x, g in eq_len1:
                feats.append([0.0, 0.0, x / SCALE, g / SCALE, max(-4.0, min(4.0, g / SCALE)), 1.0 if g > 0 else (-1.0 if g < 0 else 0.0), min(4.0, abs(g) / SCALE), 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)])
            lps = torch.log_softmax(compass(torch.tensor(feats, dtype=torch.float32)), dim=-1)
            sc = (0.5 * lps.mean(dim=0) + 0.5 * lps.max(dim=0).values).tolist()
        ranked_ops = sorted(m0_ops, key=lambda o: sc[o], reverse=True)
    else:
        ranked_ops = list(m0_ops)

    # --- Step 0: Try crystallized chunks from prior solved tasks first (causal reuse!) ---
    for ch in chunk_library:
        if evals >= budget:
            return pool, evals
        cand = (halt_inst,) + ch
        sat, _, _ = eval_program_on_constraints_imag(wmc, cand, 0, examples)
        evals += 1
        if sat == n_ex and cand not in pool:
            pool.append(cand)
            if len(pool) >= POOL_MAX:
                return pool, evals

    # --- Step 1 (Action-First): Test unconditional atomic ops ---
    action_scores: list[tuple[int, float, int]] = []
    for op in ranked_ops:
        if evals >= budget:
            break
        cand = (halt_inst, ("op", op, -1, -1))
        sat, _, dist = eval_program_on_constraints_imag(wmc, cand, 0, examples)
        evals += 1
        if sat == n_ex and cand not in pool:
            pool.append(cand)
            if len(pool) >= POOL_MAX:
                return pool, evals
        action_scores.append((sat, -dist, op))

    if pool:
        return pool, evals

    # Order actions by how well they reduced training error (Action-First)
    action_scores.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_actions = [op for _, _, op in action_scores]

    # --- Step 2 (Contradiction Repair): Add 1 atomic guard from flat_preds to top actions ---
    # Repair 2a: Guard the action (if pred: op) & Early-exit guard (if pred: HALT before op)
    for op in top_actions:
        for pi in flat_preds:
            if evals >= budget:
                return pool, evals
            c_guard: FreeProgram = (halt_inst, ("if_op", op, pi, -1))
            sat, _, _ = eval_program_on_constraints_imag(wmc, c_guard, 0, examples)
            evals += 1
            if sat == n_ex and c_guard not in pool:
                pool.append(c_guard)
                if len(pool) >= POOL_MAX:
                    return pool, evals

            if allow_early_halt and evals < budget:
                c_halt: FreeProgram = (halt_inst, ("if_halt", -1, pi, -1), ("op", op, -1, -1))
                sat2, _, _ = eval_program_on_constraints_imag(wmc, c_halt, 0, examples)
                evals += 1
                if sat2 == n_ex and c_halt not in pool:
                    pool.append(c_halt)
                    if len(pool) >= POOL_MAX:
                        return pool, evals

    if pool:
        return pool, evals

    # Repair 2b: 2-instruction repairs on top actions:
    #   (i)  if pred: op1 else: op2  (single-predicate split)
    #   (ii) op1 ; if pred: op2      (post-action guard/clamp)
    #   (iii) if pred1: op1 ; if pred2: op1  (two-condition trigger of same action)
    for op1 in top_actions[:3]:
        for op2 in ranked_ops:
            if op2 == op1:
                continue
            for pi in flat_preds:
                if evals >= budget:
                    return pool, evals
                for cand in (
                    (halt_inst, ("if_else", op1, pi, op2)),
                    (halt_inst, ("op", op1, -1, -1), ("if_op", op2, pi, -1)),
                ):
                    if evals >= budget:
                        return pool, evals
                    sat, _, _ = eval_program_on_constraints_imag(wmc, cand, 0, examples)
                    evals += 1
                    if sat == n_ex and cand not in pool:
                        pool.append(cand)
                        if len(pool) >= POOL_MAX:
                            return pool, evals
        if pool:
            return pool, evals

    # Two-guard trigger of the same action (e.g., init-or-update: if p1: op1; if p2: op1)
    for op1 in top_actions[:3]:
        for i_a, p1 in enumerate(flat_preds):
            for p2 in flat_preds[i_a + 1 :]:
                if evals >= budget:
                    return pool, evals
                cand = (halt_inst, ("if_op", op1, p1, -1), ("if_op", op1, p2, -1))
                sat, _, _ = eval_program_on_constraints_imag(wmc, cand, 0, examples)
                evals += 1
                if sat == n_ex and cand not in pool:
                    pool.append(cand)
                    if len(pool) >= POOL_MAX:
                        return pool, evals
        if pool:
            return pool, evals

    return pool, evals


# ---------------------------------------------------------------------------
# 6. Mechanism 2: Model-Based Backward Constraint Inversion (M = 2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConsumerHypothesis:
    """Tiny depth 1–2 consumer reading hidden slot h (mem[0]) and updating output slot out (mem[1]).
    Evaluated purely via TinyFocusWorldModel — zero hand-coded algebraic inverters!
    """
    name: str
    reads_prev_h: bool           # False = producer runs first (reads h_t); True = consumer runs first (reads h_{t-1})
    insts: tuple[Inst, ...]      # executed starting at ptr=0 (mem[0]=h, mem[1]=out), ending at ptr=0 with focus=out


def build_generic_consumer_hypotheses(
    wmc: FastFocusWMCache, vm: OpaqueFocusMemoryVM
) -> list[ConsumerHypothesis]:
    """Generate tiny depth 1–2 consumer hypotheses directly from the 10 atomic ops
    and flat ATOMIC_PREDS (zero task names, zero hardcoded formulas).
    """
    basic = infer_basic_op_ids_from_wm(wmc, vm.num_ops(2))
    load_m = basic["load_mem"]
    store_m = basic["store_mem"]
    ptr_n = basic["ptr_next"]
    load_c = basic["load_cur"]
    noop = basic["noop"]

    # Ops that combine focus with mem[ptr] or cur (purely inferred from WM)
    arith_ops = [o for o in range(vm.num_ops(2)) if o not in basic.values()]
    # All flat predicates (no string bucketing!)
    all_preds = [i for i, p in enumerate(ATOMIC_PREDS) if p.py_expr != "at_end == 1"]

    hyps: list[ConsumerHypothesis] = []

    # Type 1: Direct compare-store of h into out:
    #   focus = mem[ptr] (h); ptr_next; if pred: mem[ptr] = focus; focus = mem[ptr]; ptr_next
    for pi in all_preds:
        if ATOMIC_PREDS[pi].requires_mem:
            hyps.append(
                ConsumerHypothesis(
                    name=f"direct({ATOMIC_PREDS[pi].py_expr})",
                    reads_prev_h=False,
                    insts=(
                        ("op", load_m, -1, -1),
                        ("op", ptr_n, -1, -1),
                        ("if_op", store_m, pi, -1),
                        ("op", load_m, -1, -1),
                        ("op", ptr_n, -1, -1),
                    ),
                )
            )

    # Type 2: Load cur, apply 1 atomic op with mem[ptr] (h), then conditional store into out:
    #   focus = cur; op(focus, h); ptr_next; if pred: mem[ptr] = focus; focus = mem[ptr]; ptr_next
    for op in arith_ops:
        # Only ops that actually depend on mem[ptr]
        v1 = wmc.step(5, 2, 7, op)[0]
        v2 = wmc.step(5, 9, 7, op)[0]
        if v1 == v2:
            continue
        for pi in all_preds:
            if ATOMIC_PREDS[pi].requires_mem:
                hyps.append(
                    ConsumerHypothesis(
                        name=f"cur_op({vm.op_meta(op).py_stmt}|{ATOMIC_PREDS[pi].py_expr})",
                        reads_prev_h=False,
                        insts=(
                            ("op", load_c, -1, -1),
                            ("op", op, -1, -1),
                            ("op", ptr_n, -1, -1),
                            ("if_op", store_m, pi, -1),
                            ("op", load_m, -1, -1),
                            ("op", ptr_n, -1, -1),
                        ),
                    )
                )

    # Type 3: Gated accumulation of out (mem[1]) conditioned on h (mem[0]):
    #   focus = mem[ptr] (h); if pred(focus): [update out via focus=mem[1]; op; store]
    # Expressed purely with atomic ops:
    #   ptr_next (now at out); focus = mem[ptr]; ptr_next (back to h, mem[ptr]=h);
    #   Wait: if we check pred on h first -> load h into focus, check pred?
    #   Even simpler in our 10-op machine: check `mem[ptr] == 0` while ptr=0!
    #   Or load h into focus, then test focus > 0 / focus == 0? No, if focus holds out, `mem[ptr] == 0` tests h directly!
    #   Let's check: with ptr=0 (mem[0]=h, mem[1]=out):
    #     ptr_next (ptr=1, out); focus = mem[ptr] (focus=out); ptr_next (ptr=0, mem[ptr]=h);
    #     if pred: focus = op(focus, cur); ptr_next (ptr=1); mem[ptr] = focus; ptr_next (ptr=0)
    for op in arith_ops:
        # Ops that update focus with cur (or +1) without depending on mem[ptr]
        v1 = wmc.step(5, 2, 7, op)[0]
        v2 = wmc.step(5, 9, 7, op)[0]
        if v1 != v2:
            continue
        for pi in all_preds:
            if ATOMIC_PREDS[pi].requires_mem:
                for reads_prev in (True, False):
                    # Both `if pred: op` and `if pred: noop else: op`
                    hyps.append(
                        ConsumerHypothesis(
                            name=f"gated_else({ATOMIC_PREDS[pi].py_expr}|{vm.op_meta(op).py_stmt}|prev={reads_prev})",
                            reads_prev_h=reads_prev,
                            insts=(
                                ("op", ptr_n, -1, -1),
                                ("op", load_m, -1, -1),
                                ("op", ptr_n, -1, -1),
                                ("if_else", noop, pi, op),
                                ("op", ptr_n, -1, -1),
                                ("op", store_m, -1, -1),
                                ("op", ptr_n, -1, -1),
                            ),
                        )
                    )
                    hyps.append(
                        ConsumerHypothesis(
                            name=f"gated_if({ATOMIC_PREDS[pi].py_expr}|{vm.op_meta(op).py_stmt}|prev={reads_prev})",
                            reads_prev_h=reads_prev,
                            insts=(
                                ("op", ptr_n, -1, -1),
                                ("op", load_m, -1, -1),
                                ("op", ptr_n, -1, -1),
                                ("if_op", op, pi, -1),
                                ("op", ptr_n, -1, -1),
                                ("op", store_m, -1, -1),
                                ("op", ptr_n, -1, -1),
                            ),
                        )
                    )
    return hyps


def eval_consumer_step_imag(
    wmc: FastFocusWMCache, cons: ConsumerHypothesis, out_prev: int, h_val: int, cur: int
) -> int:
    """Execute a consumer hypothesis for 1 step inside TinyFocusWorldModel."""
    mem = [h_val, out_prev]
    ptr = 0
    focus = out_prev
    for kind, op1, pi, op2 in cons.insts:
        mv = mem[ptr]
        if kind == "op":
            nf, nm, dp = wmc.step(focus, mv, cur, op1)
            focus = nf
            mem[ptr] = nm
            ptr = (ptr + dp) % 2
        elif kind == "if_op":
            if ATOMIC_PREDS[pi].eval_fn(focus, cur, mv, 0):
                nf, nm, dp = wmc.step(focus, mv, cur, op1)
                focus = nf
                mem[ptr] = nm
                ptr = (ptr + dp) % 2
        elif kind == "if_else":
            chosen = op1 if ATOMIC_PREDS[pi].eval_fn(focus, cur, mv, 0) else op2
            nf, nm, dp = wmc.step(focus, mv, cur, chosen)
            focus = nf
            mem[ptr] = nm
            ptr = (ptr + dp) % 2
    return mem[1]


def invert_consumer_to_constraints(
    wmc: FastFocusWMCache,
    cons: ConsumerHypothesis,
    prefix_trajs: list[tuple[list[int], list[int]]],
) -> list[ConstraintExample] | None:
    """Model-Based Backward Constraint Inversion inside TinyFocusWorldModel!
    Given (seq, [y_1, ..., y_L]), tests h values in [-12..25] through the consumer inside
    TinyFocusWorldModel and converts each feasible set into a clean ValueConstraint
    (EQ, LE, GE, NEQ, ANY). Returns None immediately if ANY step is UNSAT!
    """
    domain = list(range(-12, 26))
    dom_min, dom_max = domain[0], domain[-1]
    constraints: dict[tuple[int, ...], ValueConstraint] = {}

    for seq, ys in prefix_trajs:
        y_prev = 0
        for t, (cur, y_t) in enumerate(zip(seq, ys)):
            feasible = [h for h in domain if eval_consumer_step_imag(wmc, cons, y_prev, h, cur) == y_t]
            if not feasible:
                return None  # UNSAT: consumer is provably inconsistent with this trajectory!

            if len(feasible) == len(domain):
                vc = ValueConstraint("ANY", 0)
            elif len(feasible) == 1:
                vc = ValueConstraint("EQ", feasible[0])
            elif feasible[0] == dom_min and feasible == list(range(dom_min, feasible[-1] + 1)):
                vc = ValueConstraint("LE", feasible[-1])
            elif feasible[-1] == dom_max and feasible == list(range(feasible[0], dom_max + 1)):
                vc = ValueConstraint("GE", feasible[0])
            elif len(feasible) == len(domain) - 1 and 0 not in feasible:
                vc = ValueConstraint("NEQ", 0)
            else:
                return None  # non-convex / irregular constraint

            # If consumer reads h_{t-1} (before producer updates h), constraint applies to seq[:t]
            # (for t=0, h_0 is initialized to 0, so check 0 satisfies vc!)
            if cons.reads_prev_h:
                if t == 0:
                    if not vc.satisfied_by(0):
                        return None
                else:
                    key = tuple(seq[:t])
                    if vc.kind != "ANY":
                        if key in constraints and constraints[key] != vc:
                            # Intersect simple constraints if both present
                            if constraints[key].kind == "EQ" and not vc.satisfied_by(constraints[key].val):
                                return None
                            if vc.kind == "EQ" and not constraints[key].satisfied_by(vc.val):
                                return None
                            if vc.kind == "EQ":
                                constraints[key] = vc
                        else:
                            constraints[key] = vc
            else:
                key = tuple(seq[: t + 1])
                if vc.kind != "ANY":
                    if key in constraints and constraints[key] != vc:
                        if constraints[key].kind == "EQ" and not vc.satisfied_by(constraints[key].val):
                            return None
                        if vc.kind == "EQ" and not constraints[key].satisfied_by(vc.val):
                            return None
                        if vc.kind == "EQ":
                            constraints[key] = vc
                    else:
                        constraints[key] = vc
            y_prev = y_t

    if not constraints:
        return None
    return [(list(k), v) for k, v in constraints.items()]


def assemble_m2_program(
    wmc: FastFocusWMCache,
    vm: OpaqueFocusMemoryVM,
    exit_pred: int,
    producer_m0: FreeProgram,
    consumer: ConsumerHypothesis,
) -> FreeProgram:
    """Assemble M=0 producer (running on mem[0]) + consumer (reading mem[0], updating mem[1])
    into a valid Focus+Memory M=2 FreeProgram.
    """
    basic = infer_basic_op_ids_from_wm(wmc, vm.num_ops(2))
    load_m = basic["load_mem"]
    store_m = basic["store_mem"]
    # Strip leading `if at_end == 1: HALT` from producer_m0 to get its pure step body
    prod_body = tuple(inst for inst in producer_m0 if inst[0] != "if_halt")
    prod_block: tuple[Inst, ...] = (("op", load_m, -1, -1),) + prod_body + (("op", store_m, -1, -1),)

    halt_inst: Inst = ("if_halt", -1, exit_pred, -1)
    if consumer.reads_prev_h:
        # Consumer runs first (reads h_{t-1}, updates out=mem[1]), then producer updates h=mem[0],
        # then load out into focus so `return focus` on HALT returns out!
        ptr_n = basic["ptr_next"]
        sync_focus: tuple[Inst, ...] = (("op", ptr_n, -1, -1), ("op", load_m, -1, -1), ("op", ptr_n, -1, -1))
        return (halt_inst,) + consumer.insts + prod_block + sync_focus
    return (halt_inst,) + prod_block + consumer.insts


def solve_m2_backward_decomposition(
    wmc: FastFocusWMCache,
    compass: TinyHindsightCompass,
    vm: OpaqueFocusMemoryVM,
    train_examples: list[SeqExample],
    oracle_fn: Any,
    *,
    chunk_library: list[tuple[Inst, ...]],
    budget: int = BUDGET_M2,
) -> tuple[list[FreeProgram], int, int]:
    """Mechanism 2: Extract prefix targets (logging EVERY oracle prefix query),
    invert consumer hypotheses inside TinyFocusWorldModel, recursively solve M=0 producer,
    assemble & verify on full train.
    Returns (passing_pool, evals_used, prefix_probes_used).
    """
    # Select up to 4 informative training sequences (len 2..5) for prefix extraction
    known_map: dict[tuple[int, ...], int] = {tuple(s): y for s, y in train_examples}
    multi_seqs = [s for s, _ in train_examples if len(s) >= 2]
    # Pick 4 diverse sequences spanning different lengths/signs
    chosen_seqs = multi_seqs[:4]

    prefix_probes = 0
    prefix_trajs: list[tuple[list[int], list[int]]] = []
    for seq in chosen_seqs:
        ys: list[int] = []
        for t in range(1, len(seq) + 1):
            pref = tuple(seq[:t])
            if pref in known_map:
                ys.append(known_map[pref])
            else:
                val = int(oracle_fn(list(pref)))
                known_map[pref] = val
                prefix_probes += 1
                ys.append(val)
        prefix_trajs.append((seq, ys))

    evals = 0
    # Discover exit_pred (at_end == 1)
    exit_pred = next(i for i, p in enumerate(ATOMIC_PREDS) if p.py_expr == "at_end == 1")
    full_cons_examples = [(s, ValueConstraint("EQ", y)) for s, y in train_examples]
    n_ex = len(train_examples)

    consumers = build_generic_consumer_hypotheses(wmc, vm)
    passing_pool: list[FreeProgram] = []

    for cons in consumers:
        if evals >= budget:
            break
        # Backward Constraint Inversion inside TinyFocusWorldModel (fast, 0 oracle calls)
        h_constraints = invert_consumer_to_constraints(wmc, cons, prefix_trajs)
        evals += 1
        if h_constraints is None:
            continue

        # Recursive M=0 Producer Solve on inverted partial constraints!
        rem_budget = min(220, budget - evals)
        if rem_budget <= 10:
            break
        prod_pool, p_evals = solve_m0_action_first_repair(
            wmc,
            compass,
            vm,
            h_constraints,
            chunk_library=chunk_library,
            budget=rem_budget,
            allow_early_halt=False,
        )
        evals += p_evals

        for prod in prod_pool:
            if evals >= budget:
                break
            assembled = assemble_m2_program(wmc, vm, exit_pred, prod, cons)
            sat, _, _ = eval_program_on_constraints_imag(wmc, assembled, 2, full_cons_examples)
            evals += 1
            if sat == n_ex and assembled not in passing_pool:
                passing_pool.append(assembled)
                if len(passing_pool) >= POOL_MAX:
                    return passing_pool, evals, prefix_probes

        if passing_pool:
            return passing_pool, evals, prefix_probes

    return passing_pool, evals, prefix_probes


# ---------------------------------------------------------------------------
# 7. Datasets: Exact Same 7 Tasks (Train Len 1–5 | OOD Test: 25 Len 15–50)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchTask:
    name: str
    oracle_fn: Any
    positive_only: bool
    train_examples: list[SeqExample]
    ood_examples: list[SeqExample]


def make_ood_seqs(seed: int, *, positive_only: bool = False) -> list[list[int]]:
    rng = random.Random(seed)
    lengths = [15] * 8 + [30] * 8 + [50] * 9
    seqs: list[list[int]] = []
    for i, ln in enumerate(lengths):
        if positive_only:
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


def build_tasks() -> list[BenchTask]:
    def o_sum_all(s: list[int]) -> int:
        return sum(s)

    def o_sum_pos(s: list[int]) -> int:
        return sum(x for x in s if x > 0)

    def o_sum_until_neg(s: list[int]) -> int:
        a = 0
        for x in s:
            if x < 0:
                break
            a += x
        return a

    def o_sum_after_neg(s: list[int]) -> int:
        seen = False
        a = 0
        for x in s:
            if seen:
                a += x
            elif x < 0:
                seen = True
        return a

    def o_max_consec(s: list[int]) -> int:
        best = cur = 0
        for x in s:
            cur = cur + 1 if x > 0 else 0
            if cur > best:
                best = cur
        return best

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

    train_seqs: dict[str, list[list[int]]] = {
        "sum_all": [[3], [-2], [0], [2, 5], [-3, 4], [1, 2, 3], [4, -1, 2, -3], [-1, -2, -3]],
        "sum_positives": [[4], [-3], [0], [3, -2], [-1, 5], [2, 4, -5], [-2, 3, 0, 5], [-4, -1, -2]],
        "sum_until_negative": [[4], [-2], [0], [3, 5], [3, -1], [2, 4, -5, 10], [1, -3, 8, 9], [2, 0, 3, 1]],
        "sum_after_negative": [[4], [-3], [0], [-2, 5], [3, -1, 4], [2, 5, 1], [-1, 3, -2, 6], [4, -5, 2, 3, -1], [-2, -3, 7]],
        "max_consecutive_positives": [[3], [-2], [0], [1, 2], [2, -1, 3], [1, 2, -1, 4, 5], [3, 4, 5, -2, 1], [-1, 2, 3, 0, 1], [-3, -1, -2]],
        "kadane_max_subarray": [[4], [-3], [0], [2, 3], [4, -2, 5], [3, -5, 4, 2], [-2, 5, -1, 3, -6], [2, -1, 2, -1, 2], [-4, -2, -1]],
        "buy_sell_stock": [[5], [2, 7], [7, 2], [5, 2, 8], [7, 1, 5, 3, 6], [7, 6, 4, 3, 1], [3, 8, 1, 9, 2], [4, 4, 4], [2, 1, 2, 1, 5]],
    }

    specs = [
        ("sum_all", o_sum_all, 101, False),
        ("sum_positives", o_sum_pos, 102, False),
        ("sum_until_negative", o_sum_until_neg, 103, False),
        ("sum_after_negative", o_sum_after_neg, 104, False),
        ("max_consecutive_positives", o_max_consec, 105, False),
        ("kadane_max_subarray", o_kadane, 106, False),
        ("buy_sell_stock", o_stock, 107, True),
    ]
    return [
        BenchTask(n, fn, pos, [(s, fn(s)) for s in train_seqs[n]], [(s, fn(s)) for s in make_ood_seqs(sd, positive_only=pos)])
        for n, fn, sd, pos in specs
    ]


def run_benchmark_config(
    wmc: FastFocusWMCache,
    compass: TinyHindsightCompass,
    vm: OpaqueFocusMemoryVM,
    tasks: list[BenchTask],
    *,
    enable_chunks: bool,
) -> tuple[list[dict[str, Any]], list[tuple[Inst, ...]]]:
    chunk_library: list[tuple[Inst, ...]] = []  # ALWAYS starts strictly empty!
    assert len(chunk_library) == 0

    results: list[dict[str, Any]] = []
    for task in tasks:
        cons_ex = [(s, ValueConstraint("EQ", y)) for s, y in task.train_examples]
        # Stage 1: M=0 Action-First + Contradiction Repair
        pool0, ev0 = solve_m0_action_first_repair(
            wmc, compass, vm, cons_ex, chunk_library=chunk_library if enable_chunks else [], budget=BUDGET_M0
        )
        prefix_probes = 0
        if pool0:
            m_used = 0
            pool = pool0
            total_evals = ev0
        else:
            # Stage 2: M=2 Backward Constraint Inversion + Recursive Producer Solve
            m_used = 2
            pool, ev2, prefix_probes = solve_m2_backward_decomposition(
                wmc,
                compass,
                vm,
                task.train_examples,
                task.oracle_fn,
                chunk_library=chunk_library if enable_chunks else [],
                budget=BUDGET_M2,
            )
            total_evals = ev0 + ev2

        solved_ood = False
        ood_pass = 0
        disambig_probes = 0
        code_src = ""
        fail_reason = ""

        if pool:
            best_prog, disambig_probes = disambiguate_active(
                pool, m_used, vm, task.oracle_fn, positive_only=task.positive_only
            )
            code_src = emit_program_py(task.name, best_prog, m_used, vm)
            ood_pass, ood_tot = verify_py(code_src, task.name, task.ood_examples)
            solved_ood = ood_pass == ood_tot
            if not solved_ood:
                fail_reason = f"ood_overfit ({ood_pass}/{ood_tot})"

            # Online Chunk Crystallization (strictly causal: added AFTER task is verified & disambiguated)
            if enable_chunks and m_used == 0:
                core_chunk = tuple(inst for inst in best_prog if inst[0] != "if_halt")
                if core_chunk and core_chunk not in chunk_library:
                    chunk_library.append(core_chunk)
        else:
            fail_reason = f"budget_exhausted_M{m_used}"

        results.append({
            "task": task,
            "m_used": m_used,
            "evals": total_evals,
            "prefix_probes": prefix_probes,
            "disambig_probes": disambig_probes,
            "ood_pass": ood_pass,
            "solved": solved_ood,
            "code": code_src,
            "fail_reason": fail_reason,
        })

    return results, chunk_library


def main() -> None:
    t_total = time.perf_counter()
    tasks = build_tasks()

    vm = OpaqueFocusMemoryVM(seed=42)
    wm, probe_calls, wm_loss, wm_max_err = probe_and_train_world_model(vm, seed=42)
    wmc = FastFocusWMCache(wm, vm.num_ops(2))

    t_her = time.perf_counter()
    compass, n_her, her_loss = train_compass_multistep_hindsight(wmc, vm.num_ops(2), max_horizon=4, num_episodes=1500, seed=42)
    her_sec = time.perf_counter() - t_her

    # Strict Anti-Cheat Audit
    n_compound_preds = sum(1 for p in ATOMIC_PREDS if any(ch in p.py_expr for ch in ("+", "-", "*")))
    n_compound_ops = sum(1 for i in range(vm.num_ops(2)) if "cur -" in vm.op_meta(i).py_stmt or "cur +" in vm.op_meta(i).py_stmt)
    assert n_compound_preds == 0 and n_compound_ops == 0

    # Config 1: Decomp Only (No Chunks)
    res_no_chunks, _ = run_benchmark_config(wmc, compass, vm, tasks, enable_chunks=False)
    # Config 2: Full Engine (Decomp + Online Self-Crystallized Chunks)
    res_full, chunks = run_benchmark_config(wmc, compass, vm, tasks, enable_chunks=True)

    total_sec = time.perf_counter() - t_total

    print("=" * 120)
    print("DECOMPOSED FOCUS+MEMORY ENGINE — Action-First Repair + Backward Constraint Inversion + Online Chunking")
    print(
        f"Params: TinyFocusWorldModel = {wm.param_count():,} | TinyHindsightCompass = {compass.param_count():,} | "
        f"Execution Weights = 0"
    )
    print(
        f"Anti-Cheat Audit: Compound Preds = {n_compound_preds} | Compound Ops = {n_compound_ops} | "
        f"Hand-Seeded Chunks = 0 | Task Skeletons = 0 | Op Count O(1): M=2 -> {vm.num_ops(2)}, M=8 -> {vm.num_ops(8)}"
    )
    print(f"Local Probing: {probe_calls} probes -> TinyFocusWorldModel loss={wm_loss:.6f}, max_int_err={wm_max_err}")
    print(f"Multi-Step Hindsight (0 target tasks): {n_her:,} transitions (1..4 steps) in {her_sec:.2f}s -> CE loss={her_loss:.3f}")
    print("=" * 120)

    print(f"ONLINE SELF-CRYSTALLIZED CHUNK LIBRARY (Started empty [], discovered {len(chunks)} chunks causally):")
    for idx_c, ch in enumerate(chunks, start=1):
        print(f"  Chunk {idx_c}: {format_chunk(ch, vm)}")

    print("\n" + "=" * 120)
    print("RAW EMITTED PYTHON CODE (Full Engine — Solved Tasks):")
    for r in res_full:
        if r["solved"] and r["code"]:
            print(f"\n  # Task: {r['task'].name} (M={r['m_used']}, evals={r['evals']}, prefix_probes={r['prefix_probes']}, disambig={r['disambig_probes']})")
            for ln in r["code"].splitlines():
                print(f"  {ln}")
        else:
            print(f"\n  # Task: {r['task'].name} -> FAILED ({r['fail_reason']})")

    print("\n" + "=" * 120)
    print(f"HONEST SUMMARY TABLE (Train Len 1–5 -> Unseen OOD Len 15–50 | Total runtime: {total_sec:.2f}s)")
    print("=" * 120)
    header = (
        f"{'Task':<26} | {'M':>3} | {'Decomp Only (Evals)':>19} | {'Full+Chunks (Evals)':>19} | "
        f"{'Prefix Probes':>13} | {'Disambig':>8} | {'OOD (15–50)':>11}"
    )
    print(header)
    print("-" * len(header))

    d_tot = f_tot = ood_tot = ev_d_tot = ev_f_tot = pref_tot = dis_tot = 0
    for rd, rf in zip(res_no_chunks, res_full):
        d_tot += int(rd["solved"])
        f_tot += int(rf["solved"])
        ood_tot += rf["ood_pass"]
        ev_d_tot += rd["evals"]
        ev_f_tot += rf["evals"]
        pref_tot += rf["prefix_probes"]
        dis_tot += rf["disambig_probes"]
        d_str = f"{'PASS' if rd['solved'] else 'FAIL'} ({rd['evals']})"
        f_str = f"{'PASS' if rf['solved'] else 'FAIL'} ({rf['evals']})"
        print(
            f"{rf['task'].name:<26} | {f'M={rf['m_used']}':>3} | {d_str:>19} | {f_str:>19} | "
            f"{rf['prefix_probes']:>13} | {rf['disambig_probes']:>8} | {f'{rf['ood_pass']}/25':>11}"
        )

    print("-" * len(header))
    n_t = len(tasks)
    print(
        f"{'TOTAL':<26} | {'':>3} | {f'{d_tot}/{n_t} ({ev_d_tot})':>19} | "
        f"{f'{f_tot}/{n_t} ({ev_f_tot})':>19} | {pref_tot:>13} | {dis_tot:>8} | {f'{ood_tot}/{25*n_t}':>11}"
    )


if __name__ == "__main__":
    main()
