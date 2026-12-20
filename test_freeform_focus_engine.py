"""Pure Free-Form O(1) Focus + Working-Memory Cursor Engine.

STRICT ANTI-CHEAT DESIGN:
  - ZERO task skeletons (no Family A/B/C, no slot0/slot1 phases, no hardcoded ptr round-trips).
  - ZERO predicate bucketing by string name (ONE flat uniform list of atomic predicates).
  - ZERO compound predicates or compound updates.
  - Free-form programs: a flat tuple of 1..L generic instructions chosen freely from:
      * ("op", op_id)           -> unconditional atomic op
      * ("if_op", pred_id, op)  -> conditional atomic op: if pred: op
      * ("if_halt", pred_id)    -> conditional exit: if pred: HALT (return focus)
  - Pure, domain-free Observational Equivalence Pruning (hashes full per-step
    (focus, mem, ptr, halted) execution trace across train examples).
  - Generic Multi-Step Hindsight TinyCompass (0 target tasks seen) + Active Disambiguation.
  - Honest PASS/FAIL reporting with exact failure depth diagnostics.

Pure Python + PyTorch (CPU-friendly, zero extra dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time
from typing import Any

import torch
import torch.nn as nn

SCALE = 32.0
BUDGET_M0 = 400
BUDGET_M2 = 4000
MAX_DEPTH_M0 = 4
MAX_DEPTH_M2 = 9
POOL_MAX = 4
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


# ONE flat uniform list of pure atomic predicates (zero string bucketing anywhere!)
ATOMIC_PREDS: tuple[AtomicPred, ...] = (
    AtomicPred("at_end == 1", False, False, lambda f, c, m, e: e == 1),
    AtomicPred("cur > focus", False, True, lambda f, c, m, e: e == 0 and c > f),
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
    """Multi-step hindsight compass: (focus, mem[ptr], cur, goal, gap, ...) -> op logits."""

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
    """Train TinyHindsightCompass strictly on self-generated 1..4-step trajectories
    inside TinyFocusWorldModel (0 target tasks seen).
    """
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
# 3. Free-Form Instruction Language (ZERO Templates!) & Trace Hashing
# ---------------------------------------------------------------------------
# Generic instruction:
#   ("op", op_id, -1)        -> unconditional op
#   ("if_op", op_id, pred)   -> if pred: op
#   ("if_halt", -1, pred)    -> if pred: HALT (return focus)
Inst = tuple[str, int, int]
FreeProgram = tuple[Inst, ...]
SeqExample = tuple[list[int], int]


def build_uniform_instruction_pool(vm: OpaqueFocusMemoryVM, m_size: int) -> list[Inst]:
    """ONE flat uniform pool of generic instructions for a given memory size M.
    ZERO task skeletons, ZERO predicate bucketing, ZERO hardcoded ptr round-trips.
    """
    avail_ops = vm.ops_for_m(m_size)
    avail_preds = [i for i, p in enumerate(ATOMIC_PREDS) if (m_size > 0 or not p.requires_mem)]
    insts: list[Inst] = []
    for pi in avail_preds:
        insts.append(("if_halt", -1, pi))
    for op in avail_ops:
        insts.append(("op", op, -1))
    for pi in avail_preds:
        for op in avail_ops:
            insts.append(("if_op", op, pi))
    return insts


@dataclass
class EvalOutcome:
    solved: int
    halted: int
    mean_gap: float
    trace_sig: tuple[Any, ...]
    end_states: list[tuple[int, int, int, int]]  # (focus, mem[ptr], cur, target) for Compass


def eval_freeform_program_imag(
    wmc: FastFocusWMCache,
    prog: FreeProgram,
    m_size: int,
    examples: list[SeqExample],
) -> EvalOutcome:
    """Execute a free-form tuple of instructions strictly inside TinyFocusWorldModel.

    Returns exact solves, halt count, mean gap, full per-step trace signature (for pure
    domain-free Observational Equivalence Pruning), and end states (for Compass scoring).
    """
    solved = 0
    halted_cnt = 0
    total_gap = 0.0
    trace_sig_parts: list[Any] = []
    end_states: list[tuple[int, int, int, int]] = []

    for seq, target in examples:
        focus = 0
        mem = [0] * m_size
        ptr = 0
        idx = 0
        n = len(seq)
        halted = False
        ex_steps: list[tuple[int, tuple[int, ...], int, bool]] = []

        # Run up to n + 1 iterations (each step runs all instructions in prog, then idx += 1)
        for _ in range(n + 2):
            at_end = 1 if idx >= n else 0
            cur = seq[idx] if idx < n else 0

            for kind, op_id, pred_id in prog:
                mv = mem[ptr] if m_size > 0 else 0
                if kind == "if_halt":
                    if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                        halted = True
                        break
                elif kind == "op":
                    nf, nm, dp = wmc.step(focus, mv, cur, op_id)
                    focus = nf
                    if m_size > 0:
                        mem[ptr] = nm
                        ptr = (ptr + dp) % m_size
                else:  # "if_op"
                    if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                        nf, nm, dp = wmc.step(focus, mv, cur, op_id)
                        focus = nf
                        if m_size > 0:
                            mem[ptr] = nm
                            ptr = (ptr + dp) % m_size

            ex_steps.append((focus, tuple(mem), ptr, halted))
            if halted:
                break
            idx += 1

        trace_sig_parts.append(tuple(ex_steps))
        last_cur = seq[-1] if seq else 0
        last_mv = mem[ptr] if m_size > 0 else 0
        end_states.append((focus, last_mv, last_cur, target))

        gap = abs(target - focus)
        if halted:
            halted_cnt += 1
            total_gap += gap
            if gap == 0:
                solved += 1
        else:
            total_gap += gap + 20.0

    return EvalOutcome(
        solved=solved,
        halted=halted_cnt,
        mean_gap=total_gap / max(1, len(examples)),
        trace_sig=tuple(trace_sig_parts),
        end_states=end_states,
    )


def run_freeform_real(prog: FreeProgram, m_size: int, vm: OpaqueFocusMemoryVM, seq: list[int]) -> int | None:
    focus = 0
    mem = [0] * m_size
    ptr = 0
    idx = 0
    n = len(seq)
    for _ in range(n + 5):
        at_end = 1 if idx >= n else 0
        cur = seq[idx] if idx < n else 0
        for kind, op_id, pred_id in prog:
            mv = mem[ptr] if m_size > 0 else 0
            if kind == "if_halt":
                if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                    return focus
            elif kind == "op":
                nf, nm, np = vm.op_meta(op_id).fn(focus, mv, cur, ptr, m_size)
                focus = nf
                if m_size > 0:
                    mem[ptr] = nm
                    ptr = np
            else:
                if ATOMIC_PREDS[pred_id].eval_fn(focus, cur, mv, at_end):
                    nf, nm, np = vm.op_meta(op_id).fn(focus, mv, cur, ptr, m_size)
                    focus = nf
                    if m_size > 0:
                        mem[ptr] = nm
                        ptr = np
        idx += 1
    return None


def emit_freeform_py(fn_name: str, prog: FreeProgram, m_size: int, vm: OpaqueFocusMemoryVM) -> str:
    lines = [f"def {fn_name}(seq):", "    focus = 0"]
    if m_size > 0:
        lines.extend([f"    M = {m_size}", "    mem = [0] * M", "    ptr = 0"])
    lines.extend([
        "    idx = 0",
        "    while idx <= len(seq):",
        "        at_end = 1 if idx >= len(seq) else 0",
        "        cur = seq[idx] if idx < len(seq) else 0",
    ])
    for kind, op_id, pred_id in prog:
        if kind == "if_halt":
            lines.append(f"        if {ATOMIC_PREDS[pred_id].py_expr}:")
            lines.append("            return focus")
        elif kind == "op":
            st = vm.op_meta(op_id).py_stmt
            if st != "pass":
                lines.append(f"        {st}")
        else:
            lines.append(f"        if {ATOMIC_PREDS[pred_id].py_expr}:")
            lines.append(f"            {vm.op_meta(op_id).py_stmt}")
    lines.extend(["        idx += 1", "    return None"])
    return "\n".join(lines)


def verify_py(code: str, fn_name: str, examples: list[SeqExample]) -> tuple[int, int]:
    ns: dict[str, Any] = {"__builtins__": {"len": len}}
    exec(compile(code, "<freeform>", "exec"), ns)  # noqa: S102
    fn = ns[fn_name]
    return sum(1 for s, exp in examples if fn(s) == exp), len(examples)


# ---------------------------------------------------------------------------
# 4. Disambiguation (Active Probing <= 2 Queries + Static MDL Tie-Break)
# ---------------------------------------------------------------------------
def freeform_mdl(prog: FreeProgram) -> tuple[int, int]:
    coupled = sum(1 for k, _op, pi in prog if k in ("if_op", "if_halt") and ATOMIC_PREDS[pi].coupled_to_state)
    return (coupled, len(prog))


def disambiguate_active(
    pool: list[FreeProgram], m_size: int, vm: OpaqueFocusMemoryVM, oracle_fn: Any, *, positive_only: bool = False
) -> tuple[FreeProgram, int]:
    if len(pool) <= 1:
        return pool[0], 0
    probe_seqs = (
        [[5, 2], [2, 5, 1], [6, 3, 4], [4, 1, 7, 2]]
        if positive_only
        else [[5, 2], [4, 1, 3], [-2, 5, 2], [3, -1, 4, 2], [6, 2, -3, 5]]
    )
    alive = list(pool)
    queries = 0
    while len(alive) > 1 and queries < MAX_DISAMBIG_PROBES:
        disc = next((s for s in probe_seqs if len({run_freeform_real(p, m_size, vm, s) for p in alive}) > 1), None)
        if disc is None:
            break
        true_y = oracle_fn(disc)
        queries += 1
        filt = [p for p in alive if run_freeform_real(p, m_size, vm, disc) == true_y]
        if filt:
            alive = filt
        else:
            break
    alive.sort(key=freeform_mdl)
    return alive[0], queries


# ---------------------------------------------------------------------------
# 5. Free-Form Search: Blind BFS vs. Compass-Guided Beam (with Obs-Equiv Pruning)
# ---------------------------------------------------------------------------
@dataclass
class FreeSearchResult:
    pool: list[FreeProgram]
    m_used: int
    evals: int
    pruned: int
    max_depth_reached: int
    status: str


def search_freeform_stage(
    wmc: FastFocusWMCache,
    compass: TinyHindsightCompass | None,
    vm: OpaqueFocusMemoryVM,
    examples: list[SeqExample],
    *,
    m_size: int,
    budget: int,
    max_depth: int,
    collect_pool: bool,
) -> FreeSearchResult:
    """Strictly template-free incremental search over FreeProgram = tuple[Inst, ...].

    - If compass is None: Blind Free-Form BFS with Observational Equivalence Pruning.
    - If compass is not None: Compass-Guided Free-Form Beam Search with Obs-Equiv Pruning.
    """
    n_ex = len(examples)
    inst_pool = build_uniform_instruction_pool(vm, m_size)
    pool_target = POOL_MAX if collect_pool else 1

    seen_traces: set[tuple[Any, ...]] = set()
    # Seed empty program trace so no-op instructions are immediately pruned by Obs-Equiv!
    empty_out = eval_freeform_program_imag(wmc, (), m_size, examples)
    seen_traces.add(empty_out.trace_sig)

    evals = 0
    pruned = 0
    passing: list[FreeProgram] = []
    max_depth_reached = 0

    if compass is None:
        # --- Blind Free-Form BFS ---
        q: deque[FreeProgram] = deque([()])
        while q and evals < budget:
            base = q.popleft()
            if len(base) >= max_depth:
                continue
            next_depth = len(base) + 1
            if next_depth > max_depth_reached:
                max_depth_reached = next_depth

            for inst in inst_pool:
                if evals >= budget:
                    break
                cand = base + (inst,)
                out = eval_freeform_program_imag(wmc, cand, m_size, examples)
                evals += 1
                if out.trace_sig in seen_traces:
                    pruned += 1
                    continue
                seen_traces.add(out.trace_sig)

                if out.solved == n_ex:
                    passing.append(cand)
                    if len(passing) >= pool_target:
                        return FreeSearchResult(passing, m_size, evals, pruned, next_depth, f"solved_M{m_size}_L{next_depth}")
                elif next_depth < max_depth:
                    q.append(cand)

        if passing:
            return FreeSearchResult(passing, m_size, evals, pruned, max_depth_reached, f"solved_M{m_size}_L{len(passing[0])}")
        return FreeSearchResult([], m_size, evals, pruned, max_depth_reached, f"budget_exhausted_at_depth_{max_depth_reached}")

    # --- Compass-Guided Free-Form Beam Search ---
    beam_width = 16 if m_size == 0 else 28
    top_k_expand = 18 if m_size == 0 else 24

    def score_instructions_with_compass(out: EvalOutcome) -> list[Inst]:
        """Score every instruction in the uniform pool using TinyHindsightCompass
        on the beam node's current (focus, mem[ptr], cur, target) gaps.
        """
        with torch.no_grad():
            feats = []
            for f, mv, c, g in out.end_states:
                gap = g - f
                feats.append([
                    f / SCALE, mv / SCALE, c / SCALE, g / SCALE,
                    max(-4.0, min(4.0, gap / SCALE)),
                    1.0 if gap > 0 else (-1.0 if gap < 0 else 0.0),
                    min(4.0, abs(gap) / SCALE),
                    1.0 if c > 0 else (-1.0 if c < 0 else 0.0),
                ])
            x_t = torch.tensor(feats, dtype=torch.float32)
            lps = torch.log_softmax(compass(x_t), dim=-1)  # [E, 10]
            op_sc = (0.5 * lps.mean(dim=0) + 0.5 * lps.max(dim=0).values).tolist()

        need_halt = out.halted < n_ex
        scored: list[tuple[float, Inst]] = []
        for inst in inst_pool:
            kind, op_id, _pi = inst
            if kind == "if_halt":
                # Generic halting bonus when program isn't halting yet; neutral once halting
                sc = 1.5 if need_halt else -0.8
            elif kind == "op":
                sc = op_sc[op_id] + 0.25
            else:  # "if_op"
                sc = op_sc[op_id]
            scored.append((sc, inst))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [inst for _, inst in scored[:top_k_expand]]

    # Beam entries: (priority_score, program, eval_outcome)
    beam: list[tuple[float, FreeProgram, EvalOutcome]] = [(0.0, (), empty_out)]

    for depth in range(1, max_depth + 1):
        if evals >= budget or not beam:
            break
        max_depth_reached = depth
        next_beam: list[tuple[float, FreeProgram, EvalOutcome]] = []

        for _bsc, base_prog, base_out in beam:
            cand_insts = score_instructions_with_compass(base_out)
            for inst in cand_insts:
                if evals >= budget:
                    break
                cand = base_prog + (inst,)
                out = eval_freeform_program_imag(wmc, cand, m_size, examples)
                evals += 1

                if out.trace_sig in seen_traces:
                    pruned += 1
                    continue
                seen_traces.add(out.trace_sig)

                if out.solved == n_ex:
                    passing.append(cand)
                    if len(passing) >= pool_target:
                        return FreeSearchResult(passing, m_size, evals, pruned, depth, f"solved_M{m_size}_L{depth}")
                    continue

                # Rank surviving partial programs purely by halting + solved + gap closeness
                prio = (
                    3.0 * (out.halted / float(n_ex))
                    + 2.5 * (out.solved / float(n_ex))
                    - (out.mean_gap / SCALE)
                )
                next_beam.append((prio, cand, out))
            if evals >= budget:
                break

        if passing:
            return FreeSearchResult(passing, m_size, evals, pruned, depth, f"solved_M{m_size}_L{depth}")

        next_beam.sort(key=lambda item: item[0], reverse=True)
        beam = next_beam[:beam_width]

    if passing:
        return FreeSearchResult(passing, m_size, evals, pruned, max_depth_reached, f"solved_M{m_size}_L{len(passing[0])}")
    return FreeSearchResult([], m_size, evals, pruned, max_depth_reached, f"budget_exhausted_at_depth_{max_depth_reached}")


def discover_freeform_demand_driven(
    wmc: FastFocusWMCache,
    compass: TinyHindsightCompass | None,
    vm: OpaqueFocusMemoryVM,
    examples: list[SeqExample],
    *,
    collect_pool: bool,
) -> FreeSearchResult:
    """Start at M = 0; recruit M = 2 ONLY if M = 0 finds no valid program within budget."""
    r0 = search_freeform_stage(
        wmc, compass, vm, examples, m_size=0, budget=BUDGET_M0, max_depth=MAX_DEPTH_M0, collect_pool=collect_pool
    )
    if r0.pool:
        return r0

    r2 = search_freeform_stage(
        wmc, compass, vm, examples, m_size=2, budget=BUDGET_M2, max_depth=MAX_DEPTH_M2, collect_pool=collect_pool
    )
    return FreeSearchResult(
        pool=r2.pool,
        m_used=2,
        evals=r0.evals + r2.evals,
        pruned=r0.pruned + r2.pruned,
        max_depth_reached=r2.max_depth_reached,
        status=r2.status,
    )


# ---------------------------------------------------------------------------
# 6. Datasets: 7 Tasks (including sum_after_negative canary!)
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


def main() -> None:
    t_total = time.perf_counter()
    tasks = build_tasks()

    vm = OpaqueFocusMemoryVM(seed=42)
    wm, probe_calls, wm_loss, wm_max_err = probe_and_train_world_model(vm, seed=42)
    wmc = FastFocusWMCache(wm, vm.num_ops(2))

    t_her = time.perf_counter()
    compass, n_her, her_loss = train_compass_multistep_hindsight(wmc, vm.num_ops(2), max_horizon=4, num_episodes=1500, seed=42)
    her_sec = time.perf_counter() - t_her

    pool_m0 = len(build_uniform_instruction_pool(vm, 0))
    pool_m2 = len(build_uniform_instruction_pool(vm, 2))

    print("=" * 120)
    print("PURE FREE-FORM FOCUS+MEMORY ENGINE — ZERO Templates, ZERO Predicate Bucketing, Obs-Equiv Pruning")
    print(
        f"Params: TinyFocusWorldModel = {wm.param_count():,} | TinyHindsightCompass = {compass.param_count():,} | "
        f"Execution Weights = 0"
    )
    print(
        f"Uniform Instruction Pool: M=0 has {pool_m0} generic insts | M=2 has {pool_m2} generic insts "
        f"(op count O(1): M=2 -> {vm.num_ops(2)}, M=8 -> {vm.num_ops(8)})"
    )
    print(f"Local Probing: {probe_calls} probes -> TinyFocusWorldModel loss={wm_loss:.6f}, max_int_err={wm_max_err}")
    print(f"Multi-Step Hindsight (0 target tasks): {n_her:,} transitions (1..4 steps) in {her_sec:.2f}s -> CE loss={her_loss:.3f}")
    print(f"Eval Budgets (identical for Blind BFS vs. Compass Beam): M=0:{BUDGET_M0}, M=2:{BUDGET_M2}")
    print("=" * 120)

    rows: list[tuple[BenchTask, FreeSearchResult, bool, bool, int, int, str]] = []

    for task in tasks:
        # 1) Blind Free-Form BFS
        b_res = discover_freeform_demand_driven(wmc, None, vm, task.train_examples, collect_pool=False)
        b_ok = False
        if b_res.pool:
            bp, bt = verify_py(emit_freeform_py(task.name, b_res.pool[0], b_res.m_used, vm), task.name, task.ood_examples)
            b_ok = bp == bt

        # 2) Compass-Guided Free-Form Beam + Active Disambiguation
        c_res = discover_freeform_demand_driven(wmc, compass, vm, task.train_examples, collect_pool=True)
        c_ok = False
        ood_p = 0
        d_probes = 0
        c_src = ""
        if c_res.pool:
            best_prog, d_probes = disambiguate_active(
                c_res.pool, c_res.m_used, vm, task.oracle_fn, positive_only=task.positive_only
            )
            c_src = emit_freeform_py(task.name, best_prog, c_res.m_used, vm)
            ood_p, ood_t = verify_py(c_src, task.name, task.ood_examples)
            c_ok = ood_p == ood_t

        rows.append((task, c_res, b_ok, c_ok, ood_p, d_probes, c_src))

    print("RAW EMITTED FREE-FORM PYTHON CODE (Solved Tasks ONLY):")
    for task, c_res, _b_ok, c_ok, _ood_p, _dp, c_src in rows:
        if c_ok and c_src:
            print(f"\n  # Task: {task.name} (M={c_res.m_used}, depth={c_res.max_depth_reached})")
            for ln in c_src.splitlines():
                print(f"  {ln}")

    total_sec = time.perf_counter() - t_total
    print("\n" + "=" * 120)
    print(f"HONEST SUMMARY TABLE (Pure Free-Form Focus+Memory | Train Len 1–5 -> OOD Len 15–50 | Runtime: {total_sec:.2f}s)")
    print("=" * 120)
    header = (
        f"{'Task':<26} | {'M':>3} | {'Blind':>6} | {'Compass Free-Form':>17} | "
        f"{'Evals':>6} | {'Pruned':>6} | {'Depth':>5} | {'OOD (15–50)':>11} | {'Status'}"
    )
    print(header)
    print("-" * len(header))

    b_tot = c_tot = ood_tot = ev_tot = pr_tot = 0
    for task, c_res, b_ok, c_ok, ood_p, d_p, _ in rows:
        b_tot += int(b_ok)
        c_tot += int(c_ok)
        ood_tot += ood_p
        ev_tot += c_res.evals
        pr_tot += c_res.pruned
        print(
            f"{task.name:<26} | {f'M={c_res.m_used}':>3} | "
            f"{'PASS' if b_ok else 'FAIL':>6} | "
            f"{'PASS' if c_ok else 'FAIL':>17} | "
            f"{c_res.evals:>6} | {c_res.pruned:>6} | {c_res.max_depth_reached:>5} | "
            f"{f'{ood_p}/25':>11} | {c_res.status}"
        )

    print("-" * len(header))
    n_t = len(tasks)
    print(
        f"{'TOTAL':<26} | {'':>3} | "
        f"{f'{b_tot}/{n_t}':>6} | "
        f"{f'{c_tot}/{n_t} ({100*c_tot/n_t:.0f}%)':>17} | "
        f"{ev_tot:>6} | {pr_tot:>6} | {'':>5} | {f'{ood_tot}/{25*n_t}':>11} |"
    )


if __name__ == "__main__":
    main()
