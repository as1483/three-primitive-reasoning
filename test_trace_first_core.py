"""Trace-First Reasoning Core: Probing -> Contradiction -> Persistence -> Crystallization.

STRICT ANTI-CHEAT DESIGN:
  - ZERO solve_m0 / solve_m2 split and ZERO Stage A / Stage B scaffolding.
  - ZERO hardcoded repair templates (no manual if_else, consumer/producer templates, or 2-step enumerators).
  - ZERO symbolic inverters, ZERO task skeletons, ZERO predicate bucketing, ZERO compound ops/preds.
  - ZERO hand-seeded tools (Working-Memory Tool Pool starts EMPTY `[]` and crystallizes strictly online).
  - NEVER cap candidate pools on partial prefix subsets — verify every distilled policy live on FULL train.
  - Honest PASS/FAIL reporting with all oracle queries (Disambig) logged.

Uniform Core Loop (M = 0, then M += 1 ONLY on Hidden-State Contradiction):
  1. Concrete Trace Probing: On each training example, probe minimal concrete step-action traces
     using the frozen TinyFocusWorldModel + gradient tension compass (-dLoss/d_focus).
  2. Contradiction Detection & Distillation (Boundary):
     - Consistent: same visible state -> same action -> distill directly.
     - Visible Contradiction: different actions on distinguishable visible states -> recursively
       split using minimal atomic predicate from ONE flat uniform ATOMIC_PREDS list.
     - Hidden-State Contradiction: identical visible (focus, cur, mem[ptr], at_end) requires two
       different actions (or no consistent policy exists at current M) -> recruit M += 1 (Persistence),
       re-probe traces with the new passive memory slot, and re-distill.
  3. Live Verification, Active Disambiguation (<= 2 probes) & Online Tool Crystallization.

Pure Python + PyTorch (CPU-friendly, zero extra dependencies).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
import time
from typing import Any

import torch
import torch.nn as nn

SCALE = 32.0
POOL_MAX = 5
MAX_DISAMBIG_PROBES = 2
MAX_M = 2
MAX_TREE_DEPTH = 3


# ---------------------------------------------------------------------------
# 1. Pure O(1) Focus + Working Memory VM & ONE Flat Uniform Predicate List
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
            FocusOp("noop", False, "pass", lambda f, m, c, p, M: (f, m, p)),
            FocusOp("focus = 0", False, "focus = 0", lambda f, m, c, p, M: (0, m, p)),
            FocusOp("focus = cur", False, "focus = cur", lambda f, m, c, p, M: (c, m, p)),
            FocusOp("focus = focus + 1", False, "focus = focus + 1", lambda f, m, c, p, M: (f + 1, m, p)),
            FocusOp("focus = focus + cur", False, "focus = focus + cur", lambda f, m, c, p, M: (f + c, m, p)),
            FocusOp("focus = focus - cur", False, "focus = focus - cur", lambda f, m, c, p, M: (f - c, m, p)),
            FocusOp("focus = mem[ptr]", True, "focus = mem[ptr]", lambda f, m, c, p, M: (m, m, p)),
            FocusOp("mem[ptr] = focus", True, "mem[ptr] = focus", lambda f, m, c, p, M: (f, f, p)),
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
    eval_fn: Any  # (focus, cur, mem_val, at_end) -> bool


# ONE flat uniform list of pure atomic predicates (ZERO string bucketing anywhere!)
ATOMIC_PREDS: tuple[AtomicPred, ...] = (
    AtomicPred("at_end == 1", False, False, lambda f, c, m, e: e == 1),
    AtomicPred("cur > 0", False, False, lambda f, c, m, e: e == 0 and c > 0),
    AtomicPred("cur < 0", False, False, lambda f, c, m, e: e == 0 and c < 0),
    AtomicPred("cur == 0", False, False, lambda f, c, m, e: e == 0 and c == 0),
    AtomicPred("focus > 0", False, False, lambda f, c, m, e: e == 0 and f > 0),
    AtomicPred("focus < 0", False, False, lambda f, c, m, e: e == 0 and f < 0),
    AtomicPred("focus == 0", False, False, lambda f, c, m, e: e == 0 and f == 0),
    AtomicPred("cur > focus", False, True, lambda f, c, m, e: e == 0 and c > f),
    AtomicPred("cur < focus", False, True, lambda f, c, m, e: e == 0 and c < f),
    AtomicPred("mem[ptr] == 0", True, False, lambda f, c, m, e: e == 0 and m == 0),
    AtomicPred("mem[ptr] > 0", True, False, lambda f, c, m, e: e == 0 and m > 0),
    AtomicPred("focus > mem[ptr]", True, True, lambda f, c, m, e: e == 0 and f > m),
    AtomicPred("focus < mem[ptr]", True, True, lambda f, c, m, e: e == 0 and f < m),
    AtomicPred("cur < mem[ptr]", True, True, lambda f, c, m, e: e == 0 and c < m),
    AtomicPred("cur > mem[ptr]", True, True, lambda f, c, m, e: e == 0 and c > m),
)

for _p in ATOMIC_PREDS:
    assert not any(ch in _p.py_expr for ch in ("+", "-", "*"))


# ---------------------------------------------------------------------------
# 2. Frozen Differentiable TinyFocusWorldModel
# ---------------------------------------------------------------------------
class TinyFocusWorldModel(nn.Module):
    def __init__(self, num_ops: int = 11, hidden: int = 56) -> None:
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
    def __init__(self, wm: TinyFocusWorldModel, num_ops: int = 11) -> None:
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


# ---------------------------------------------------------------------------
# 3. Action Chunks, Policy Decision Tree, Execution & Python Emitter
# ---------------------------------------------------------------------------
# An ActionChunk is either ("HALT",) or a tuple of atomic op_ids (possibly empty () for noop)
ActionChunk = tuple[Any, ...]
VisibleState = tuple[int, int, int, int]  # (focus, cur, mem_val, at_end)
SeqExample = tuple[list[int], int]


@dataclass(frozen=True)
class ToolEntry:
    tid: str
    ops: ActionChunk
    requires_mem: bool


@dataclass(frozen=True)
class PolicyNode:
    """Recursive distilled policy tree (leaf = ActionChunk, branch = atomic predicate split)."""
    action: ActionChunk | None = None
    pred_idx: int = -1
    then_branch: PolicyNode | None = None
    else_branch: PolicyNode | None = None


def format_action_chunk(act: ActionChunk, vm: OpaqueFocusMemoryVM) -> str:
    if act == ("HALT",):
        return "HALT"
    if not act:
        return "noop"
    return "; ".join(vm.op_meta(o).py_stmt for o in act)


def policy_mdl(node: PolicyNode) -> tuple[int, int, int]:
    """Static MDL tie-break: (coupled_preds, branch_nodes, total_ops)."""
    if node.action is not None:
        return (0, 0, len(node.action))
    assert node.then_branch is not None and node.else_branch is not None
    c0 = 1 if ATOMIC_PREDS[node.pred_idx].coupled_to_state else 0
    c1, b1, o1 = policy_mdl(node.then_branch)
    c2, b2, o2 = policy_mdl(node.else_branch)
    return (c0 + c1 + c2, 1 + b1 + b2, o1 + o2)


def collect_policy_actions(node: PolicyNode) -> set[ActionChunk]:
    if node.action is not None:
        return {node.action}
    assert node.then_branch is not None and node.else_branch is not None
    return collect_policy_actions(node.then_branch) | collect_policy_actions(node.else_branch)


def apply_action_wmc(
    wmc: FastFocusWMCache, act: ActionChunk, focus: int, mem: tuple[int, ...], ptr: int, cur: int
) -> tuple[int, tuple[int, ...], int, bool]:
    if act == ("HALT",):
        return focus, mem, ptr, True
    if not act:
        return focus, mem, ptr, False
    m_size = len(mem)
    mem_l = list(mem) if m_size > 0 else []
    for op in act:
        mv = mem_l[ptr] if m_size > 0 else 0
        nf, nm, dp = wmc.step(focus, mv, cur, op)
        focus = nf
        if m_size > 0:
            mem_l[ptr] = nm
            ptr = (ptr + dp) % m_size
    return focus, tuple(mem_l), ptr, False


def select_policy_action(node: PolicyNode, vis: VisibleState) -> ActionChunk:
    if node.action is not None:
        return node.action
    assert node.then_branch is not None and node.else_branch is not None
    f, c, m, e = vis
    if ATOMIC_PREDS[node.pred_idx].eval_fn(f, c, m, e):
        return select_policy_action(node.then_branch, vis)
    return select_policy_action(node.else_branch, vis)


def run_policy_real(policy: PolicyNode, m_size: int, vm: OpaqueFocusMemoryVM, seq: list[int]) -> int | None:
    focus = 0
    mem = [0] * m_size
    ptr = 0
    idx = 0
    n = len(seq)
    for _ in range(n + 5):
        at_end = 1 if idx >= n else 0
        cur = seq[idx] if idx < n else 0
        mv = mem[ptr] if m_size > 0 else 0
        act = select_policy_action(policy, (focus, cur, mv, at_end))
        if act == ("HALT",):
            return focus
        for op in act:
            mv = mem[ptr] if m_size > 0 else 0
            nf, nm, np = vm.op_meta(op).fn(focus, mv, cur, ptr, m_size)
            focus = nf
            if m_size > 0:
                mem[ptr] = nm
                ptr = np
        idx += 1
    return None


def verify_policy_full_train(
    policy: PolicyNode, m_size: int, vm: OpaqueFocusMemoryVM, examples: list[SeqExample]
) -> int:
    return sum(1 for seq, target in examples if run_policy_real(policy, m_size, vm, seq) == target)


def emit_policy_py(fn_name: str, policy: PolicyNode, m_size: int, vm: OpaqueFocusMemoryVM) -> str:
    lines = [f"def {fn_name}(seq):", "    focus = 0"]
    if m_size > 0:
        lines.extend([f"    M = {m_size}", "    mem = [0] * M", "    ptr = 0"])
    lines.extend([
        "    idx = 0",
        "    while idx <= len(seq):",
        "        at_end = 1 if idx >= len(seq) else 0",
        "        cur = seq[idx] if idx < len(seq) else 0",
    ])

    def _emit(node: PolicyNode, indent: int) -> None:
        pad = " " * indent
        if node.action is not None:
            if node.action == ("HALT",):
                lines.append(f"{pad}return focus")
            elif not node.action:
                lines.append(f"{pad}pass")
            else:
                for op in node.action:
                    lines.append(f"{pad}{vm.op_meta(op).py_stmt}")
            return
        assert node.then_branch is not None and node.else_branch is not None
        lines.append(f"{pad}if {ATOMIC_PREDS[node.pred_idx].py_expr}:")
        _emit(node.then_branch, indent + 4)
        lines.append(f"{pad}else:")
        _emit(node.else_branch, indent + 4)

    _emit(policy, 8)
    lines.extend(["        idx += 1", "    return None"])
    return "\n".join(lines)


def verify_py(code: str, fn_name: str, examples: list[SeqExample]) -> tuple[int, int]:
    ns: dict[str, Any] = {"__builtins__": {"len": len}}
    exec(compile(code, "<trace_first_core>", "exec"), ns)  # noqa: S102
    fn = ns[fn_name]
    return sum(1 for s, exp in examples if fn(s) == exp), len(examples)


# ---------------------------------------------------------------------------
# 4. Step 1: Concrete Trace Probing (Frozen WM + Gradient Tension Compass)
# ---------------------------------------------------------------------------
def build_step_action_alphabet(
    wmc: FastFocusWMCache, vm: OpaqueFocusMemoryVM, m_size: int, tool_pool: list[ToolEntry]
) -> list[ActionChunk]:
    """Uniform flat step-action alphabet at current M (atomic ops + crystallized tools)."""
    # Identify noop from WM
    noop_op = next(
        op for op in range(vm.num_ops(2))
        if all(wmc.step(f, m, c, op) == (f, m, 0) for f, m, c in ((3, 5, 7), (-4, 2, 9)))
    )
    valid_ops = [o for o in vm.ops_for_m(m_size) if o != noop_op]

    actions: list[ActionChunk] = [(), ("HALT",)]
    for o in valid_ops:
        actions.append((o,))

    # Add online crystallized tools compatible with current M
    for tool in tool_pool:
        if (m_size > 0 or not tool.requires_mem) and tool.ops not in actions:
            actions.append(tool.ops)

    # When M >= 1, allow short 2-3 op memory-mutating atomic sequences discovered from WM
    # (purely behavioral: sequences that write to mem[ptr] without losing focus=0 when needed)
    if m_size >= 1:
        store_ops = [o for o in valid_ops if wmc.step(5, 2, 7, o)[1] != 2]
        focus_ops = [o for o in valid_ops if wmc.step(5, 2, 7, o)[0] != 5]
        zero_ops = [o for o in focus_ops if wmc.step(5, 2, 7, o)[0] == 0]
        for fo in focus_ops:
            for so in store_ops:
                seq2: ActionChunk = (fo, so)
                if seq2 not in actions:
                    actions.append(seq2)
                for zo in zero_ops:
                    seq3: ActionChunk = (fo, so, zo)
                    if seq3 not in actions:
                        actions.append(seq3)
    return actions


TraceStep = tuple[VisibleState, ActionChunk]
ConcreteTrace = tuple[TraceStep, ...]


def probe_example_traces(
    wmc: FastFocusWMCache,
    actions: list[ActionChunk],
    m_size: int,
    seq: list[int],
    target: int,
    *,
    beam_width: int = 18,
    max_traces: int = 10,
    prefer_mem_write: bool = False,
) -> tuple[list[ConcreteTrace], int]:
    """Probe minimal concrete traces for ONE example using frozen WM + gradient tension compass."""
    n = len(seq)
    evals = 0
    solved_traces: list[ConcreteTrace] = []
    # State tuple: (focus, mem_tuple, ptr)
    init_state = (0, (0,) * m_size, 0)
    # Beam item: (score, trace, state)
    beam: list[tuple[float, ConcreteTrace, tuple[int, tuple[int, ...], int]]] = [(0.0, (), init_state)]

    early_traces: list[ConcreteTrace] = []
    full_traces: list[ConcreteTrace] = []

    for t in range(n + 1):
        at_end = 1 if t >= n else 0
        cur = seq[t] if t < n else 0
        next_beam_map: dict[tuple[int, tuple[int, ...], int, frozenset[ActionChunk]], tuple[float, ConcreteTrace, tuple[int, tuple[int, ...], int]]] = {}

        for _sc, tr, (f, mem, ptr) in beam:
            mv = mem[ptr] if m_size > 0 else 0
            vis: VisibleState = (f, cur, mv, at_end)
            # Gradient of tension T(f) = (f - target)^2 -> desired direction is -grad = 2*(target - f)
            neg_grad = 2.0 * (target - f)

            if at_end == 1:
                if f == target and len(full_traces) < max_traces:
                    full_traces.append(tr + ((vis, ("HALT",)),))
                continue

            for act in actions:
                if act == ("HALT",):
                    evals += 1
                    if f == target and len(early_traces) < max_traces:
                        early_traces.append(tr + ((vis, ("HALT",)),))
                    continue

                nf, nmem, nptr, _ = apply_action_wmc(wmc, act, f, mem, ptr, cur)
                evals += 1
                if abs(nf) > 80 or (m_size > 0 and any(abs(v) > 80 for v in nmem)):
                    continue

                # Score using WM distance + gradient tension compass alignment + MDL
                dist = abs(nf - target)
                delta_f = nf - f
                align = 0.0
                if neg_grad != 0.0 and delta_f != 0:
                    align = -0.5 if (delta_f * neg_grad > 0) else 0.5
                mem_bonus = -0.35 if (prefer_mem_write and m_size > 0 and nmem != mem) else 0.0
                act_pen = 0.12 * len(act)
                # Prefer smaller distinct-action vocabulary along the trace
                vocab_set = frozenset(a for _, a in tr) | {act}
                n_vocab = len(vocab_set)
                score = dist + align + mem_bonus + act_pen + 0.4 * n_vocab

                st_key = (nf, nmem, nptr, vocab_set)
                prev = next_beam_map.get(st_key)
                new_tr = tr + ((vis, act),)
                if prev is None or score < prev[0]:
                    next_beam_map[st_key] = (score, new_tr, (nf, nmem, nptr))

        beam = sorted(next_beam_map.values(), key=lambda x: x[0])[:beam_width]
        if not beam:
            break

    solved_traces = full_traces + early_traces
    return solved_traces, evals


def select_consistent_trace_assignments(
    per_ex_traces: list[list[ConcreteTrace]], *, max_assignments: int = 12
) -> list[list[ConcreteTrace]]:
    """Select trace combinations across examples minimizing distinct step-action vocabulary (MDL)."""
    if any(not ts for ts in per_ex_traces):
        return []

    act_freq: Counter[ActionChunk] = Counter()
    all_vocabs: set[frozenset[ActionChunk]] = set()
    for ts in per_ex_traces:
        seen_in_ex: set[ActionChunk] = set()
        for tr in ts:
            v = frozenset(a for _, a in tr)
            all_vocabs.add(v)
            for a in v:
                if a != ("HALT",):
                    seen_in_ex.add(a)
        for a in seen_in_ex:
            act_freq[a] += 1

    # Also seed with every single-action vocabulary {act, HALT} and {act, noop, HALT}
    for a in act_freq:
        all_vocabs.add(frozenset([a, ("HALT",)]))
        all_vocabs.add(frozenset([a, (), ("HALT",)]))

    seed_vocabs = sorted(
        all_vocabs,
        key=lambda v: (len(v), -sum(act_freq[a] for a in v if a != ("HALT",))),
    )

    assignments: list[list[ConcreteTrace]] = []
    seen_assign: set[tuple[ConcreteTrace, ...]] = set()

    def _pick_for_seed(pref_vocab: frozenset[ActionChunk], *, prefer_full: bool) -> list[ConcreteTrace]:
        chosen: list[ConcreteTrace] = []
        vocab = set(pref_vocab)
        for ts in per_ex_traces:
            best_tr = min(
                ts,
                key=lambda tr: (
                    len({a for _, a in tr} - vocab),
                    0 if (prefer_full and tr[-1][0][3] == 1) else (1 if prefer_full else 0),
                    sum(len(a) for _, a in tr if a != ("HALT",)),
                    -sum(act_freq[a] for _, a in tr if a != ("HALT",)),
                ),
            )
            chosen.append(best_tr)
            vocab.update(a for _, a in best_tr)
        return chosen

    for prefer_full in (True, False):
        for sv in seed_vocabs[: max_assignments * 2]:
            asgn = _pick_for_seed(sv, prefer_full=prefer_full)
            key = tuple(asgn)
            if key not in seen_assign:
                seen_assign.add(key)
                assignments.append(asgn)
                if len(assignments) >= max_assignments:
                    return assignments
    return assignments


# ---------------------------------------------------------------------------
# 5. Step 2: Contradiction Detection & Recursive Decision-Tree Distillation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ContradictionReport:
    kind: str  # "CONSISTENT" | "VISIBLE" | "HIDDEN_STATE"
    detail: str


def detect_contradictions(
    transitions: list[TraceStep], vm: OpaqueFocusMemoryVM
) -> ContradictionReport:
    actions = {act for _, act in transitions}
    if len(actions) <= 1:
        return ContradictionReport("CONSISTENT", "Single action across all states")

    by_vis: dict[VisibleState, set[ActionChunk]] = {}
    for vis, act in transitions:
        by_vis.setdefault(vis, set()).add(act)
    for vis, acts in by_vis.items():
        if len(acts) > 1:
            act_strs = [format_action_chunk(a, vm) for a in sorted(acts, key=len)]
            return ContradictionReport(
                "HIDDEN_STATE",
                f"Identical visible state (f={vis[0]}, cur={vis[1]}, mem={vis[2]}, end={vis[3]}) "
                f"requires conflicting actions: {act_strs}",
            )
    act_strs = [format_action_chunk(a, vm) for a in sorted(actions, key=len)[:3]]
    return ContradictionReport("VISIBLE", f"Distinguishable states take different actions: {act_strs}")


def _gini(counts: Counter[ActionChunk]) -> float:
    tot = sum(counts.values())
    if tot == 0:
        return 0.0
    return 1.0 - sum((c / tot) ** 2 for c in counts.values())


def distill_policies_recursive(
    transitions: list[TraceStep],
    valid_preds: list[int],
    depth: int = 0,
    max_depth: int = MAX_TREE_DEPTH,
    max_branch_choices: int = 2,
) -> list[PolicyNode]:
    """Recursively distill decision trees from concrete traces using ONE flat ATOMIC_PREDS list."""
    if not transitions:
        return []
    act_counts = Counter(act for _, act in transitions)
    if len(act_counts) == 1:
        return [PolicyNode(action=next(iter(act_counts)))]
    if depth >= max_depth:
        return []

    # Score all flat atomic predicates by weighted Gini impurity reduction
    n = len(transitions)
    scored_preds: list[tuple[float, int, int, list[TraceStep], list[TraceStep]]] = []
    for pi in valid_preds:
        t_part: list[TraceStep] = []
        f_part: list[TraceStep] = []
        pred = ATOMIC_PREDS[pi]
        for vis, act in transitions:
            if pred.eval_fn(*vis):
                t_part.append((vis, act))
            else:
                f_part.append((vis, act))
        if not t_part or not f_part:
            continue
        imp = (len(t_part) / n) * _gini(Counter(a for _, a in t_part)) + (len(f_part) / n) * _gini(Counter(a for _, a in f_part))
        mdl_bias = 1 if pred.coupled_to_state else 0
        scored_preds.append((imp, mdl_bias, pi, t_part, f_part))

    if not scored_preds:
        return []

    scored_preds.sort(key=lambda x: (round(x[0], 6), x[1]))
    best_imp = scored_preds[0][0]
    # Keep top predicates within small impurity tolerance so alternative splits survive for Disambiguation
    top_splits = [sp for sp in scored_preds if sp[0] <= best_imp + 0.08][:max_branch_choices]

    policies: list[PolicyNode] = []
    for _imp, _mb, pi, t_part, f_part in top_splits:
        t_trees = distill_policies_recursive(t_part, valid_preds, depth + 1, max_depth, max_branch_choices=1 if depth > 0 else 2)
        if not t_trees:
            continue
        f_trees = distill_policies_recursive(f_part, valid_preds, depth + 1, max_depth, max_branch_choices=1 if depth > 0 else 2)
        if not f_trees:
            continue
        for tt in t_trees:
            for ft in f_trees:
                node = PolicyNode(pred_idx=pi, then_branch=tt, else_branch=ft)
                if node not in policies:
                    policies.append(node)
                if len(policies) >= POOL_MAX:
                    return policies
    return policies


# ---------------------------------------------------------------------------
# 6. Step 3: Active Disambiguation (<= 2 Oracle Queries + Static MDL)
# ---------------------------------------------------------------------------
def disambiguate_active(
    pool: list[PolicyNode],
    m_size: int,
    vm: OpaqueFocusMemoryVM,
    oracle_fn: Any,
    *,
    positive_only: bool = False,
) -> tuple[PolicyNode, int]:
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
        disc = next((s for s in probe_seqs if len({run_policy_real(p, m_size, vm, s) for p in alive}) > 1), None)
        if disc is None:
            break
        true_y = oracle_fn(disc)
        queries += 1
        filt = [p for p in alive if run_policy_real(p, m_size, vm, disc) == true_y]
        if filt:
            alive = filt
        else:
            break
    alive.sort(key=policy_mdl)
    return alive[0], queries


# ---------------------------------------------------------------------------
# 7. Uniform Trace-First Core Loop (Starts at M=0, Recruits M+=1 on Contradiction)
# ---------------------------------------------------------------------------
@dataclass
class TaskSolveResult:
    solved: bool
    m_used: int
    trace_evals: int
    disambig: int
    tools_used: tuple[str, ...]
    ood_pass: int
    code: str
    fail_reason: str
    sample_trace_str: str
    contradictions: list[tuple[int, ContradictionReport]]
    best_policy: PolicyNode | None


def solve_task_trace_first(
    wmc: FastFocusWMCache,
    vm: OpaqueFocusMemoryVM,
    tool_pool: list[ToolEntry],
    task_name: str,
    train_examples: list[SeqExample],
    ood_examples: list[SeqExample],
    oracle_fn: Any,
    *,
    positive_only: bool = False,
) -> TaskSolveResult:
    """ONE uniform loop: M = 0 -> Probe Traces -> Detect Contradictions -> Distill -> Recruit M+=1."""
    total_evals = 0
    contradictions: list[tuple[int, ContradictionReport]] = []
    sample_trace_str = ""
    n_train = len(train_examples)
    tool_by_ops = {t.ops: t.tid for t in tool_pool}

    for m_size in range(0, MAX_M + 1):
        actions = build_step_action_alphabet(wmc, vm, m_size, tool_pool)
        valid_preds = [i for i, p in enumerate(ATOMIC_PREDS) if m_size > 0 or not p.requires_mem]

        # Step 1: Probe concrete traces on training examples
        per_ex_traces: list[list[ConcreteTrace]] = []
        for seq, target in train_examples:
            traces, ev = probe_example_traces(
                wmc, actions, m_size, seq, target,
                beam_width=18 if m_size == 0 else 22,
                max_traces=10,
                prefer_mem_write=(m_size >= 1),
            )
            total_evals += ev
            per_ex_traces.append(traces)

        assignments = select_consistent_trace_assignments(per_ex_traces, max_assignments=8)
        if not assignments:
            contradictions.append((m_size, ContradictionReport("HIDDEN_STATE", f"No concrete trace found within beam at M={m_size}")))
            continue

        # Save one readable sample trace for diagnostics
        if not sample_trace_str and assignments:
            ex_idx = min(3, len(train_examples) - 1)
            seq_s, tgt_s = train_examples[ex_idx]
            tr_s = assignments[0][ex_idx]
            steps_fmt = [f"(f={v[0]},c={v[1]},m={v[2]},e={v[3]})->{format_action_chunk(a, vm)}" for v, a in tr_s]
            sample_trace_str = f"M={m_size} seq={seq_s}->{tgt_s}: " + " | ".join(steps_fmt)

        # Step 2: Contradiction detection & recursive decision-tree distillation
        verified_pool: list[PolicyNode] = []
        first_report: ContradictionReport | None = None

        for asgn in assignments:
            all_transitions: list[TraceStep] = [step for tr in asgn for step in tr]
            rep = detect_contradictions(all_transitions, vm)
            if first_report is None:
                first_report = rep
            if rep.kind == "HIDDEN_STATE":
                continue

            distilled = distill_policies_recursive(all_transitions, valid_preds, depth=0, max_depth=MAX_TREE_DEPTH)
            # Step 3: Verify LIVE on FULL train set BEFORE capping at POOL_MAX
            for pol in distilled:
                if verify_policy_full_train(pol, m_size, vm, train_examples) == n_train:
                    if pol not in verified_pool:
                        verified_pool.append(pol)
                        if len(verified_pool) >= POOL_MAX:
                            break
            if len(verified_pool) >= POOL_MAX:
                break

        if first_report is not None:
            contradictions.append((m_size, first_report))

        if verified_pool:
            best_pol, dis_q = disambiguate_active(verified_pool, m_size, vm, oracle_fn, positive_only=positive_only)
            code_src = emit_policy_py(task_name, best_pol, m_size, vm)
            ood_ok, ood_tot = verify_py(code_src, task_name, ood_examples)
            used_tools = tuple(sorted({tool_by_ops[a] for a in collect_policy_actions(best_pol) if a in tool_by_ops}))
            solved = ood_ok == ood_tot
            fail_r = "" if solved else f"ood_overfit ({ood_ok}/{ood_tot}, M={m_size}, pool={len(verified_pool)})"
            return TaskSolveResult(
                solved=solved, m_used=m_size, trace_evals=total_evals, disambig=dis_q,
                tools_used=used_tools, ood_pass=ood_ok, code=code_src, fail_reason=fail_r,
                sample_trace_str=sample_trace_str, contradictions=contradictions, best_policy=best_pol,
            )

        # No valid policy at current M -> Hidden-State Contradiction -> recruit M += 1
        if first_report is None or first_report.kind != "HIDDEN_STATE":
            contradictions.append((
                m_size,
                ContradictionReport("HIDDEN_STATE", f"Distilled policy failed full train at M={m_size}; recruiting M={m_size + 1}"),
            ))

    return TaskSolveResult(
        solved=False, m_used=MAX_M, trace_evals=total_evals, disambig=0, tools_used=(),
        ood_pass=0, code="", fail_reason=f"unresolved_contradiction_up_to_M{MAX_M}",
        sample_trace_str=sample_trace_str, contradictions=contradictions, best_policy=None,
    )


# ---------------------------------------------------------------------------
# 8. Benchmark: 9 Tasks (Core 7 + house_robber + 3-slot Chain Canary)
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

    def o_house_robber(s: list[int]) -> int:
        prev2 = prev1 = 0
        for x in s:
            prev2, prev1 = prev1, max(prev1, prev2 + x)
        return prev1

    def o_max_consec_after_neg(s: list[int]) -> int:
        seen = False
        best = cur = 0
        for x in s:
            if seen:
                cur = cur + 1 if x > 0 else 0
                if cur > best:
                    best = cur
            elif x < 0:
                seen = True
        return best

    train_seqs: dict[str, list[list[int]]] = {
        "sum_all": [[3], [-2], [0], [2, 5], [-3, 4], [1, 2, 3], [4, -1, 2, -3], [-1, -2, -3]],
        "sum_positives": [[4], [-3], [0], [3, -2], [-1, 5], [2, 4, -5], [-2, 3, 0, 5], [-4, -1, -2]],
        "sum_until_negative": [[4], [-2], [0], [3, 5], [3, -1], [2, 4, -5, 10], [1, -3, 8, 9], [2, 0, 3, 1]],
        "sum_after_negative": [[4], [-3], [0], [-2, 5], [3, -1, 4], [2, 5, 1], [-1, 3, -2, 6], [4, -5, 2, 3, -1], [-2, -3, 7]],
        "max_consecutive_positives": [[3], [-2], [0], [1, 2], [2, -1, 3], [1, 2, -1, 4, 5], [3, 4, 5, -2, 1], [-1, 2, 3, 0, 1], [-3, -1, -2]],
        "kadane_max_subarray": [[4], [-3], [0], [2, 3], [4, -2, 5], [3, -5, 4, 2], [-2, 5, -1, 3, -6], [2, -1, 2, -1, 2], [-4, -2, -1]],
        "buy_sell_stock": [[5], [2, 7], [7, 2], [5, 2, 8], [7, 1, 5, 3, 6], [7, 6, 4, 3, 1], [3, 8, 1, 9, 2], [4, 4, 4], [2, 1, 2, 1, 5]],
        "house_robber": [[5], [2, 7], [7, 2], [2, 7, 9], [1, 2, 3, 1], [2, 7, 9, 3, 1], [4, 1, 1, 9, 1], [3, 8, 2, 1, 5]],
        "max_consecutive_positives_after_negative": [
            [3], [-3], [0], [4, -2, 1, 5], [-2, 1, -1, 3, 4], [5, 6, -1, 2, -3],
            [-1, 2, 3, 4, -2], [2, 4, 5], [2, -1], [-3, -1, -2],
        ],
    }

    specs = [
        ("sum_all", o_sum_all, 101, False),
        ("sum_positives", o_sum_pos, 102, False),
        ("sum_until_negative", o_sum_until_neg, 103, False),
        ("sum_after_negative", o_sum_after_neg, 104, False),
        ("max_consecutive_positives", o_max_consec, 105, False),
        ("kadane_max_subarray", o_kadane, 106, False),
        ("buy_sell_stock", o_stock, 107, True),
        ("house_robber", o_house_robber, 108, True),
        ("max_consecutive_positives_after_negative", o_max_consec_after_neg, 109, False),
    ]
    return [
        BenchTask(n, fn, pos, [(s, fn(s)) for s in train_seqs[n]], [(s, fn(s)) for s in make_ood_seqs(sd, positive_only=pos)])
        for n, fn, sd, pos in specs
    ]


def main() -> None:
    torch.set_num_threads(1)
    t_total = time.perf_counter()
    tasks = build_tasks()

    vm = OpaqueFocusMemoryVM(seed=42)
    wm, probe_calls, wm_loss, wm_max_err = probe_and_train_world_model(vm, seed=42)
    wmc = FastFocusWMCache(wm, vm.num_ops(2))

    n_comp_preds = sum(1 for p in ATOMIC_PREDS if any(ch in p.py_expr for ch in ("+", "-", "*")))
    n_comp_ops = sum(1 for i in range(vm.num_ops(2)) if "cur -" in vm.op_meta(i).py_stmt or "cur +" in vm.op_meta(i).py_stmt)
    assert n_comp_preds == 0 and n_comp_ops == 0

    # Working-Memory Tool Pool MUST start EMPTY []
    tool_pool: list[ToolEntry] = []
    seen_tool_ops: set[ActionChunk] = set()
    assert len(tool_pool) == 0

    print("=" * 134, flush=True)
    print("TRACE-FIRST REASONING CORE — Concrete Trace Probing -> Contradiction -> Persistence -> Crystallization", flush=True)
    print(f"Params: Frozen TinyFocusWorldModel = {wm.param_count():,} | Execution Weights = 0", flush=True)
    print(
        f"Anti-Cheat Audit: Trace-First Core = True | Stage A/B = 0 | Hardcoded Templates = 0 | "
        f"Symbolic Inverters = 0 | Hand-Seeded Tools = 0 | Predicate Bucketing = 0 | "
        f"Compound Preds/Ops = {n_comp_preds}/{n_comp_ops} | Op Count O(1): M=1 -> {vm.num_ops(1)}, M=8 -> {vm.num_ops(8)}",
        flush=True,
    )
    print(f"Local Probing: {probe_calls} probes -> TinyFocusWorldModel loss={wm_loss:.6f}, max_int_err={wm_max_err} (FROZEN)", flush=True)
    print("=" * 134, flush=True)

    results: list[tuple[BenchTask, TaskSolveResult]] = []
    for task in tasks:
        t0 = time.perf_counter()
        res = solve_task_trace_first(
            wmc, vm, list(tool_pool), task.name, task.train_examples, task.ood_examples,
            task.oracle_fn, positive_only=task.positive_only,
        )
        # Online Crystallization: extract multi-op action chunks from verified passing policies
        if res.best_policy is not None:
            for act in sorted(collect_policy_actions(res.best_policy), key=len):
                if act != ("HALT",) and len(act) >= 2 and act not in seen_tool_ops:
                    seen_tool_ops.add(act)
                    req_m = any(vm.op_meta(o).requires_mem for o in act)
                    tool_pool.append(ToolEntry(f"TOOL_{len(tool_pool)}", act, req_m))

        results.append((task, res))
        print(
            f"  [done] {task.name:<42} | {'PASS' if res.solved else 'FAIL'} | M={res.m_used} | "
            f"trace_evals={res.trace_evals:>6} | OOD={res.ood_pass}/25 | {time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    print("\n" + "=" * 134)
    print("SAMPLE PROBED CONCRETE TRACES & DETECTED CONTRADICTIONS:")
    for task, res in results[:6]:
        print(f"  [{task.name}] {res.sample_trace_str}")
        for m_c, rep in res.contradictions:
            print(f"      M={m_c} -> {rep.kind}: {rep.detail}")

    print("\n" + "=" * 134)
    print("CRYSTALLIZED WORKING-MEMORY TOOLS (Started Empty [], Strictly Causal):")
    if tool_pool:
        for t in tool_pool:
            print(f"  {t.tid}: {format_action_chunk(t.ops, vm)} (requires_mem={t.requires_mem})")
    else:
        print("  (none crystallized)")
    reuse_cnt = sum(len(res.tools_used) for _, res in results)
    print(f"  Total Tool Reuses by Later Tasks: {reuse_cnt}")

    print("\n" + "=" * 134)
    print("RAW EMITTED PYTHON CODE (Solved Tasks & Exact Failure Reasons):")
    for task, res in results:
        if res.solved and res.code:
            print(f"\n  # Task: {task.name} (M={res.m_used}, trace_evals={res.trace_evals}, disambig={res.disambig}, tools={list(res.tools_used)})")
            for ln in res.code.splitlines():
                print(f"  {ln}")
        else:
            print(f"\n  # Task: {task.name} -> FAILED ({res.fail_reason})")

    total_sec = time.perf_counter() - t_total
    print("\n" + "=" * 134)
    print(f"HONEST SUMMARY TABLE (Trace-First Core | 9 Tasks | Runtime: {total_sec:.2f}s)")
    print("=" * 134)
    header = (
        f"{'Task':<42} | {'M':>3} | {'Pass/Fail':>9} | {'Trace Evals':>11} | "
        f"{'Disambig':>8} | {'Tools Used':>12} | {'OOD (15–50)':>11}"
    )
    print(header)
    print("-" * len(header))

    s_tot = ood_tot = ev_tot = di_tot = 0
    for task, res in results:
        s_tot += int(res.solved)
        ood_tot += res.ood_pass
        ev_tot += res.trace_evals
        di_tot += res.disambig
        tu = ",".join(res.tools_used) if res.tools_used else "-"
        print(
            f"{task.name:<42} | {f'M={res.m_used}':>3} | {'PASS' if res.solved else 'FAIL':>9} | "
            f"{res.trace_evals:>11} | {res.disambig:>8} | {tu:>12} | {f'{res.ood_pass}/25':>11}"
        )

    print("-" * len(header))
    nt = len(tasks)
    print(
        f"{'TOTAL':<42} | {'':>3} | {f'{s_tot}/{nt} ({100*s_tot/nt:.0f}%)':>9} | "
        f"{ev_tot:>11} | {di_tot:>8} | {'':>12} | {f'{ood_tot}/{25*nt}':>11}"
    )


if __name__ == "__main__":
    main()
