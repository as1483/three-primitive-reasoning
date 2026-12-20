"""Clean-slate, domain-agnostic compositional reasoning core using ONLY:
  1. Sequence:         seq(step_1, step_2, ...)
  2. Fixed-Point Loop: loop(body)  [run body[0]; if next_state == state exit, else run body[1:] & repeat]
  3. Neural Compass:   TinyCompass (~2.5K params) guiding bottom-up search inside TinyWorldModel

ZERO hardcoded predicates (no r > 0), ZERO if/elif rule templates, ZERO continuous
policy weights at execution time, ZERO target access at execution time.

Reuses the exact OpaqueRegisterVM4, 6 shuffled primitives, 10 train pairs,
6 held-out pairs + OOD (5, 5) & (6, 4), and TinyWorldModel (96 probe calls ->
max_int_err = 0) from test_reasoning_blind_policy.py.

Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

State = tuple[int, int, int, int]  # (r0=x, r1=y, r2=acc, r3=tmp)
Example = tuple[State, State]

BOUND = 64
SCALE = 16.0
NUM_REGS = 4
NUM_OPS = 6

TRAIN_STEP_CAP = 45
EVAL_STEP_CAP = 80


# ---------------------------------------------------------------------------
# 1. Exact 4-Register Black-Box Opaque VM (from test_reasoning_blind_policy.py)
# ---------------------------------------------------------------------------
class OpaqueRegisterVM4:
    """4-register bounded integer VM (x, y, acc, tmp) with 6 shuffled opaque primitives."""

    def __init__(self, *, seed: int = 42) -> None:
        self.calls = 0

        primitives: list[tuple[str, object]] = [
            ("acc = acc + 1", lambda x, y, acc, tmp: (x, y, acc + 1, tmp)),
            ("tmp = max(0, tmp - 1)", lambda x, y, acc, tmp: (x, y, acc, max(0, tmp - 1))),
            ("y = max(0, y - 1)", lambda x, y, acc, tmp: (x, max(0, y - 1), acc, tmp)),
            ("tmp = x", lambda x, y, acc, tmp: (x, y, acc, x)),
            ("x = max(0, x - 1)", lambda x, y, acc, tmp: (max(0, x - 1), y, acc, tmp)),
            ("acc = max(0, acc - 1)", lambda x, y, acc, tmp: (x, y, max(0, acc - 1), tmp)),
        ]
        rng = random.Random(seed)
        rng.shuffle(primitives)

        self._prim_names: list[str] = [n for n, _ in primitives]
        self._prim_fns: list[object] = [f for _, f in primitives]

    def num_ops(self) -> int:
        return len(self._prim_fns)

    def step_op(
        self, op_id: int, x: int, y: int, acc: int, tmp: int
    ) -> tuple[bool, int, int, int, int]:
        self.calls += 1
        if op_id < 0 or op_id >= len(self._prim_fns):
            return False, x, y, acc, tmp
        nx, ny, nacc, ntmp = self._prim_fns[op_id](x, y, acc, tmp)  # type: ignore[operator]
        if (
            nx < 0 or nx > BOUND
            or ny < 0 or ny > BOUND
            or nacc < 0 or nacc > BOUND
            or ntmp < 0 or ntmp > BOUND
        ):
            return False, x, y, acc, tmp
        return True, nx, ny, nacc, ntmp

    # Display-only helper (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        return self._prim_names[op_id]


# ---------------------------------------------------------------------------
# 2. Exact TinyWorldModel (from test_reasoning_blind_policy.py, 96 probes -> err=0)
# ---------------------------------------------------------------------------
PROBE_ANCHORS: tuple[State, ...] = (
    (0, 0, 0, 0),
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
    (2, 3, 4, 5),
    (4, 2, 0, 3),
    (3, 0, 6, 1),
    (0, 4, 2, 0),
    (5, 5, 10, 4),
    (1, 3, 8, 2),
    (6, 1, 1, 6),
    (3, 4, 12, 0),
    (0, 2, 9, 3),
    (4, 0, 0, 4),
    (2, 1, 3, 0),
)


class TinyWorldModel(nn.Module):
    """4-register TinyWorldModel: (norm_state[4], boundary_flags[4], op_onehot[6]) -> (ok_logit, delta[4])."""

    def __init__(self, num_ops: int = NUM_OPS, hidden: int = 64) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.state_dim = 2 * NUM_REGS
        self.lin_delta = nn.Linear(self.state_dim, num_ops * NUM_REGS)
        self.trunk = nn.Sequential(
            nn.Linear(self.state_dim + num_ops, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.ok_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, NUM_REGS)

    def forward(
        self, state_feats: torch.Tensor, op_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lin = self.lin_delta(state_feats).view(-1, self.num_ops, NUM_REGS)
        lin_sel = (lin * op_onehot.unsqueeze(-1)).sum(dim=1)
        h = self.trunk(torch.cat([state_feats, op_onehot], dim=-1))
        return self.ok_head(h).squeeze(-1), lin_sel + 0.1 * self.delta_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def wm_state_features(st: State) -> list[float]:
    return [
        st[0] / SCALE,
        st[1] / SCALE,
        st[2] / SCALE,
        st[3] / SCALE,
        1.0 if st[0] > 0 else 0.0,
        1.0 if st[1] > 0 else 0.0,
        1.0 if st[2] > 0 else 0.0,
        1.0 if st[3] > 0 else 0.0,
    ]


def probe_and_train_world_model(
    vm: OpaqueRegisterVM4, *, seed: int = 42
) -> tuple[TinyWorldModel, int, float, int]:
    torch.manual_seed(seed)
    model = TinyWorldModel(NUM_OPS, hidden=64)
    opt = torch.optim.Adam(
        [
            {"params": model.lin_delta.parameters(), "lr": 0.02, "weight_decay": 0.0},
            {
                "params": list(model.trunk.parameters())
                + list(model.ok_head.parameters())
                + list(model.delta_head.parameters()),
                "lr": 0.01,
                "weight_decay": 1e-3,
            },
        ]
    )
    eye = torch.eye(NUM_OPS, dtype=torch.float32)

    s_rows: list[list[float]] = []
    op_ids: list[int] = []
    ok_rows: list[float] = []
    d_rows: list[list[float]] = []

    calls_before = vm.calls
    for op in range(NUM_OPS):
        for st in PROBE_ANCHORS:
            ok, nx, ny, nacc, ntmp = vm.step_op(op, *st)
            nxt = (nx, ny, nacc, ntmp)
            s_rows.append(wm_state_features(st))
            op_ids.append(op)
            ok_rows.append(1.0 if ok else 0.0)
            d_rows.append([(nxt[i] - st[i]) / SCALE for i in range(NUM_REGS)])
    probe_calls = vm.calls - calls_before

    s_t = torch.tensor(s_rows, dtype=torch.float32)
    op_t = eye[op_ids]
    ok_t = torch.tensor(ok_rows, dtype=torch.float32)
    d_t = torch.tensor(d_rows, dtype=torch.float32)
    ok_mask = ok_t > 0.5

    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    loss_val = 0.0
    max_int_err = 999
    for epoch in range(900):
        opt.zero_grad()
        ok_l, pred_d = model(s_t, op_t)
        loss = bce(ok_l, ok_t) + 250.0 * mse(pred_d[ok_mask], d_t[ok_mask])
        loss.backward()
        opt.step()
        loss_val = loss.item()
        if epoch >= 120 and epoch % 20 == 0:
            with torch.no_grad():
                max_abs_err = ((pred_d[ok_mask] - d_t[ok_mask]) * SCALE).abs().max().item()
                max_int_err = int(round(max_abs_err))
                ok_acc = ((ok_l >= 0.0) == ok_mask).all().item()
            if max_abs_err < 0.005 and ok_acc and loss_val < 0.0002:
                break

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, probe_calls, loss_val, max_int_err


@torch.no_grad()
def imagine_step_batch(
    model: TinyWorldModel,
    eye_ops: torch.Tensor,
    states: torch.Tensor,
    op_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact integer 1-step imagination inside TinyWorldModel: [B, 4] -> (ok [B], next [B, 4])."""
    feats = torch.cat([states / SCALE, (states > 0.5).float()], dim=-1)
    ok_l, pred_d = model(feats, eye_ops[op_ids])
    ok = ok_l >= 0.0
    deltas = torch.round(pred_d * SCALE)
    nxt = states + deltas
    in_bounds = (nxt >= 0.0).all(dim=-1) & (nxt <= float(BOUND)).all(dim=-1)
    ok = ok & in_bounds
    nxt = torch.where(ok.unsqueeze(-1), nxt, states)
    return ok, nxt


# ---------------------------------------------------------------------------
# 3. Universal Program Language: Prim, Seq, Loop (Fixed-Point Only)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Prim:
    op_id: int


@dataclass(frozen=True)
class Seq:
    steps: tuple[Node, ...]


@dataclass(frozen=True)
class Loop:
    body: tuple[Node, ...]


Node = Prim | Seq | Loop


def format_program(node: Node, vm: OpaqueRegisterVM4 | None = None) -> str:
    if isinstance(node, Prim):
        return vm.decode_op(node.op_id) if vm is not None else f"op_{node.op_id}"
    if isinstance(node, Seq):
        inner = ", ".join(format_program(s, vm) for s in node.steps)
        return f"seq({inner})"
    inner = ", ".join(format_program(s, vm) for s in node.body)
    return f"loop([{inner}])"


def exec_real(
    vm: OpaqueRegisterVM4,
    node: Node,
    state: State,
    *,
    step_cap: int = EVAL_STEP_CAP,
) -> tuple[State, list[tuple[State, int, State]], bool]:
    """Execute a universal fixed-point program directly on the real VM.

    Sees NO register indices, NO r > 0 flags, and NO target state — ONLY whether
    body[0] changed the state (next_state == state -> exit loop immediately).
    """
    trace: list[tuple[State, int, State]] = []
    steps_used = 0

    def _run(n: Node, cur: State) -> tuple[State, bool]:
        nonlocal steps_used
        if isinstance(n, Prim):
            if steps_used >= step_cap:
                return cur, False
            ok, nx, ny, nacc, ntmp = vm.step_op(n.op_id, *cur)
            steps_used += 1
            nxt = (nx, ny, nacc, ntmp)
            trace.append((cur, n.op_id, nxt))
            return nxt, ok
        if isinstance(n, Seq):
            s = cur
            for sub in n.steps:
                s, ok = _run(sub, s)
                if not ok:
                    return s, False
            return s, True
        # Loop(body): run body[0]; if fixed point (s_mid == s_before), exit immediately
        s = cur
        while True:
            s_before = s
            s_mid, ok = _run(n.body[0], s_before)
            if not ok:
                return s_mid, False
            if s_mid == s_before:
                return s_mid, True
            s = s_mid
            for sub in n.body[1:]:
                s, ok = _run(sub, s)
                if not ok:
                    return s, False

    final_st, halted_cleanly = _run(node, state)
    return final_st, trace, halted_cleanly


# ---------------------------------------------------------------------------
# 4. Batched Imagination Evaluators for Level 1 & Level 2 inside TinyWorldModel
# ---------------------------------------------------------------------------
L1Routine = tuple[int, ...]  # (a,) for loop([a]) or (a, b) for loop([a, b])


@torch.no_grad()
def eval_l1_routines_batched(
    wm: TinyWorldModel,
    routines: list[L1Routine],
    starts: torch.Tensor,
    *,
    step_cap: int = TRAIN_STEP_CAP,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched execution of P Level-1 fixed-point loops across E states inside TinyWorldModel.

    Returns:
      final_states [P, E, 4]
      halted_clean [P, E] (True iff exited via fixed point within step_cap)
      changed_any  [P, E] (True iff final_state != start_state)
    """
    n_p = len(routines)
    n_e = starts.shape[0]
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    op0 = torch.tensor([r[0] for r in routines], dtype=torch.long)  # [P]
    op1 = torch.tensor([r[1] if len(r) == 2 else -1 for r in routines], dtype=torch.long)  # [P]

    cur = starts.unsqueeze(0).expand(n_p, n_e, NUM_REGS).clone()
    active = torch.ones((n_p, n_e), dtype=torch.bool)
    halted = torch.zeros((n_p, n_e), dtype=torch.bool)
    steps = torch.zeros((n_p, n_e), dtype=torch.long)

    while active.any():
        # Step 1: execute body[0] = op0
        flat_idx = active.nonzero(as_tuple=False)
        p_sel, e_sel = flat_idx[:, 0], flat_idx[:, 1]
        st_before = cur[p_sel, e_sel]
        ok0, st_mid = imagine_step_batch(wm, eye_ops, st_before, op0[p_sel])
        steps[p_sel, e_sel] += 1

        fixed_pt = ok0 & (st_mid == st_before).all(dim=-1)
        over_cap = steps[p_sel, e_sel] >= step_cap
        cont_body = ok0 & (~fixed_pt) & (~over_cap)

        cur[p_sel, e_sel] = st_mid
        halted[p_sel, e_sel] |= fixed_pt
        active[p_sel, e_sel] = cont_body

        # Step 2: where routine has op1 >= 0 and cont_body is True, execute op1
        if cont_body.any():
            has_op1 = cont_body & (op1[p_sel] >= 0)
            if has_op1.any():
                p1 = p_sel[has_op1]
                e1 = e_sel[has_op1]
                ok1, st_after = imagine_step_batch(wm, eye_ops, cur[p1, e1], op1[p1])
                steps[p1, e1] += 1
                over1 = steps[p1, e1] >= step_cap
                cur[p1, e1] = st_after
                active[p1, e1] = ok1 & (~over1)

    changed_any = (cur != starts.unsqueeze(0)).any(dim=-1)
    return cur, halted, changed_any


@torch.no_grad()
def eval_l2_seq_batched(
    wm: TinyWorldModel,
    pairs: list[tuple[L1Routine, L1Routine]],
    starts: torch.Tensor,
    targets: torch.Tensor,
    *,
    step_cap: int = TRAIN_STEP_CAP,
) -> torch.Tensor:
    """Evaluate seq(L1_a, L1_b) in batched imagination. Returns solved_counts [P]."""
    n_p = len(pairs)
    n_e = starts.shape[0]
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    cur = starts.unsqueeze(0).expand(n_p, n_e, NUM_REGS).clone()
    halted_all = torch.ones((n_p, n_e), dtype=torch.bool)
    steps = torch.zeros((n_p, n_e), dtype=torch.long)

    for stage in (0, 1):
        op0 = torch.tensor([pr[stage][0] for pr in pairs], dtype=torch.long)
        op1 = torch.tensor(
            [pr[stage][1] if len(pr[stage]) == 2 else -1 for pr in pairs], dtype=torch.long
        )
        active = halted_all.clone()
        stage_halted = torch.zeros((n_p, n_e), dtype=torch.bool)

        while active.any():
            flat_idx = active.nonzero(as_tuple=False)
            p_sel, e_sel = flat_idx[:, 0], flat_idx[:, 1]
            st_before = cur[p_sel, e_sel]
            ok0, st_mid = imagine_step_batch(wm, eye_ops, st_before, op0[p_sel])
            steps[p_sel, e_sel] += 1

            fixed_pt = ok0 & (st_mid == st_before).all(dim=-1)
            over_cap = steps[p_sel, e_sel] >= step_cap
            cont = ok0 & (~fixed_pt) & (~over_cap)

            cur[p_sel, e_sel] = st_mid
            stage_halted[p_sel, e_sel] |= fixed_pt
            active[p_sel, e_sel] = cont

            if cont.any():
                has_op1 = cont & (op1[p_sel] >= 0)
                if has_op1.any():
                    p1, e1 = p_sel[has_op1], e_sel[has_op1]
                    ok1, st_after = imagine_step_batch(wm, eye_ops, cur[p1, e1], op1[p1])
                    steps[p1, e1] += 1
                    cur[p1, e1] = st_after
                    active[p1, e1] = ok1 & (steps[p1, e1] < step_cap)

        halted_all &= stage_halted

    solved = halted_all & ((cur - targets.unsqueeze(0)).abs().sum(dim=-1) == 0.0)
    return solved.sum(dim=-1)


@torch.no_grad()
def eval_l2_nested_loop_batched(
    wm: TinyWorldModel,
    candidates: list[tuple[int, int, L1Routine]],
    starts: torch.Tensor,
    targets: torch.Tensor,
    *,
    step_cap: int = TRAIN_STEP_CAP,
) -> torch.Tensor:
    """Evaluate loop([a, (optional b if b>=0), L1]) in batched imagination.

    Returns solved_counts [P]. Zero real VM calls.
    """
    n_p = len(candidates)
    n_e = starts.shape[0]
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    op_a = torch.tensor([c[0] for c in candidates], dtype=torch.long)
    op_b = torch.tensor([c[1] for c in candidates], dtype=torch.long)  # -1 if loop([a, L1])
    in_op0 = torch.tensor([c[2][0] for c in candidates], dtype=torch.long)
    in_op1 = torch.tensor(
        [c[2][1] if len(c[2]) == 2 else -1 for c in candidates], dtype=torch.long
    )

    cur = starts.unsqueeze(0).expand(n_p, n_e, NUM_REGS).clone()
    outer_active = torch.ones((n_p, n_e), dtype=torch.bool)
    outer_halted = torch.zeros((n_p, n_e), dtype=torch.bool)
    steps = torch.zeros((n_p, n_e), dtype=torch.long)

    while outer_active.any():
        # Outer body[0]: guard op a
        flat_idx = outer_active.nonzero(as_tuple=False)
        p_sel, e_sel = flat_idx[:, 0], flat_idx[:, 1]
        st_before = cur[p_sel, e_sel]
        ok_a, st_mid = imagine_step_batch(wm, eye_ops, st_before, op_a[p_sel])
        steps[p_sel, e_sel] += 1

        fixed_outer = ok_a & (st_mid == st_before).all(dim=-1)
        over_cap = steps[p_sel, e_sel] >= step_cap
        cont_outer = ok_a & (~fixed_outer) & (~over_cap)

        cur[p_sel, e_sel] = st_mid
        outer_halted[p_sel, e_sel] |= fixed_outer
        outer_active[p_sel, e_sel] = cont_outer

        if not cont_outer.any():
            continue

        # Outer body[1]: optional setup op b
        has_b = cont_outer & (op_b[p_sel] >= 0)
        if has_b.any():
            pb, eb = p_sel[has_b], e_sel[has_b]
            ok_b, st_b = imagine_step_batch(wm, eye_ops, cur[pb, eb], op_b[pb])
            steps[pb, eb] += 1
            cur[pb, eb] = st_b
            outer_active[pb, eb] = ok_b & (steps[pb, eb] < step_cap)

        # Outer body[-1]: inner fixed-point loop L1 = loop([in_op0, (in_op1)])
        inner_active = outer_active.clone()
        inner_halted = torch.zeros((n_p, n_e), dtype=torch.bool)
        while inner_active.any():
            f_in = inner_active.nonzero(as_tuple=False)
            pi, ei = f_in[:, 0], f_in[:, 1]
            st_i0 = cur[pi, ei]
            ok_i0, st_im = imagine_step_batch(wm, eye_ops, st_i0, in_op0[pi])
            steps[pi, ei] += 1

            fixed_in = ok_i0 & (st_im == st_i0).all(dim=-1)
            over_in = steps[pi, ei] >= step_cap
            cont_in = ok_i0 & (~fixed_in) & (~over_in)

            cur[pi, ei] = st_im
            inner_halted[pi, ei] |= fixed_in
            inner_active[pi, ei] = cont_in

            if cont_in.any():
                has_i1 = cont_in & (in_op1[pi] >= 0)
                if has_i1.any():
                    pi1, ei1 = pi[has_i1], ei[has_i1]
                    ok_i1, st_i1 = imagine_step_batch(wm, eye_ops, cur[pi1, ei1], in_op1[pi1])
                    steps[pi1, ei1] += 1
                    cur[pi1, ei1] = st_i1
                    inner_active[pi1, ei1] = ok_i1 & (steps[pi1, ei1] < step_cap)

        # Any outer trajectory whose inner loop failed/timed out is deactivated
        outer_active &= inner_halted & (steps < step_cap)

    solved = outer_halted & ((cur - targets.unsqueeze(0)).abs().sum(dim=-1) == 0.0)
    return solved.sum(dim=-1)


# ---------------------------------------------------------------------------
# 5. Neural Compass (TinyCompass, ~2.5K params) & Bottom-Up Compositional Search
# ---------------------------------------------------------------------------
class TinyCompass(nn.Module):
    """~2.5K-param neural compass trained on Level-1 imagination outcomes.

    Never executes the algorithm — only ranks candidate routines & compositions.
    Input (19 dims): [op0_onehot(6), op1_or_none_onehot(7), mean_abs_delta(4), change_rate(1), halt_rate(1)]
    """

    def __init__(self) -> None:
        super().__init__()
        in_dim = NUM_OPS + (NUM_OPS + 1) + NUM_REGS + 2  # 19
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def encode_l1_features(
    routine: L1Routine,
    mean_abs_delta: list[float],
    change_rate: float,
    halt_rate: float,
) -> list[float]:
    vec = [0.0] * (NUM_OPS + (NUM_OPS + 1))
    vec[routine[0]] = 1.0
    op1_slot = routine[1] if len(routine) == 2 else NUM_OPS
    vec[NUM_OPS + op1_slot] = 1.0
    return vec + mean_abs_delta + [change_rate, halt_rate]


def l1_to_node(r: L1Routine) -> Loop:
    return Loop(tuple(Prim(op) for op in r))


@dataclass
class DiscoveryResult:
    program: Node
    compass: TinyCompass
    l1_total: int
    l1_survivors: int
    l2_evaluated: int
    found_tier: str
    elapsed_sec: float


def compositional_fixedpoint_search(
    wm: TinyWorldModel,
    train_examples: list[Example],
    *,
    seed: int = 42,
) -> DiscoveryResult:
    """Bottom-up compositional search inside TinyWorldModel (0 real VM calls)."""
    t0 = time.perf_counter()
    starts = torch.tensor([list(inp) for inp, _ in train_examples], dtype=torch.float32)
    targets = torch.tensor([list(tgt) for _, tgt in train_examples], dtype=torch.float32)
    n_ex = len(train_examples)
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    # --- Level 1: 36 candidate 1-op & 2-op fixed-point loops ---
    l1_routines: list[L1Routine] = [(a,) for a in range(NUM_OPS)]
    for a in range(NUM_OPS):
        for b in range(NUM_OPS):
            if a != b:
                l1_routines.append((a, b))

    # Build start + 1-step excited states (all inside TinyWorldModel, 0 real calls)
    state_batches: list[torch.Tensor] = [starts]
    for op in range(NUM_OPS):
        op_vec = torch.full((n_ex,), op, dtype=torch.long)
        _, ex_s = imagine_step_batch(wm, eye_ops, starts, op_vec)
        if not (ex_s == starts).all():
            state_batches.append(ex_s)

    n_l1 = len(l1_routines)
    all_halted = torch.ones((n_l1,), dtype=torch.bool)
    any_changed = torch.zeros((n_l1,), dtype=torch.bool)
    best_progress = torch.zeros((n_l1,), dtype=torch.float32)
    sum_abs_delta = torch.zeros((n_l1, NUM_REGS), dtype=torch.float32)
    sum_change_rate = torch.zeros((n_l1,), dtype=torch.float32)
    sum_halt_rate = torch.zeros((n_l1,), dtype=torch.float32)

    for b_idx, batch_starts in enumerate(state_batches):
        final_st, halted_b, changed_b = eval_l1_routines_batched(
            wm, l1_routines, batch_starts, step_cap=TRAIN_STEP_CAP
        )
        all_halted &= halted_b.all(dim=-1)
        any_changed |= changed_b.any(dim=-1)
        sum_abs_delta += (final_st - batch_starts.unsqueeze(0)).abs().mean(dim=1) / SCALE
        sum_change_rate += changed_b.float().mean(dim=-1)
        sum_halt_rate += halted_b.float().mean(dim=-1)

        # Per-register progress toward target (rewards both outer & excited inner loops)
        init_err = (batch_starts.unsqueeze(0) - targets.unsqueeze(0)).abs()
        fin_err = (final_st - targets.unsqueeze(0)).abs()
        reg_prog = (init_err - fin_err).clamp(min=0.0).sum(dim=-1).mean(dim=-1)
        solved_b = (halted_b & (fin_err.sum(dim=-1) == 0.0)).float().sum(dim=-1)
        score_b = 2.0 * solved_b + reg_prog + 0.5 * halted_b.float().mean(dim=-1) + 0.3 * changed_b.float().mean(dim=-1)
        best_progress = torch.maximum(best_progress, score_b)

        # Check if any Level-1 routine alone already solves 10/10 on true start states
        if b_idx == 0:
            exact_hits = (halted_b & (fin_err.sum(dim=-1) == 0.0)).sum(dim=-1)
            hit_idx = (exact_hits == n_ex).nonzero(as_tuple=False).flatten().tolist()
            if hit_idx:
                compass = TinyCompass()
                return DiscoveryResult(
                    program=l1_to_node(l1_routines[hit_idx[0]]),
                    compass=compass,
                    l1_total=n_l1,
                    l1_survivors=int((all_halted & any_changed).sum().item()),
                    l2_evaluated=0,
                    found_tier="Level 1",
                    elapsed_sec=time.perf_counter() - t0,
                )

    n_batches = float(len(state_batches))
    mean_abs_deltas = (sum_abs_delta / n_batches).tolist()
    change_rates = (sum_change_rate / n_batches).tolist()
    halt_rates = (sum_halt_rate / n_batches).tolist()

    # Train TinyCompass (~2.5K params) on Level-1 outcomes
    torch.manual_seed(seed)
    compass = TinyCompass()
    opt = torch.optim.Adam(compass.parameters(), lr=0.015)
    loss_fn = nn.SmoothL1Loss()

    x_l1 = torch.tensor(
        [
            encode_l1_features(l1_routines[i], mean_abs_deltas[i], change_rates[i], halt_rates[i])
            for i in range(n_l1)
        ],
        dtype=torch.float32,
    )
    y_l1 = best_progress.clone()
    for _ in range(250):
        opt.zero_grad()
        loss = loss_fn(compass(x_l1), y_l1)
        loss.backward()
        opt.step()

    with torch.no_grad():
        compass_scores = compass(x_l1).tolist()

    # Filter Level-1 survivors: clean halting on all batches + changes state on >=1 state
    survivors: list[L1Routine] = [
        l1_routines[i] for i in range(n_l1) if bool(all_halted[i].item() and any_changed[i].item())
    ]
    score_map = {l1_routines[i]: compass_scores[i] for i in range(n_l1)}
    survivors.sort(key=lambda r: score_map[r], reverse=True)

    # --- Level 2 (MDL-ordered, ranked by TinyCompass) ---
    l2_evaluated = 0
    chunk_size = 128

    # Tier 2a-1: seq(L1_a, L1_b)
    seq_cands: list[tuple[float, tuple[L1Routine, L1Routine]]] = []
    for r1 in survivors:
        for r2 in survivors:
            if r1 != r2:
                seq_cands.append((score_map[r1] + score_map[r2], (r1, r2)))
    seq_cands.sort(key=lambda item: item[0], reverse=True)
    seq_list = [pair for _, pair in seq_cands]

    for start_i in range(0, len(seq_list), chunk_size):
        batch = seq_list[start_i : start_i + chunk_size]
        solved = eval_l2_seq_batched(wm, batch, starts, targets, step_cap=TRAIN_STEP_CAP)
        l2_evaluated += len(batch)
        hits = (solved == n_ex).nonzero(as_tuple=False).flatten().tolist()
        if hits:
            r1, r2 = batch[hits[0]]
            return DiscoveryResult(
                program=Seq((l1_to_node(r1), l1_to_node(r2))),
                compass=compass,
                l1_total=n_l1,
                l1_survivors=len(survivors),
                l2_evaluated=l2_evaluated,
                found_tier="Level 2a: seq(L1, L1)",
                elapsed_sec=time.perf_counter() - t0,
            )

    # Tier 2a-2: loop([a, L1])
    loop2_cands: list[tuple[float, tuple[int, int, L1Routine]]] = []
    for a in range(NUM_OPS):
        if (a,) not in score_map or not bool(all_halted[l1_routines.index((a,))].item()):
            continue
        for r1 in survivors:
            if r1[0] != a:
                sc = score_map[(a,)] + score_map[r1]
                loop2_cands.append((sc, (a, -1, r1)))
    loop2_cands.sort(key=lambda item: item[0], reverse=True)
    loop2_list = [c for _, c in loop2_cands]

    for start_i in range(0, len(loop2_list), chunk_size):
        batch = loop2_list[start_i : start_i + chunk_size]
        solved = eval_l2_nested_loop_batched(wm, batch, starts, targets, step_cap=TRAIN_STEP_CAP)
        l2_evaluated += len(batch)
        hits = (solved == n_ex).nonzero(as_tuple=False).flatten().tolist()
        if hits:
            a, _, r1 = batch[hits[0]]
            return DiscoveryResult(
                program=Loop((Prim(a), l1_to_node(r1))),
                compass=compass,
                l1_total=n_l1,
                l1_survivors=len(survivors),
                l2_evaluated=l2_evaluated,
                found_tier="Level 2a: loop([a, L1])",
                elapsed_sec=time.perf_counter() - t0,
            )

    # Tier 2b: loop([a, b, L1]) (guard op a, setup op b, inner fixed-point loop L1)
    loop3_cands: list[tuple[float, tuple[int, int, L1Routine]]] = []
    for a in range(NUM_OPS):
        if not bool(all_halted[l1_routines.index((a,))].item()):
            continue
        for b in range(NUM_OPS):
            if b == a:
                continue
            ab_score = score_map.get((a, b), score_map[(a,)])
            for r1 in survivors:
                if r1[0] != a:
                    sc = ab_score + score_map[r1]
                    loop3_cands.append((sc, (a, b, r1)))
    loop3_cands.sort(key=lambda item: item[0], reverse=True)
    loop3_list = [c for _, c in loop3_cands]

    for start_i in range(0, len(loop3_list), chunk_size):
        batch = loop3_list[start_i : start_i + chunk_size]
        solved = eval_l2_nested_loop_batched(wm, batch, starts, targets, step_cap=TRAIN_STEP_CAP)
        l2_evaluated += len(batch)
        hits = (solved == n_ex).nonzero(as_tuple=False).flatten().tolist()
        if hits:
            a, b, r1 = batch[hits[0]]
            return DiscoveryResult(
                program=Loop((Prim(a), Prim(b), l1_to_node(r1))),
                compass=compass,
                l1_total=n_l1,
                l1_survivors=len(survivors),
                l2_evaluated=l2_evaluated,
                found_tier="Level 2b: loop([a, b, L1])",
                elapsed_sec=time.perf_counter() - t0,
            )

    raise RuntimeError("Compositional fixed-point search failed to find a 10/10 program!")


# ---------------------------------------------------------------------------
# 6. Formatting & Main Diagnostic Runner
# ---------------------------------------------------------------------------
def format_real_trace(
    vm: OpaqueRegisterVM4, trace: list[tuple[State, int, State]], halted: bool
) -> str:
    if not trace:
        return "(empty)"
    parts: list[str] = []
    if len(trace) <= 10:
        for st, op, nxt in trace:
            tag = " [fixed-pt exit]" if nxt == st else ""
            parts.append(f"{st} --[{vm.decode_op(op)}{tag}]-->")
        parts.append(f"{trace[-1][2]} {'[HALT]' if halted else '[TIMEOUT]'}")
    else:
        for st, op, nxt in trace[:4]:
            tag = " [fixed-pt exit]" if nxt == st else ""
            parts.append(f"{st} --[{vm.decode_op(op)}{tag}]-->")
        parts.append(f"... ({len(trace) - 7} prim ops) ...")
        for st, op, nxt in trace[-3:]:
            tag = " [fixed-pt exit]" if nxt == st else ""
            parts.append(f"{st} --[{vm.decode_op(op)}{tag}]-->")
        parts.append(f"{trace[-1][2]} {'[HALT]' if halted else '[TIMEOUT]'}")
    return " ".join(parts)


def make_examples(pairs: list[tuple[int, int]]) -> list[Example]:
    return [((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in pairs]


def main() -> None:
    t_total = time.perf_counter()

    train_pairs = [(1, 0), (0, 2), (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3)]
    held_pairs = [(4, 1), (1, 4), (4, 2), (2, 4), (3, 4), (4, 3)]
    ood_pairs = [(5, 5), (6, 4)]

    train_examples = make_examples(train_pairs)
    held_examples = make_examples(held_pairs)
    ood_examples = make_examples(ood_pairs)

    # Step 1: Probe 6 opaque primitives (96 real VM calls) & train TinyWorldModel
    vm = OpaqueRegisterVM4(seed=42)
    wm, probe_calls, wm_loss, wm_max_err = probe_and_train_world_model(vm, seed=42)

    # Step 2: Bottom-up compositional search inside TinyWorldModel (0 real VM calls)
    calls_before_search = vm.calls
    disc = compositional_fixedpoint_search(wm, train_examples, seed=42)
    search_real_calls = vm.calls - calls_before_search
    assert search_real_calls == 0

    # Step 3: Direct real-VM verification (ZERO distillation, ZERO extra training)
    calls_before_verify = vm.calls
    train_pass = 0
    sample_traces: dict[tuple[int, int], tuple[str, bool, int]] = {}
    for start, target in train_examples:
        fin, tr, halted = exec_real(vm, disc.program, start, step_cap=TRAIN_STEP_CAP)
        ok = halted and (fin == target)
        if ok:
            train_pass += 1
        if (start[0], start[1]) == (3, 2):
            sample_traces[(3, 2)] = (format_real_trace(vm, tr, halted), ok, len(tr))
    verify_real_calls = vm.calls - calls_before_verify

    held_pass = 0
    for start, target in held_examples:
        fin, tr, halted = exec_real(vm, disc.program, start, step_cap=EVAL_STEP_CAP)
        ok = halted and (fin == target)
        if ok:
            held_pass += 1
        if (start[0], start[1]) == (4, 3):
            sample_traces[(4, 3)] = (format_real_trace(vm, tr, halted), ok, len(tr))

    ood_pass = 0
    for start, target in ood_examples:
        fin, tr, halted = exec_real(vm, disc.program, start, step_cap=EVAL_STEP_CAP)
        ok = halted and (fin == target)
        if ok:
            ood_pass += 1
        if (start[0], start[1]) == (5, 5):
            sample_traces[(5, 5)] = (format_real_trace(vm, tr, halted), ok, len(tr))

    total_sec = time.perf_counter() - t_total

    print("=" * 106)
    print("CLEAN-SLATE FIXED-POINT CORE — Sequence + Fixed-Point Loop + Neural Compass (ZERO SCAFFOLDS)")
    print(f"Params: TinyWorldModel = {wm.param_count():,} | TinyCompass = {disc.compass.param_count():,} | Exec Weights = 0")
    print(f"TinyWorldModel: {probe_calls} real probe calls -> loss={wm_loss:.5f}, max_int_err={wm_max_err}")
    print(
        f"Imagination Search: L1 survivors = {disc.l1_survivors}/{disc.l1_total} | "
        f"L2 evaluated = {disc.l2_evaluated:,} | Time = {disc.elapsed_sec:.2f}s | "
        f"Real VM calls during search = {search_real_calls}"
    )
    print(f"Discovered at: {disc.found_tier}")
    print(f"Real VM Train Verification: {train_pass}/10 solved ({verify_real_calls} real primitive steps)")
    print("=" * 106)
    print("DISCOVERED PROGRAM (Zero register indices, zero r > 0 predicates, zero target access):")
    print(f"  Opaque IDs: {format_program(disc.program, None)}")
    print(f"  Decoded:    {format_program(disc.program, vm)}")
    print("=" * 106)
    print("DIRECT REAL-VM EXECUTION TRACES (Zero Distillation):")
    for label, pair in (("Train", (3, 2)), ("Held-Out", (4, 3)), ("OOD", (5, 5))):
        tr_str, ok, n_ops = sample_traces[pair]
        print(f"  {label:<8} {pair} [{'PASS' if ok else 'FAIL'}, {n_ops} prim ops]:")
        print(f"    {tr_str}")

    print("\n" + "=" * 106)
    print(f"SUMMARY TABLE (Nested Loop Multiplication | Total runtime: {total_sec:.2f}s)")
    print("=" * 106)
    header = (
        f"{'Method':<48} | {'Train (10)':>10} | {'Held-Out (6)':>12} | "
        f"{'OOD (2)':>8} | {'Search Time':>11} | {'Real Probes':>11}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Scaffolded Blind Policy (r>0 + if/elif, ref)':<48} | {'10/10':>10} | {'6/6':>12} | "
        f"{'2/2':>8} | {'0.59s':>11} | {'96':>11}"
    )
    print(
        f"{'Bottleneck Neural Policy (CEM/ES, ref)':<48} | {'8/10':>10} | {'1/6':>12} | "
        f"{'0/2':>8} | {'45.05s':>11} | {'96':>11}"
    )
    print(
        f"{'Clean-Slate Fixed-Point Core (Zero Scaffolds)':<48} | "
        f"{f'{train_pass}/10':>10} | {f'{held_pass}/6':>12} | "
        f"{f'{ood_pass}/2':>8} | {f'{disc.elapsed_sec:.2f}s':>11} | {f'{probe_calls}':>11}"
    )


if __name__ == "__main__":
    main()
