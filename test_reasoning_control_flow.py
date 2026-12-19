"""Minimal standalone PyTorch test of Emergent Control Flow (Branching & Looping)
using a Live Step-by-Step Neural Controller (GRUCell) trained purely on
self-discovered mental traces inside a TinyWorldModel.

ZERO hardcoded if/while syntax, ZERO conditional op buttons, ZERO ground-truth trajectories.
Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

State = tuple[int, int]
Example = tuple[State, State]
BOUND = 64
WM_SCALE = 10.0
CTRL_SCALE = 10.0
MAX_EXEC_STEPS = 25


# ---------------------------------------------------------------------------
# 1. Black-Box Register VM (OpaqueRegisterVM)
# ---------------------------------------------------------------------------
class OpaqueRegisterVM:
    """2-register integer VM (x, y) with 6 deterministically shuffled opaque primitive ops.

    NO conditional ops, NO abs, NO max, NO if/while.
    """

    def __init__(self, *, seed: int = 42) -> None:
        self.calls = 0

        primitives: list[tuple[str, object]] = [
            ("x = x + 1", lambda x, y: (x + 1, y)),
            ("x = x - 1", lambda x, y: (x - 1, y)),
            ("x = -x", lambda x, y: (-x, y)),
            ("y = y - 1", lambda x, y: (x, y - 1)),
            ("swap(x, y)", lambda x, y: (y, x)),
            ("y = x", lambda x, y: (x, x)),
        ]
        rng = random.Random(seed)
        rng.shuffle(primitives)

        self._names: list[str] = [n for n, _ in primitives]
        self._fns: list[object] = [f for _, f in primitives]

    def num_ops(self) -> int:
        return len(self._fns)

    def step_op(self, op_id: int, x: int, y: int) -> tuple[bool, int, int]:
        self.calls += 1
        if op_id < 0 or op_id >= len(self._fns):
            return False, x, y
        nx, ny = self._fns[op_id](x, y)  # type: ignore[operator]
        if nx < -BOUND or nx > BOUND or ny < -BOUND or ny > BOUND:
            return False, x, y
        return True, nx, ny

    # Display-only helper (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        if op_id == len(self._names):
            return "HALT"
        return self._names[op_id]


# ---------------------------------------------------------------------------
# 2. TinyWorldModel (Persistence — Simulator)
# ---------------------------------------------------------------------------
class TinyWorldModel(nn.Module):
    """Tiny 2-layer MLP: (x/10, y/10, op_onehot) -> (ok_logit, dx/10, dy/10)."""

    def __init__(self, num_ops: int, hidden: int = 64) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.trunk = nn.Sequential(
            nn.Linear(2 + num_ops, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.ok_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, 2)

    def forward(
        self, norm_state: torch.Tensor, op_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([norm_state, op_onehot], dim=-1))
        return self.ok_head(h).squeeze(-1), self.delta_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. LiveNeuralController (Boundary + Persistence — Awake Recurrent Execution)
# ---------------------------------------------------------------------------
class LiveNeuralController(nn.Module):
    """Tiny GRUCell controller that stays awake step-by-step:
    (x/10, y/10, prev_action_onehot) + h_t -> logits over (num_ops + HALT).
    """

    def __init__(self, num_ops: int, hidden: int = 48) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.halt_id = num_ops
        self.start_token = num_ops  # Reuses the extra slot as START token at t=0.
        self.hidden_size = hidden
        self.gru = nn.GRUCell(2 + (num_ops + 1), hidden)
        self.head = nn.Linear(hidden, num_ops + 1)

    def step_forward(
        self,
        norm_xy: torch.Tensor,
        prev_act_onehot: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([norm_xy, prev_act_onehot], dim=-1)
        h_next = self.gru(inp, h)
        return self.head(h_next), h_next

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# World-Model Probing & Mental Search Utilities
# ---------------------------------------------------------------------------
PROBE_ANCHORS: tuple[State, ...] = (
    (0, 0),
    (1, 0),
    (0, 1),
    (-10, -10),
    (-10, 10),
    (10, -10),
    (10, 10),
    (-5, 0),
    (5, 0),
    (0, -5),
    (-4, 7),
    (3, -6),
)


class WorldModelLearner:
    """Persistence (#2) + Boundary (#1) wrapper around TinyWorldModel with online retraining."""

    def __init__(self, vm: OpaqueRegisterVM, *, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.vm = vm
        self.num_ops = vm.num_ops()
        self.model = TinyWorldModel(num_ops=self.num_ops, hidden=64)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.eye = torch.eye(self.num_ops, dtype=torch.float32)
        self.replay: dict[tuple[int, int, int], tuple[bool, int, int]] = {}

    def probe_anchors(self) -> tuple[int, float, int]:
        calls_before = self.vm.calls
        for op in range(self.num_ops):
            for x, y in PROBE_ANCHORS:
                ok, nx, ny = self.vm.step_op(op, x, y)
                self.replay[(x, y, op)] = (ok, nx, ny)
        loss, err = self.train()
        return self.vm.calls - calls_before, loss, err

    def train(self, max_epochs: int = 600) -> tuple[float, int]:
        s_rows: list[list[float]] = []
        op_ids: list[int] = []
        ok_rows: list[float] = []
        d_rows: list[list[float]] = []

        for (x, y, op), (ok, nx, ny) in self.replay.items():
            s_rows.append([x / WM_SCALE, y / WM_SCALE])
            op_ids.append(op)
            ok_rows.append(1.0 if ok else 0.0)
            d_rows.append([(nx - x) / WM_SCALE, (ny - y) / WM_SCALE])

        s_t = torch.tensor(s_rows, dtype=torch.float32)
        op_t = self.eye[op_ids]
        ok_t = torch.tensor(ok_rows, dtype=torch.float32)
        d_t = torch.tensor(d_rows, dtype=torch.float32)
        ok_mask = ok_t > 0.5

        bce = nn.BCEWithLogitsLoss()
        mse = nn.MSELoss()

        loss_val = 0.0
        max_int_err = 999
        for epoch in range(max_epochs):
            self.opt.zero_grad()
            ok_l, pred_d = self.model(s_t, op_t)
            loss = bce(ok_l, ok_t) + 200.0 * mse(pred_d[ok_mask], d_t[ok_mask])
            loss.backward()
            self.opt.step()
            loss_val = loss.item()
            if epoch >= 30 and epoch % 10 == 0:
                with torch.no_grad():
                    max_abs_err = ((pred_d[ok_mask] - d_t[ok_mask]) * WM_SCALE).abs().max().item()
                    max_int_err = int(round(max_abs_err))
                    ok_acc = ((ok_l >= 0.0) == ok_mask).all().item()
                if max_abs_err < 0.04 and ok_acc and loss_val < 0.002:
                    break
        return loss_val, max_int_err

    def verify_and_refine_traces(
        self, vm: OpaqueRegisterVM, train_examples: list[Example]
    ) -> list[list[tuple[State, int]]]:
        """Discover consistent mental traces, verify on real VM, and retrain on any
        Boundary #1 world-model contradiction until all traces match reality.
        """
        for _ in range(4):
            traces = discover_consistent_mental_traces(self.model, train_examples)
            contradictions = 0
            for (inp, tgt), trace in zip(train_examples, traces):
                cx, cy = inp
                for _st, op in trace:
                    if op == self.num_ops:
                        break
                    ok, nx, ny = vm.step_op(op, cx, cy)
                    self.replay[(cx, cy, op)] = (ok, nx, ny)
                    if not ok:
                        contradictions += 1
                        break
                    cx, cy = nx, ny
                if (cx, cy) != tgt:
                    contradictions += 1
            if contradictions == 0:
                return traces
            # Boundary #1: retrain TinyWorldModel online on the newly exposed real transitions!
            self.train(max_epochs=300)
        return discover_consistent_mental_traces(self.model, train_examples)


@torch.no_grad()
def imagine_step(
    model: TinyWorldModel, eye: torch.Tensor, state: State, op_id: int
) -> tuple[bool, State]:
    s_t = torch.tensor([[state[0] / WM_SCALE, state[1] / WM_SCALE]], dtype=torch.float32)
    ok_l, pred_d = model(s_t, eye[op_id].unsqueeze(0))
    if torch.sigmoid(ok_l).item() < 0.5:
        return False, state
    nx = state[0] + int(round(pred_d[0, 0].item() * WM_SCALE))
    ny = state[1] + int(round(pred_d[0, 1].item() * WM_SCALE))
    if nx < -BOUND or nx > BOUND or ny < -BOUND or ny > BOUND:
        return False, state
    return True, (nx, ny)


@torch.no_grad()
def mental_search_single_example(
    model: TinyWorldModel,
    start: State,
    target: State,
    *,
    allowed_ops: tuple[int, ...] | None = None,
    beam_width: int = 16,
    max_depth: int = 12,
) -> list[tuple[State, int]] | None:
    """Per-example Mental Beam Search inside TinyWorldModel (0 real VM calls).

    Uses continuous Euclidean distance (x - tx)^2 + (y - ty)^2 to rank imagined states,
    which naturally follows straight-line diagonals and discovers consistent periodic
    traces without any task-specific rules.
    Returns [(s_0, op_0), ..., (s_T, HALT)] or None.
    """
    num_ops = model.num_ops
    halt_id = num_ops
    ops_to_use = tuple(range(num_ops)) if allowed_ops is None else allowed_ops
    n_use = len(ops_to_use)
    eye_use = torch.eye(num_ops, dtype=torch.float32)[list(ops_to_use)]

    if start == target:
        return [(start, halt_id)]

    tx, ty = target
    beam: list[tuple[State, float, list[tuple[State, int]]]] = [(start, 0.0, [])]
    visited: set[State] = {start}

    for _depth in range(max_depth):
        if not beam:
            break

        b_size = len(beam)
        s_batch = torch.tensor(
            [[st[0] / WM_SCALE, st[1] / WM_SCALE] for st, _, _ in beam], dtype=torch.float32
        )
        ws_t = s_batch.unsqueeze(1).expand(b_size, n_use, 2).reshape(b_size * n_use, 2)
        wo_t = eye_use.unsqueeze(0).expand(b_size, n_use, num_ops).reshape(b_size * n_use, num_ops)
        ok_l, pred_d = model(ws_t, wo_t)
        ok_probs = torch.sigmoid(ok_l).view(b_size, n_use).tolist()
        d_vals = pred_d.view(b_size, n_use, 2).tolist()

        candidates: dict[State, tuple[float, float, list[tuple[State, int]]]] = {}
        goal_hits: list[tuple[float, list[tuple[State, int]]]] = []
        for idx, (cur_s, cum_d2, trace) in enumerate(beam):
            cx, cy = cur_s
            for j, op in enumerate(ops_to_use):
                if ok_probs[idx][j] < 0.5:
                    continue
                nx = cx + int(round(d_vals[idx][j][0] * WM_SCALE))
                ny = cy + int(round(d_vals[idx][j][1] * WM_SCALE))
                if nx < -BOUND or nx > BOUND or ny < -BOUND or ny > BOUND:
                    continue
                nxt = (nx, ny)
                if nxt == cur_s or nxt in visited:
                    continue
                nxt_trace = trace + [(cur_s, op)]
                dist2 = float((nx - tx) ** 2 + (ny - ty) ** 2)
                nxt_cum = cum_d2 + dist2
                if nxt == target:
                    goal_hits.append((nxt_cum, nxt_trace + [(nxt, halt_id)]))
                    continue
                if nxt not in candidates or (nxt_cum, dist2) < (candidates[nxt][0], candidates[nxt][1]):
                    candidates[nxt] = (nxt_cum, dist2, nxt_trace)

        if goal_hits:
            goal_hits.sort(key=lambda item: item[0])
            return goal_hits[0][1]

        if not candidates:
            break

        ranked = sorted(candidates.items(), key=lambda kv: (kv[1][1], kv[1][0], kv[0]))[:beam_width]
        beam = []
        for st, (c_d2, _, tr) in ranked:
            visited.add(st)
            beam.append((st, c_d2, tr))

    return None


def discover_consistent_mental_traces(
    model: TinyWorldModel, train_examples: list[Example]
) -> list[list[tuple[State, int]]]:
    """Occam's Razor mental trace discovery (0 real VM calls):
    Finds the smallest shared op subset (size 1, then 2, then all ops) that solves
    every training example inside TinyWorldModel, preventing one-off shortcuts from
    creating contradictory traces across examples.
    """
    num_ops = model.num_ops
    subsets: list[tuple[int, ...]] = [(i,) for i in range(num_ops)]
    for i in range(num_ops):
        for j in range(i + 1, num_ops):
            subsets.append((i, j))
    subsets.append(tuple(range(num_ops)))

    # Order examples hardest-first (largest Euclidean delta) so invalid subsets fail fast.
    ordered_idx = sorted(
        range(len(train_examples)),
        key=lambda k: (
            (train_examples[k][0][0] - train_examples[k][1][0]) ** 2
            + (train_examples[k][0][1] - train_examples[k][1][1]) ** 2
        ),
        reverse=True,
    )

    for subset in subsets:
        found: dict[int, list[tuple[State, int]]] = {}
        ok_all = True
        for idx in ordered_idx:
            inp, tgt = train_examples[idx]
            tr = mental_search_single_example(model, inp, tgt, allowed_ops=subset)
            if tr is None:
                ok_all = False
                break
            found[idx] = tr
        if ok_all:
            return [found[i] for i in range(len(train_examples))]

    raise RuntimeError("Mental search failed to find traces for all training examples.")


@torch.no_grad()
def mental_search_flat_sequence(
    model: TinyWorldModel,
    train_examples: list[Example],
    *,
    beam_width: int = 16,
    max_depth: int = 8,
) -> list[int] | None:
    """Flat Sequence Core baseline: tries to find ONE static op list matching all
    training examples simultaneously inside TinyWorldModel (0 real VM calls).
    """
    num_ops = model.num_ops
    eye = torch.eye(num_ops, dtype=torch.float32)
    inputs = tuple(inp for inp, _ in train_examples)
    targets = tuple(tgt for _, tgt in train_examples)
    n_ex = len(inputs)

    if inputs == targets:
        return []

    beam: list[tuple[tuple[State, ...], list[int]]] = [(inputs, [])]
    visited: set[tuple[State, ...]] = {inputs}

    for _depth in range(max_depth):
        if not beam:
            break
        candidates: dict[tuple[State, ...], tuple[float, list[int]]] = {}
        for states_tup, prog in beam:
            for op in range(num_ops):
                nxt_list: list[State] = []
                all_ok = True
                for st in states_tup:
                    ok, nxt = imagine_step(model, eye, st, op)
                    if not ok:
                        all_ok = False
                        break
                    nxt_list.append(nxt)
                if not all_ok:
                    continue
                nxt_tup = tuple(nxt_list)
                if nxt_tup == states_tup or nxt_tup in visited:
                    continue
                nxt_prog = prog + [op]
                if nxt_tup == targets:
                    return nxt_prog
                mean_d2 = sum(
                    (nxt_tup[i][0] - targets[i][0]) ** 2 + (nxt_tup[i][1] - targets[i][1]) ** 2
                    for i in range(n_ex)
                ) / n_ex
                if nxt_tup not in candidates or mean_d2 < candidates[nxt_tup][0]:
                    candidates[nxt_tup] = (mean_d2, nxt_prog)
        if not candidates:
            break
        ranked = sorted(candidates.items(), key=lambda kv: kv[1][0])[:beam_width]
        beam = []
        for st_tup, (_, pr) in ranked:
            visited.add(st_tup)
            beam.append((st_tup, pr))
    return None


# ---------------------------------------------------------------------------
# Training & Live Execution of LiveNeuralController
# ---------------------------------------------------------------------------
def train_live_controller(
    num_ops: int,
    traces: list[list[tuple[State, int]]],
    *,
    seed: int = 42,
    max_epochs: int = 450,
) -> tuple[LiveNeuralController, float]:
    """Train LiveNeuralController ONLY on self-discovered mental traces."""
    torch.manual_seed(seed)
    ctrl = LiveNeuralController(num_ops=num_ops, hidden=48)
    opt = torch.optim.Adam(ctrl.parameters(), lr=0.015)
    ce = nn.CrossEntropyLoss()
    eye_act = torch.eye(num_ops + 1, dtype=torch.float32)

    loss_val = 0.0
    for epoch in range(max_epochs):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        total_steps = 0
        correct = 0

        for trace in traces:
            h = torch.zeros(1, ctrl.hidden_size, dtype=torch.float32)
            prev_act = ctrl.start_token
            for (x, y), target_act in trace:
                xy_t = torch.tensor([[x / CTRL_SCALE, y / CTRL_SCALE]], dtype=torch.float32)
                pa_t = eye_act[prev_act].unsqueeze(0)
                logits, h = ctrl.step_forward(xy_t, pa_t, h)
                total_loss = total_loss + ce(logits, torch.tensor([target_act], dtype=torch.long))
                if int(logits.argmax(dim=-1).item()) == target_act:
                    correct += 1
                total_steps += 1
                prev_act = target_act

        avg_loss = total_loss / max(1, total_steps)
        avg_loss.backward()
        opt.step()
        loss_val = avg_loss.item()

        if epoch >= 80 and correct == total_steps and loss_val < 0.002:
            break

    return ctrl, loss_val


@torch.no_grad()
def execute_live_controller(
    vm: OpaqueRegisterVM,
    ctrl: LiveNeuralController,
    start: State,
    *,
    max_steps: int = MAX_EXEC_STEPS,
) -> tuple[State, list[tuple[State, int]]]:
    """Run LiveNeuralController awake step-by-step on the real VM until HALT or safety cap."""
    eye_act = torch.eye(ctrl.num_ops + 1, dtype=torch.float32)
    h = torch.zeros(1, ctrl.hidden_size, dtype=torch.float32)
    prev_act = ctrl.start_token
    cur = start
    history: list[tuple[State, int]] = []

    for _ in range(max_steps):
        xy_t = torch.tensor([[cur[0] / CTRL_SCALE, cur[1] / CTRL_SCALE]], dtype=torch.float32)
        pa_t = eye_act[prev_act].unsqueeze(0)
        logits, h = ctrl.step_forward(xy_t, pa_t, h)
        act = int(logits.argmax(dim=-1).item())
        history.append((cur, act))
        if act == ctrl.halt_id:
            break
        ok, nx, ny = vm.step_op(act, cur[0], cur[1])
        if not ok:
            break
        cur = (nx, ny)
        prev_act = act

    return cur, history


def eval_flat_program(
    vm: OpaqueRegisterVM, prog: list[int] | None, examples: list[Example]
) -> tuple[int, int]:
    if prog is None:
        return 0, len(examples)
    correct = 0
    for inp, tgt in examples:
        cx, cy = inp
        ok = True
        for op in prog:
            ok, cx, cy = vm.step_op(op, cx, cy)
            if not ok:
                break
        if ok and (cx, cy) == tgt:
            correct += 1
    return correct, len(examples)


def eval_live_controller(
    vm: OpaqueRegisterVM,
    ctrl: LiveNeuralController,
    examples: list[Example],
) -> tuple[int, int, list[tuple[State, State, State, list[tuple[State, int]]]]]:
    correct = 0
    records: list[tuple[State, State, State, list[tuple[State, int]]]] = []
    for inp, tgt in examples:
        out, hist = execute_live_controller(vm, ctrl, inp)
        if out == tgt:
            correct += 1
        records.append((inp, tgt, out, hist))
    return correct, len(examples), records


# ---------------------------------------------------------------------------
# Benchmark Tasks & Main Runner
# ---------------------------------------------------------------------------
@dataclass
class ControlFlowTask:
    name: str
    description: str
    train: list[Example]
    held_out: list[Example]
    trace_indices: tuple[int, ...]


def format_trace(vm: OpaqueRegisterVM, hist: list[tuple[State, int]], final_state: State) -> str:
    parts = [f"{st} --[{vm.decode_op(op)}]-->" for st, op in hist]
    if hist and hist[-1][1] == vm.num_ops():
        parts[-1] = f"{hist[-1][0]} --[HALT]"
        return " ".join(parts)
    return " ".join(parts) + f" {final_state} [MAX_STEPS]"


def main() -> None:
    t0 = time.perf_counter()

    tasks = [
        ControlFlowTask(
            name="Task 1: abs_x (Branching)",
            description="(x, y) -> (|x|, y)",
            train=[
                ((-8, 1), (8, 1)),
                ((-5, -2), (5, -2)),
                ((-3, 4), (3, 4)),
                ((-1, 0), (1, 0)),
                ((0, 3), (0, 3)),
                ((1, -4), (1, -4)),
                ((4, 2), (4, 2)),
                ((7, -1), (7, -1)),
            ],
            held_out=[
                ((-9, 2), (9, 2)),
                ((-6, -3), (6, -3)),
                ((-2, 5), (2, 5)),
                ((2, -2), (2, -2)),
                ((6, 1), (6, 1)),
                ((8, -5), (8, -5)),
            ],
            trace_indices=(0, 3, 5),
        ),
        ControlFlowTask(
            name="Task 2: max_min_xy (Relational)",
            description="(x, y) -> (max(x, y), min(x, y))",
            train=[
                ((-4, 5), (5, -4)),
                ((1, 6), (6, 1)),
                ((3, 4), (4, 3)),
                ((-6, -2), (-2, -6)),
                ((2, 2), (2, 2)),
                ((-1, -1), (-1, -1)),
                ((5, 2), (5, 2)),
                ((8, -3), (8, -3)),
                ((4, 3), (4, 3)),
                ((-2, -7), (-2, -7)),
            ],
            held_out=[
                ((-5, 3), (3, -5)),
                ((0, 7), (7, 0)),
                ((2, 9), (9, 2)),
                ((7, 1), (7, 1)),
                ((3, -4), (3, -4)),
                ((5, 5), (5, 5)),
            ],
            trace_indices=(0, 2, 3),
        ),
        ControlFlowTask(
            name="Task 3: add_loop (Looping)",
            description="(x, y) -> (x + y, 0) for y >= 0",
            train=[
                ((2, 0), (2, 0)),
                ((-3, 0), (-3, 0)),
                ((1, 1), (2, 1 - 1)),
                ((4, 1), (5, 0)),
                ((-2, 2), (0, 0)),
                ((3, 2), (5, 0)),
                ((0, 3), (3, 0)),
                ((-4, 3), (-1, 0)),
                ((2, 4), (6, 0)),
                ((-1, 4), (3, 0)),
            ],
            held_out=[
                ((5, 0), (5, 0)),
                ((-2, 5), (3, 0)),
                ((3, 5), (8, 0)),
                ((1, 6), (7, 0)),
                ((-3, 6), (3, 0)),
                ((2, 7), (9, 0)),
            ],
            trace_indices=(0, 2, 5),
        ),
    ]

    # Step 1: Probe opaque VM once and train TinyWorldModel to <0.04 integer error.
    vm_shared = OpaqueRegisterVM(seed=42)
    wm_learner = WorldModelLearner(vm_shared, seed=42)
    wm_probe_calls, wm_loss, wm_err = wm_learner.probe_anchors()
    world_model = wm_learner.model
    dummy_ctrl = LiveNeuralController(num_ops=vm_shared.num_ops(), hidden=48)

    wm_params = world_model.param_count()
    ctrl_params = dummy_ctrl.param_count()
    print("=" * 94)
    print(
        f"Model Parameters: TinyWorldModel = {wm_params:,} | "
        f"LiveNeuralController (GRUCell) = {ctrl_params:,} | "
        f"Total = {wm_params + ctrl_params:,}"
    )
    print(
        f"WorldModel Probe: {wm_probe_calls} real VM calls -> "
        f"loss={wm_loss:.5f}, max_int_err={wm_err}"
    )
    print("=" * 94)

    summary_rows: list[tuple[str, str, str, str, int]] = []

    for task_idx, task in enumerate(tasks):
        print(f"\n--- {task.name}: {task.description} ---")

        # A) Flat Sequence Core baseline (attempts 1 static op sequence across all train examples)
        vm_flat = OpaqueRegisterVM(seed=42)
        flat_prog = mental_search_flat_sequence(world_model, task.train)
        f_tr_ok, f_tr_n = eval_flat_program(vm_flat, flat_prog, task.train)
        f_te_ok, f_te_n = eval_flat_program(vm_flat, flat_prog, task.held_out)
        flat_real_calls = wm_probe_calls + vm_flat.calls
        summary_rows.append(
            (
                task.name,
                "Flat Sequence Core",
                f"{f_tr_ok}/{f_tr_n} ({100 * f_tr_ok / f_tr_n:.0f}%)",
                f"{f_te_ok}/{f_te_n} ({100 * f_te_ok / f_te_n:.0f}%)",
                flat_real_calls,
            )
        )

        # B) Live Neural Controller:
        #    1. Discover consistent per-example mental traces inside TinyWorldModel
        #       and verify on real VM (retraining TinyWorldModel on any Boundary #1 surprise).
        vm_live = OpaqueRegisterVM(seed=42)
        traces = wm_learner.verify_and_refine_traces(vm_live, task.train)

        #    2. Train LiveNeuralController purely on self-discovered mental traces.
        ctrl, ctrl_loss = train_live_controller(
            vm_shared.num_ops(), traces, seed=42 + task_idx
        )

        #    3. Evaluate awake step-by-step on real VM (train + held-out).
        l_tr_ok, l_tr_n, _ = eval_live_controller(vm_live, ctrl, task.train)
        l_te_ok, l_te_n, held_records = eval_live_controller(vm_live, ctrl, task.held_out)
        live_real_calls = wm_probe_calls + vm_live.calls

        print(
            f"  Self-discovered {len(traces)} mental traces (0 real calls) -> "
            f"GRU trained (loss={ctrl_loss:.4f})"
        )
        print("  Live held-out execution traces:")
        for r_idx in task.trace_indices:
            inp, tgt, out, hist = held_records[r_idx]
            status = "PASS" if out == tgt else f"FAIL (got {out})"
            print(f"    Input {inp} -> Target {tgt} [{status}]: {format_trace(vm_live, hist, out)}")

        summary_rows.append(
            (
                task.name,
                "Live Neural Controller",
                f"{l_tr_ok}/{l_tr_n} ({100 * l_tr_ok / l_tr_n:.0f}%)",
                f"{l_te_ok}/{l_te_n} ({100 * l_te_ok / l_te_n:.0f}%)",
                live_real_calls,
            )
        )

    elapsed = time.perf_counter() - t0
    print()
    print("=" * 94)
    print(f"SUMMARY TABLE (Emergent Branching & Looping | Total runtime: {elapsed:.2f}s)")
    print("=" * 94)
    header = (
        f"{'Task':<31} | {'Agent':<22} | {'Train Acc':<12} | "
        f"{'Held-Out Acc':<12} | {'Real Calls':>10}"
    )
    print(header)
    print("-" * len(header))
    for t_name, a_name, tr_s, te_s, calls in summary_rows:
        print(f"{t_name:<31} | {a_name:<22} | {tr_s:<12} | {te_s:<12} | {calls:>10}")


if __name__ == "__main__":
    main()
