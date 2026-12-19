"""Minimal standalone test of Pure Neural 3-Primitive Core (Boundary, Persistence, Probing)
+ Recursive Function Abstraction on Program Synthesis (ZERO Transformers, ZERO hardcoded opcodes).

Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

State = tuple[int, int]
TestCase = tuple[State, State]
BOUND = 64
SCALE = float(BOUND)
MAX_OPS = 12
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the per-task real interpreter budget."""


# ---------------------------------------------------------------------------
# 1. Strictly Encapsulated Mystery Interpreter (OpaqueCodeEnv)
# ---------------------------------------------------------------------------
class OpaqueCodeEnv:
    """2-register bounded integer machine (x, y) in [-64, 64]^2 with shuffled opaque op IDs
    and support for registering learned recursive functions FN_0, FN_1, ...
    """

    def __init__(self, *, seed: int = 42, budget: int = BUDGET) -> None:
        self.budget = budget
        self.calls = 0

        # 7 primitive instructions shuffled deterministically into opaque IDs 0..6.
        primitives: list[tuple[str, object]] = [
            ("x = x + 1", lambda x, y: (x + 1, y)),
            ("x = x - 1", lambda x, y: (x - 1, y)),
            ("x = x * 2", lambda x, y: (x * 2, y)),
            ("y = y + 1", lambda x, y: (x, y + 1)),
            ("x = x + y", lambda x, y: (x + y, y)),
            ("y = x", lambda x, y: (x, x)),
            ("swap(x, y)", lambda x, y: (y, x)),
        ]
        rng = random.Random(seed)
        rng.shuffle(primitives)

        self._prim_names: list[str] = [name for name, _ in primitives]
        self._prim_fns: list[object] = [fn for _, fn in primitives]
        # Registered recursive functions: op_id -> (fn_name, op_sequence)
        self._functions: dict[int, tuple[str, list[int]]] = {}

    def reset_call_budget(self, budget: int = BUDGET) -> None:
        self.calls = 0
        self.budget = budget

    def num_ops(self) -> int:
        return len(self._prim_fns) + len(self._functions)

    def register_function(self, op_ids: list[int], name: str | None = None) -> int:
        new_id = self.num_ops()
        if new_id >= MAX_OPS:
            raise ValueError(f"Exceeded MAX_OPS={MAX_OPS}")
        fn_name = name if name is not None else f"FN_{len(self._functions)}"
        self._functions[new_id] = (fn_name, list(op_ids))
        return new_id

    def _exec_internal(self, op_id: int, x: int, y: int) -> tuple[bool, int, int]:
        if op_id < 0 or op_id >= self.num_ops():
            return False, x, y
        if op_id < len(self._prim_fns):
            fn = self._prim_fns[op_id]
            nx, ny = fn(x, y)  # type: ignore[operator]
            if nx < -BOUND or nx > BOUND or ny < -BOUND or ny > BOUND:
                return False, x, y
            return True, nx, ny
        _, body = self._functions[op_id]
        cx, cy = x, y
        for sub_op in body:
            ok, cx, cy = self._exec_internal(sub_op, cx, cy)
            if not ok:
                return False, x, y
        return True, cx, cy

    def step_op(self, op_id: int, x: int, y: int) -> tuple[bool, int, int]:
        if self.calls >= self.budget:
            raise BudgetExhausted()
        self.calls += 1
        return self._exec_internal(op_id, x, y)

    def run_program(
        self, op_ids: list[int], inputs: list[State]
    ) -> tuple[bool, list[State]]:
        outputs: list[State] = []
        for x0, y0 in inputs:
            cx, cy = x0, y0
            for op in op_ids:
                ok, cx, cy = self.step_op(op, cx, cy)
                if not ok:
                    return False, outputs
            outputs.append((cx, cy))
        return True, outputs

    # Display-only helper (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        if op_id < len(self._prim_names):
            return self._prim_names[op_id]
        fn_name, _ = self._functions[op_id]
        return f"x, y = {fn_name}(x, y)"

    def decode_program(self, op_ids: list[int]) -> str:
        if not op_ids:
            return "pass"
        return "; ".join(self.decode_op(op) for op in op_ids)


@dataclass
class TaskSpec:
    name: str
    description: str
    train: list[TestCase]
    held_out: list[TestCase]


@dataclass
class TaskResult:
    solved: bool
    generalized: bool
    real_calls: int
    mental_nodes: int
    program: list[int]
    decoded: str


def verify_on_tests(env: OpaqueCodeEnv, program: list[int], tests: list[TestCase]) -> bool:
    """Verify a synthesized program without consuming the agent's search budget."""
    saved_calls, saved_budget = env.calls, env.budget
    env.calls = 0
    env.budget = max(1000, len(program) * len(tests) + 10)
    try:
        inputs = [inp for inp, _ in tests]
        targets = [tgt for _, tgt in tests]
        ok, outs = env.run_program(program, inputs)
        return ok and outs == targets
    finally:
        env.calls, env.budget = saved_calls, saved_budget


# ---------------------------------------------------------------------------
# Agent A: Brute-Force Program BFS (raw primitives only)
# ---------------------------------------------------------------------------
def solve_bfs(task: TaskSpec, *, seed: int = 42, budget: int = BUDGET) -> TaskResult:
    env = OpaqueCodeEnv(seed=seed, budget=budget)
    n_ops = env.num_ops()
    inputs = [inp for inp, _ in task.train]
    targets = [tgt for _, tgt in task.train]

    if inputs == targets:
        gen = verify_on_tests(env, [], task.held_out)
        return TaskResult(True, gen, env.calls, 0, [], "pass")

    # Incremental BFS over multi-test state tuples to avoid re-running prefixes.
    visited: set[tuple[State, ...]] = {tuple(inputs)}
    queue: deque[tuple[list[State], list[int]]] = deque([(inputs, [])])

    try:
        while queue:
            cur_states, prog = queue.popleft()
            for op in range(n_ops):
                nxt_states: list[State] = []
                all_ok = True
                for cx, cy in cur_states:
                    ok, nx, ny = env.step_op(op, cx, cy)
                    if not ok:
                        all_ok = False
                        break
                    nxt_states.append((nx, ny))
                if not all_ok:
                    continue
                nxt_prog = prog + [op]
                if nxt_states == targets:
                    gen = verify_on_tests(env, nxt_prog, task.held_out)
                    return TaskResult(
                        True, gen, env.calls, 0, nxt_prog, env.decode_program(nxt_prog)
                    )
                key = tuple(nxt_states)
                if key not in visited:
                    visited.add(key)
                    queue.append((nxt_states, nxt_prog))
    except BudgetExhausted:
        return TaskResult(False, False, env.calls, 0, [], "-")

    return TaskResult(False, False, env.calls, 0, [], "-")


# ---------------------------------------------------------------------------
# Networks 1 & 2: TinyWorldModel + TinyNeuralPlanner (Pre-allocated MAX_OPS)
# ---------------------------------------------------------------------------
class TinyWorldModel(nn.Module):
    """2-layer 64-unit MLP: (norm_x, norm_y, op_onehot[MAX_OPS]) -> (ok_logit, dx, dy)."""

    def __init__(self, max_ops: int = MAX_OPS, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(2 + max_ops, hidden),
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


class TinyNeuralPlanner(nn.Module):
    """2-layer 64-unit MLP: (norm_cur, norm_target_delta) -> (op_logits[MAX_OPS], pred_dist)."""

    def __init__(self, max_ops: int = MAX_OPS, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.op_head = nn.Linear(hidden, max_ops)
        self.dist_head = nn.Linear(hidden, 1)

    def forward(
        self, norm_cur: torch.Tensor, norm_delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([norm_cur, norm_delta], dim=-1))
        return self.op_head(h), self.dist_head(h).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Agents B & C: Pure Neural 3-Primitive Core (Flat vs. Recursive Abstraction)
# ---------------------------------------------------------------------------
class NeuralCodeSynthCore:
    """Pure neural 3-primitive program synthesizer with optional recursive function abstraction."""

    PROBE_ANCHORS: tuple[State, ...] = (
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 3),
        (5, -2),
        (-3, 4),
    )

    def __init__(
        self,
        env: OpaqueCodeEnv,
        *,
        allow_recursion: bool,
        trace: bool = False,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.env = env
        self.allow_recursion = allow_recursion
        self.trace = trace

        self.world_model = TinyWorldModel(MAX_OPS, hidden=64)
        self.world_opt = torch.optim.Adam(self.world_model.parameters(), lr=0.01)

        self.planner = TinyNeuralPlanner(MAX_OPS, hidden=64)
        self.planner_opt = torch.optim.Adam(self.planner.parameters(), lr=0.012)

        self._eye_ops = torch.eye(MAX_OPS, dtype=torch.float32)

        # Replay buffer: (x, y, op_id) -> (ok, nx, ny)
        self.replay: dict[tuple[int, int, int], tuple[bool, int, int]] = {}
        # Track which ops have been probed on anchors at least once.
        self.probed_ops: set[int] = set()
        # Hindsight dataset: (cur_state, goal_state) -> (best_dist, best_op)
        self.hindsight: dict[tuple[State, State], tuple[int, int]] = {}

        self.world_trained = False
        self.planner_trained = False

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _real_step(self, op_id: int, x: int, y: int) -> tuple[bool, int, int]:
        ok, nx, ny = self.env.step_op(op_id, x, y)
        self.replay[(x, y, op_id)] = (ok, nx, ny)
        if ok and (nx, ny) != (x, y):
            prev = self.hindsight.get(((x, y), (nx, ny)))
            if prev is None or 1 < prev[0]:
                self.hindsight[((x, y), (nx, ny))] = (1, op_id)
        return ok, nx, ny

    def _probe_ops(self, op_ids: list[int], extra_states: list[State] | None = None) -> int:
        """Probe specified op IDs on diverse anchor states so TinyWorldModel learns them."""
        states = list(self.PROBE_ANCHORS)
        if extra_states:
            for st in extra_states:
                if st not in states:
                    states.append(st)
        count = 0
        for op in op_ids:
            for x, y in states:
                if (x, y, op) not in self.replay:
                    self._real_step(op, x, y)
                    count += 1
            self.probed_ops.add(op)
        return count

    def _train_world_model(self, max_epochs: int = 350) -> tuple[float, int]:
        if not self.replay:
            return 0.0, 0

        s_rows: list[list[float]] = []
        op_ids: list[int] = []
        ok_rows: list[float] = []
        d_rows: list[list[float]] = []
        real_xy: list[tuple[int, int, int, int]] = []

        for (x, y, op), (ok, nx, ny) in self.replay.items():
            s_rows.append([x / SCALE, y / SCALE])
            op_ids.append(op)
            ok_rows.append(1.0 if ok else 0.0)
            d_rows.append([(nx - x) / SCALE, (ny - y) / SCALE])
            real_xy.append((x, y, nx, ny))

        s_t = torch.tensor(s_rows, dtype=torch.float32)
        op_t = self._eye_ops[op_ids]
        ok_t = torch.tensor(ok_rows, dtype=torch.float32)
        d_t = torch.tensor(d_rows, dtype=torch.float32)
        ok_mask = ok_t > 0.5

        bce_ok = nn.BCEWithLogitsLoss()
        mse_delta = nn.MSELoss()

        loss_val = 0.0
        max_int_err = 999
        for epoch in range(max_epochs):
            self.world_opt.zero_grad()
            ok_logits, pred_d = self.world_model(s_t, op_t)
            loss_ok = bce_ok(ok_logits, ok_t)
            loss_d = (
                120.0 * mse_delta(pred_d[ok_mask], d_t[ok_mask])
                if ok_mask.any()
                else torch.tensor(0.0)
            )
            loss = loss_ok + loss_d
            loss.backward()
            self.world_opt.step()
            loss_val = loss.item()

            if epoch >= 20 and epoch % 10 == 0 and ok_mask.any():
                with torch.no_grad():
                    err_x = ((pred_d[ok_mask, 0] - d_t[ok_mask, 0]) * SCALE).abs().max().item()
                    err_y = ((pred_d[ok_mask, 1] - d_t[ok_mask, 1]) * SCALE).abs().max().item()
                    max_int_err = int(round(max(err_x, err_y)))
                    ok_acc = ((ok_logits >= 0.0) == ok_mask).all().item()
                if max_int_err == 0 and ok_acc and loss_val < 0.05:
                    break

        self.world_trained = True
        return loss_val, max_int_err

    @torch.no_grad()
    def _generate_mental_hindsight(
        self,
        seed_states: list[State],
        *,
        num_rollouts: int = 80,
        rollout_len: int = 5,
    ) -> int:
        """Roll out trajectories inside TinyWorldModel to generate multi-step hindsight
        training pairs (s_i, s_j) -> (op_i, j - i) for TinyNeuralPlanner (0 real calls).
        """
        if not self.world_trained:
            return 0
        n_active = self.env.num_ops()
        eye_active = self._eye_ops[:n_active]
        added = 0

        for _ in range(num_rollouts):
            cur = self.rng.choice(seed_states)
            states: list[State] = [cur]
            ops: list[int] = []
            seen = {cur}
            for _step in range(rollout_len):
                s_batch = torch.tensor(
                    [cur[0] / SCALE, cur[1] / SCALE], dtype=torch.float32
                ).unsqueeze(0).expand(n_active, -1)
                ok_logits, pred_d = self.world_model(s_batch, eye_active)
                ok_probs = torch.sigmoid(ok_logits).tolist()
                d_vals = pred_d.tolist()

                valid_moves: list[tuple[int, State]] = []
                for op in range(n_active):
                    if ok_probs[op] < 0.70:
                        continue
                    nx = cur[0] + int(round(d_vals[op][0] * SCALE))
                    ny = cur[1] + int(round(d_vals[op][1] * SCALE))
                    if -BOUND <= nx <= BOUND and -BOUND <= ny <= BOUND and (nx, ny) not in seen:
                        valid_moves.append((op, (nx, ny)))
                if not valid_moves:
                    break
                # Slight preference for higher op IDs (newly abstracted recursive functions).
                if self.allow_recursion and any(op >= 7 for op, _ in valid_moves) and self.rng.random() < 0.55:
                    fn_moves = [m for m in valid_moves if m[0] >= 7]
                    op, nxt = self.rng.choice(fn_moves)
                else:
                    op, nxt = self.rng.choice(valid_moves)
                ops.append(op)
                states.append(nxt)
                seen.add(nxt)
                cur = nxt

            for i in range(len(ops)):
                for j in range(i + 1, len(states)):
                    dist = j - i
                    key = (states[i], states[j])
                    prev = self.hindsight.get(key)
                    if prev is None or dist < prev[0]:
                        self.hindsight[key] = (dist, ops[i])
                        added += 1
        return added

    def _train_planner(self, max_epochs: int = 120, target_loss: float = 0.20) -> float:
        if not self.hindsight:
            return 0.0
        n_active = self.env.num_ops()
        items = list(self.hindsight.items())
        if len(items) > 1800:
            items = self.rng.sample(items, 1800)

        cur_rows = [[s[0] / SCALE, s[1] / SCALE] for (s, _), _ in items]
        del_rows = [[(g[0] - s[0]) / SCALE, (g[1] - s[1]) / SCALE] for (s, g), _ in items]
        op_targets = [op for _, (_, op) in items]
        dist_targets = [float(dist) for _, (dist, _) in items]

        cur_t = torch.tensor(cur_rows, dtype=torch.float32)
        del_t = torch.tensor(del_rows, dtype=torch.float32)
        op_t = torch.tensor(op_targets, dtype=torch.long)
        dist_t = torch.tensor(dist_targets, dtype=torch.float32)

        # Self-consistency anchors: zero delta -> distance 0.
        anc_s = torch.tensor(
            [[x / SCALE, y / SCALE] for x, y in self.PROBE_ANCHORS], dtype=torch.float32
        )
        anc_z = torch.zeros_like(anc_s)
        anc_d = torch.zeros(len(self.PROBE_ANCHORS), dtype=torch.float32)

        ce_loss = nn.CrossEntropyLoss()
        huber = nn.SmoothL1Loss()

        loss_val = 0.0
        for _ in range(max_epochs):
            self.planner_opt.zero_grad()
            logits, d_pred = self.planner(cur_t, del_t)
            # Mask inactive op slots before cross-entropy.
            active_logits = logits[:, :n_active]
            _, d_anc = self.planner(anc_s, anc_z)
            loss = (
                ce_loss(active_logits, op_t)
                + 0.4 * huber(d_pred, dist_t)
                + 0.4 * huber(d_anc, anc_d)
            )
            loss.backward()
            self.planner_opt.step()
            loss_val = loss.item()
            if loss_val < target_loss:
                break

        self.planner_trained = True
        return loss_val

    @torch.no_grad()
    def _plan_in_imagination(
        self,
        train_tests: list[TestCase],
        *,
        beam_width: int = 12,
        top_k: int = 5,
        max_depth: int = 8,
    ) -> tuple[list[int] | None, int]:
        """Multi-test-case neural-guided mental beam search strictly inside TinyWorldModel."""
        if not self.world_trained or not self.planner_trained:
            return None, 0

        n_active = self.env.num_ops()
        inputs = tuple(inp for inp, _ in train_tests)
        targets = tuple(tgt for _, tgt in train_tests)
        n_tests = len(inputs)
        if inputs == targets:
            return [], 0

        beam: list[tuple[tuple[State, ...], list[int]]] = [(inputs, [])]
        visited: set[tuple[State, ...]] = {inputs}
        mental_nodes = 0

        for _depth in range(max_depth):
            if not beam:
                break

            b_size = len(beam)
            # 1. Batched TinyNeuralPlanner query across all (beam_idx, test_idx) pairs.
            p_cur: list[list[float]] = []
            p_del: list[list[float]] = []
            for states_tup, _ in beam:
                for m in range(n_tests):
                    cx, cy = states_tup[m]
                    tx, ty = targets[m]
                    p_cur.append([cx / SCALE, cy / SCALE])
                    p_del.append([(tx - cx) / SCALE, (ty - cy) / SCALE])

            logits_flat, _ = self.planner(
                torch.tensor(p_cur, dtype=torch.float32),
                torch.tensor(p_del, dtype=torch.float32),
            )
            # Mean op_logits across all training tests, masking inactive op slots.
            mean_logits = logits_flat[:, :n_active].view(b_size, n_tests, n_active).mean(dim=1)
            k_eff = min(top_k, n_active)
            top_ops_batch = torch.topk(mean_logits, k=k_eff, dim=-1).indices.tolist()

            # 2. Batched TinyWorldModel rollout for selected (beam_idx, top_op, test_idx).
            wm_s: list[list[float]] = []
            wm_op: list[int] = []
            meta: list[tuple[int, int]] = []  # (beam_idx, op_id)
            for b_idx, (states_tup, _) in enumerate(beam):
                for op in top_ops_batch[b_idx]:
                    meta.append((b_idx, op))
                    for cx, cy in states_tup:
                        wm_s.append([cx / SCALE, cy / SCALE])
                        wm_op.append(op)

            if not wm_s:
                break

            ok_logits, pred_d = self.world_model(
                torch.tensor(wm_s, dtype=torch.float32),
                self._eye_ops[wm_op],
            )
            ok_probs = torch.sigmoid(ok_logits).view(len(meta), n_tests).tolist()
            d_vals = pred_d.view(len(meta), n_tests, 2).tolist()
            mental_nodes += len(meta)

            candidates: dict[tuple[State, ...], list[int]] = {}
            for m_idx, (b_idx, op) in enumerate(meta):
                states_tup, path = beam[b_idx]
                nxt_list: list[State] = []
                all_ok = True
                for t_idx in range(n_tests):
                    if ok_probs[m_idx][t_idx] < 0.50:
                        all_ok = False
                        break
                    cx, cy = states_tup[t_idx]
                    nx = cx + int(round(d_vals[m_idx][t_idx][0] * SCALE))
                    ny = cy + int(round(d_vals[m_idx][t_idx][1] * SCALE))
                    if nx < -BOUND or nx > BOUND or ny < -BOUND or ny > BOUND:
                        all_ok = False
                        break
                    nxt_list.append((nx, ny))
                if not all_ok:
                    continue
                nxt_tup = tuple(nxt_list)
                if nxt_tup == states_tup or nxt_tup in visited:
                    continue
                nxt_path = path + [op]
                if nxt_tup == targets:
                    return nxt_path, mental_nodes
                if nxt_tup not in candidates:
                    candidates[nxt_tup] = nxt_path

            if not candidates:
                break

            # 3. Rank candidate tuples by mean TinyNeuralPlanner pred_dist across all tests.
            cand_list = list(candidates.items())
            c_cur: list[list[float]] = []
            c_del: list[list[float]] = []
            for states_tup, _ in cand_list:
                for m in range(n_tests):
                    cx, cy = states_tup[m]
                    tx, ty = targets[m]
                    c_cur.append([cx / SCALE, cy / SCALE])
                    c_del.append([(tx - cx) / SCALE, (ty - cy) / SCALE])

            _, d_flat = self.planner(
                torch.tensor(c_cur, dtype=torch.float32),
                torch.tensor(c_del, dtype=torch.float32),
            )
            mean_dists = d_flat.view(len(cand_list), n_tests).mean(dim=1).tolist()

            ranked = sorted(range(len(cand_list)), key=lambda i: mean_dists[i])[:beam_width]
            beam = []
            for idx in ranked:
                st_cand, p_cand = cand_list[idx]
                visited.add(st_cand)
                beam.append((st_cand, p_cand))

        return None, mental_nodes

    def solve_task(self, task: TaskSpec) -> TaskResult:
        self.env.reset_call_budget(BUDGET)
        inputs = [inp for inp, _ in task.train]
        targets = [tgt for _, tgt in task.train]
        seed_states = list(dict.fromkeys(list(self.PROBE_ANCHORS) + inputs))
        total_mental_nodes = 0

        self._log("=" * 84)
        self._log(f"TASK: {task.name}  ({task.description})")
        self._log(f"  Active ops: {self.env.num_ops()} (0..{self.env.num_ops() - 1})")
        self._log("=" * 84)

        try:
            # 1. Probe any unprobed ops (cold start primitives or newly registered FN_k).
            unprobed = [op for op in range(self.env.num_ops()) if op not in self.probed_ops]
            if unprobed:
                used = self._probe_ops(unprobed)
                w_loss, max_err = self._train_world_model()
                added = self._generate_mental_hindsight(seed_states, num_rollouts=90, rollout_len=5)
                p_loss = self._train_planner()
                self._log(
                    f"  [Probe] Probed ops {unprobed} ({used} real calls) -> "
                    f"WorldModel loss={w_loss:.4f} (max_int_err={max_err}), "
                    f"Planner loss={p_loss:.4f} (+{added} hindsight)"
                )
            else:
                # Refresh hindsight rollouts around this task's inputs (0 real calls).
                added = self._generate_mental_hindsight(seed_states, num_rollouts=80, rollout_len=5)
                p_loss = self._train_planner()
                self._log(
                    f"  [Mental Refresh] Generated +{added} hindsight pairs around task inputs "
                    f"(Planner loss={p_loss:.4f}, 0 real calls)"
                )

            for round_num in range(1, 16):
                plan, nodes = self._plan_in_imagination(
                    task.train, beam_width=12, top_k=5, max_depth=8
                )
                total_mental_nodes += nodes

                if plan is not None:
                    self._log(
                        f"  [Round #{round_num}] Mental Beam Search found {len(plan)}-op program "
                        f"{plan} ({nodes} mental nodes, 0 real calls)"
                    )
                    # Verify on real interpreter step-by-step to catch any Boundary #1 contradiction.
                    all_match = True
                    contradiction_found = False
                    for t_idx, (inp, tgt) in enumerate(task.train):
                        cx, cy = inp
                        for op in plan:
                            # Compare TinyWorldModel prediction vs real step_op.
                            with torch.no_grad():
                                s_t = torch.tensor([[cx / SCALE, cy / SCALE]], dtype=torch.float32)
                                ok_l, d_p = self.world_model(s_t, self._eye_ops[op].unsqueeze(0))
                                pred_ok = torch.sigmoid(ok_l).item() >= 0.5
                                pred_nx = cx + int(round(d_p[0, 0].item() * SCALE))
                                pred_ny = cy + int(round(d_p[0, 1].item() * SCALE))

                            real_ok, real_nx, real_ny = self._real_step(op, cx, cy)
                            if real_ok != pred_ok or (real_ok and (real_nx, real_ny) != (pred_nx, pred_ny)):
                                self._log(
                                    f"    ! [Boundary #1 Contradiction] test #{t_idx + 1} op #{op} "
                                    f"on ({cx},{cy}): predicted ({pred_nx},{pred_ny}, ok={pred_ok}), "
                                    f"real ({real_nx},{real_ny}, ok={real_ok}) -> retraining online."
                                )
                                contradiction_found = True
                                all_match = False
                                break
                            if not real_ok:
                                all_match = False
                                break
                            cx, cy = real_nx, real_ny
                        if not all_match or (cx, cy) != tgt:
                            all_match = False
                            break

                    if all_match:
                        decoded = self.env.decode_program(plan)
                        gen = verify_on_tests(self.env, plan, task.held_out)
                        self._log(
                            f"  => SOLVED! Verified on all train tests | Held-out generalization: "
                            f"{'PASS' if gen else 'FAIL'}"
                        )
                        self._log(f"     Decoded program ({len(plan)} ops): {decoded}")
                        if self.allow_recursion:
                            fn_id = self.env.register_function(plan)
                            fn_name = f"FN_{fn_id - 7}"
                            self._log(
                                f"  [Recursive Abstraction] Saved '{decoded}' as {fn_name} (op #{fn_id})"
                            )
                        return TaskResult(
                            True, gen, self.env.calls, total_mental_nodes, plan, decoded
                        )

                    if contradiction_found:
                        w_loss, max_err = self._train_world_model()
                        added = self._generate_mental_hindsight(
                            seed_states, num_rollouts=70, rollout_len=5
                        )
                        p_loss = self._train_planner()
                        self._log(
                            f"    [Retrain] WorldModel loss={w_loss:.4f} (max_int_err={max_err}) | "
                            f"Planner loss={p_loss:.4f} (+{added} hindsight)"
                        )
                        continue

                # Imagination could not find a program yet: curiosity probe on real interpreter!
                cur = self.rng.choice(inputs)
                cur_steps = 0
                for _ in range(12):
                    # Prefer higher-index ops (including newly learned FN_k) + random exploration.
                    op = self.rng.randrange(self.env.num_ops())
                    ok, nx, ny = self._real_step(op, cur[0], cur[1])
                    cur_steps += 1
                    if ok:
                        cur = (nx, ny)
                        if cur not in seed_states:
                            seed_states.append(cur)
                w_loss, max_err = self._train_world_model()
                added = self._generate_mental_hindsight(seed_states, num_rollouts=90, rollout_len=6)
                p_loss = self._train_planner()
                self._log(
                    f"  [Round #{round_num}] Mental search stalled ({nodes} nodes); "
                    f"curiosity probed {cur_steps} real steps -> WM loss={w_loss:.4f}, "
                    f"Planner loss={p_loss:.4f} (+{added} hindsight)"
                )

        except BudgetExhausted:
            return TaskResult(False, False, self.env.calls, total_mental_nodes, [], "-")

        return TaskResult(False, False, self.env.calls, total_mental_nodes, [], "-")


def main() -> None:
    t0 = time.perf_counter()

    tasks = [
        TaskSpec(
            name="Task 1: double_plus_one",
            description="f(x, y) -> (2x + 1, y)",
            train=[((1, 0), (3, 0)), ((3, 0), (7, 0)), ((4, 2), (9, 2))],
            held_out=[((2, 5), (5, 5)), ((7, 1), (15, 1))],
        ),
        TaskSpec(
            name="Task 2: quad_plus_three",
            description="f(x, y) -> (4x + 3, y)",
            train=[((0, 1), (3, 1)), ((2, 0), (11, 0)), ((5, 3), (23, 3))],
            held_out=[((1, 4), (7, 4)), ((6, 2), (27, 2))],
        ),
        TaskSpec(
            name="Task 3: oct_plus_seven_and_save",
            description="f(x, y) -> (8x + 7, x)",
            train=[((0, 0), (7, 0)), ((1, 0), (15, 1)), ((3, 2), (31, 3))],
            held_out=[((2, 5), (23, 2)), ((5, 1), (47, 5))],
        ),
    ]

    # Instantiate agents
    env_flat = OpaqueCodeEnv(seed=42, budget=BUDGET)
    flat_core = NeuralCodeSynthCore(env_flat, allow_recursion=False, trace=False, seed=42)

    env_rec = OpaqueCodeEnv(seed=42, budget=BUDGET)
    rec_core = NeuralCodeSynthCore(env_rec, allow_recursion=True, trace=True, seed=42)

    print("=" * 94)
    print(
        f"TinyWorldModel = {rec_core.world_model.param_count():,} params | "
        f"TinyNeuralPlanner = {rec_core.planner.param_count():,} params "
        f"(total = {rec_core.world_model.param_count() + rec_core.planner.param_count():,} params, "
        f"MAX_OPS={MAX_OPS})"
    )
    print("=" * 94)
    print("RECURSIVE NEURAL 3-PRIMITIVE CORE TRACE (Tasks 1 -> 2 -> 3)\n")

    results: list[tuple[str, str, TaskResult]] = []
    for task in tasks:
        res_bfs = solve_bfs(task, seed=42, budget=BUDGET)
        res_flat = flat_core.solve_task(task)
        res_rec = rec_core.solve_task(task)
        results.append((task.name, "Brute-Force BFS", res_bfs))
        results.append((task.name, "Neural Core (Flat)", res_flat))
        results.append((task.name, "Neural Core + Recursion", res_rec))

    elapsed = time.perf_counter() - t0
    print()
    print("=" * 94)
    print(f"SUMMARY TABLE (Budget: {BUDGET} real calls/task | Total runtime: {elapsed:.2f}s)")
    print("=" * 94)
    header = (
        f"{'Task':<33} | {'Agent':<23} | {'Solved':<6} | {'Held-Out':<8} | "
        f"{'Real':>5} | {'Mental':>6} | {'Len':>3}"
    )
    print(header)
    print("-" * len(header))
    for task_name, agent_name, res in results:
        solved_s = "Y" if res.solved else "N"
        gen_s = "Y" if res.generalized else "N"
        len_s = str(len(res.program)) if res.solved else "-"
        print(
            f"{task_name:<33} | {agent_name:<23} | {solved_s:<6} | {gen_s:<8} | "
            f"{res.real_calls:>5} | {res.mental_nodes:>6} | {len_s:>3}"
        )

    print("\nDecoded Programs (Solved Runs):")
    for task_name, agent_name, res in results:
        if res.solved:
            print(f"  - {task_name:<33} | {agent_name:<23}: {res.decoded}")


if __name__ == "__main__":
    main()
