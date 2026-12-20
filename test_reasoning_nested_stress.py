"""Diagnostic stress test: applying the EXACT architecture from
test_reasoning_tool_invention.py (TinyWorldModel, TinyNeuralPlanner,
LiveNeuralController, MDL motif extractor, MAX_SEARCH_DEPTH=6) with ZERO new
architectural mechanisms to a true nested-loop task:

    multiply: (x, y, 0, 0) -> (x, 0, x * y, 0)

Goal: purely diagnostic — observe where and how the current system breaks on
a nested loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

State = tuple[int, int, int, int]  # (x, y, acc, tmp)
Example = tuple[State, State]
BOUND = 64
SCALE = 16.0
MAX_OPS = 12  # 6 primitive ops + up to 6 temporary working-memory tools
MAX_SEARCH_DEPTH = 6
MAX_EXEC_STEPS = 50


# ---------------------------------------------------------------------------
# 1. 4-Register Black-Box Opaque VM
# ---------------------------------------------------------------------------
class OpaqueRegisterVM4:
    """4-register bounded integer VM (x, y, acc, tmp) with 6 shuffled opaque
    primitives and temporary working-memory macro slots (WM_0, WM_1, ...).
    """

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
        self._wm_tools: dict[int, tuple[str, list[int]]] = {}

    def num_ops(self) -> int:
        return len(self._prim_fns) + len(self._wm_tools)

    def register_wm_tool(self, op_sequence: list[int]) -> int:
        new_id = self.num_ops()
        if new_id >= MAX_OPS:
            raise ValueError(f"Exceeded MAX_OPS={MAX_OPS}")
        name = f"WM_{len(self._wm_tools)}"
        self._wm_tools[new_id] = (name, list(op_sequence))
        return new_id

    def clear_wm_tools(self) -> None:
        self._wm_tools.clear()

    def _exec_internal(
        self, op_id: int, x: int, y: int, acc: int, tmp: int
    ) -> tuple[bool, int, int, int, int]:
        if op_id < 0 or op_id >= self.num_ops():
            return False, x, y, acc, tmp
        if op_id < len(self._prim_fns):
            nx, ny, nacc, ntmp = self._prim_fns[op_id](x, y, acc, tmp)  # type: ignore[operator]
            if (
                nx < 0 or nx > BOUND
                or ny < 0 or ny > BOUND
                or nacc < 0 or nacc > BOUND
                or ntmp < 0 or ntmp > BOUND
            ):
                return False, x, y, acc, tmp
            return True, nx, ny, nacc, ntmp
        _, body = self._wm_tools[op_id]
        cx, cy, cacc, ctmp = x, y, acc, tmp
        for sub_op in body:
            ok, cx, cy, cacc, ctmp = self._exec_internal(sub_op, cx, cy, cacc, ctmp)
            if not ok:
                return False, x, y, acc, tmp
        return True, cx, cy, cacc, ctmp

    def step_op(
        self, op_id: int, x: int, y: int, acc: int, tmp: int
    ) -> tuple[bool, int, int, int, int]:
        self.calls += 1
        return self._exec_internal(op_id, x, y, acc, tmp)

    # Display-only helpers (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        if op_id == MAX_OPS:
            return "HALT"
        if op_id < len(self._prim_names):
            return self._prim_names[op_id]
        if op_id in self._wm_tools:
            return self._wm_tools[op_id][0]
        return f"OP_{op_id}"

    def decode_sequence(self, op_ids: list[int]) -> str:
        return "; ".join(self.decode_op(op) for op in op_ids)

    def flatten_op(self, op_id: int) -> list[int]:
        if op_id < len(self._prim_fns):
            return [op_id]
        _, body = self._wm_tools[op_id]
        flat: list[int] = []
        for sub in body:
            flat.extend(self.flatten_op(sub))
        return flat

    def decode_wm_full(self, op_id: int) -> str:
        name, body = self._wm_tools[op_id]
        flat = self.flatten_op(op_id)
        return (
            f"{name} (op #{op_id}) = [{self.decode_sequence(body)}]  |  "
            f"flattened ({len(flat)} prims): [{self.decode_sequence(flat)}]"
        )


# ---------------------------------------------------------------------------
# 2. EXACT Networks from test_reasoning_tool_invention.py (adapted to 4 regs)
# ---------------------------------------------------------------------------
class TinyWorldModel(nn.Module):
    """Persistence (#2): (norm_state[4], op_onehot[MAX_OPS]) -> (ok_logit, delta[4])."""

    def __init__(self, max_ops: int = MAX_OPS, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(4 + max_ops, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.ok_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, 4)

    def forward(
        self, norm_state: torch.Tensor, op_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([norm_state, op_onehot], dim=-1))
        return self.ok_head(h).squeeze(-1), self.delta_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TinyNeuralPlanner(nn.Module):
    """Probing (#3): (norm_cur[4], norm_delta[4]) -> (op_logits[MAX_OPS], pred_dist)."""

    def __init__(self, max_ops: int = MAX_OPS, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(8, hidden),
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


class LiveNeuralController(nn.Module):
    """Boundary (#1) + Persistence (#2): Awake step-by-step GRUCell controller."""

    def __init__(self, max_ops: int = MAX_OPS, hidden: int = 48) -> None:
        super().__init__()
        self.max_ops = max_ops
        self.halt_id = max_ops
        self.start_token = max_ops
        self.hidden_size = hidden
        self.gru = nn.GRUCell(4 + (max_ops + 1), hidden)
        self.head = nn.Linear(hidden, max_ops + 1)

    def step_forward(
        self,
        norm_state: torch.Tensor,
        prev_act_onehot: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([norm_state, prev_act_onehot], dim=-1)
        h_next = self.gru(inp, h)
        return self.head(h_next), h_next

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. EXACT MDL Motif Extractor from test_reasoning_tool_invention.py
# ---------------------------------------------------------------------------
def extract_best_mdl_motif(
    traces: list[list[tuple[State, int]]],
    *,
    min_len: int = 2,
    max_len: int = 4,
) -> tuple[list[int] | None, int, int]:
    """Find contiguous op sub-sequence (len 2..4) maximizing MDL compression savings."""
    op_seqs: list[list[int]] = [
        [op for _, op in tr if op != MAX_OPS] for tr in traces
    ]
    op_seqs = [seq for seq in op_seqs if len(seq) >= min_len]
    if not op_seqs:
        return None, 0, 0

    candidates: set[tuple[int, ...]] = set()
    for seq in op_seqs:
        n = len(seq)
        for length in range(min_len, min(max_len, n) + 1):
            for i in range(n - length + 1):
                candidates.add(tuple(seq[i : i + length]))

    best_motif: tuple[int, ...] | None = None
    best_savings = 0
    best_count = 0

    for motif in sorted(candidates):
        m_len = len(motif)
        total_non_overlapping = 0
        for seq in op_seqs:
            i = 0
            limit = len(seq) - m_len
            while i <= limit:
                if tuple(seq[i : i + m_len]) == motif:
                    total_non_overlapping += 1
                    i += m_len
                else:
                    i += 1
        if total_non_overlapping < 2:
            continue
        savings = total_non_overlapping * (m_len - 1) - m_len
        if savings > best_savings or (
            savings == best_savings and best_motif is not None and m_len > len(best_motif)
        ):
            best_savings = savings
            best_motif = motif
            best_count = total_non_overlapping

    if best_motif is None or best_savings <= 0:
        return None, 0, 0
    return list(best_motif), best_count, best_savings


# ---------------------------------------------------------------------------
# 4. EXACT Core Pipeline from test_reasoning_tool_invention.py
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


def norm_state(st: State) -> list[float]:
    return [st[0] / SCALE, st[1] / SCALE, st[2] / SCALE, st[3] / SCALE]


def norm_delta(cur: State, tgt: State) -> list[float]:
    return [
        (tgt[0] - cur[0]) / SCALE,
        (tgt[1] - cur[1]) / SCALE,
        (tgt[2] - cur[2]) / SCALE,
        (tgt[3] - cur[3]) / SCALE,
    ]


class NestedStressCore:
    """Exact same 3-primitive architecture as NeuralToolInventionCore, zero new mechanisms."""

    def __init__(
        self,
        vm: OpaqueRegisterVM4,
        *,
        allow_tool_invention: bool,
        trace: bool = False,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.vm = vm
        self.allow_tool_invention = allow_tool_invention
        self.trace = trace

        self.world_model = TinyWorldModel(MAX_OPS, hidden=64)
        self.world_opt = torch.optim.Adam(self.world_model.parameters(), lr=0.01)

        self.planner = TinyNeuralPlanner(MAX_OPS, hidden=64)
        self.planner_opt = torch.optim.Adam(self.planner.parameters(), lr=0.012)

        self.controller = LiveNeuralController(MAX_OPS, hidden=48)
        self._eye_ops = torch.eye(MAX_OPS, dtype=torch.float32)
        self._eye_ctrl = torch.eye(MAX_OPS + 1, dtype=torch.float32)

        self.replay: dict[tuple[State, int], tuple[bool, State]] = {}
        self.probed_ops: set[int] = set()
        self.hindsight: dict[tuple[State, State], tuple[int, int]] = {}

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _probe_ops(self, op_ids: list[int]) -> int:
        calls_before = self.vm.calls
        for op in op_ids:
            for st in PROBE_ANCHORS:
                if (st, op) not in self.replay:
                    ok, nx, ny, nacc, ntmp = self.vm.step_op(op, *st)
                    nxt = (nx, ny, nacc, ntmp)
                    self.replay[(st, op)] = (ok, nxt)
                    if ok and nxt != st:
                        prev = self.hindsight.get((st, nxt))
                        if prev is None or 1 < prev[0]:
                            self.hindsight[(st, nxt)] = (1, op)
            self.probed_ops.add(op)
        return self.vm.calls - calls_before

    def _train_world_model(self, max_epochs: int = 700) -> tuple[float, int]:
        s_rows: list[list[float]] = []
        op_ids: list[int] = []
        ok_rows: list[float] = []
        d_rows: list[list[float]] = []

        for (st, op), (ok, nxt) in self.replay.items():
            s_rows.append(norm_state(st))
            op_ids.append(op)
            ok_rows.append(1.0 if ok else 0.0)
            d_rows.append(norm_delta(st, nxt))

        s_t = torch.tensor(s_rows, dtype=torch.float32)
        op_t = self._eye_ops[op_ids]
        ok_t = torch.tensor(ok_rows, dtype=torch.float32)
        d_t = torch.tensor(d_rows, dtype=torch.float32)
        ok_mask = ok_t > 0.5

        bce = nn.BCEWithLogitsLoss()
        mse = nn.MSELoss()

        loss_val = 0.0
        max_int_err = 999
        for epoch in range(max_epochs):
            self.world_opt.zero_grad()
            ok_l, pred_d = self.world_model(s_t, op_t)
            loss = bce(ok_l, ok_t) + 250.0 * mse(pred_d[ok_mask], d_t[ok_mask])
            loss.backward()
            self.world_opt.step()
            loss_val = loss.item()
            if epoch >= 40 and epoch % 10 == 0 and ok_mask.any():
                with torch.no_grad():
                    max_abs_err = ((pred_d[ok_mask] - d_t[ok_mask]) * SCALE).abs().max().item()
                    max_int_err = int(round(max_abs_err))
                    ok_acc = ((ok_l >= 0.0) == ok_mask).all().item()
                if max_abs_err < 0.05 and ok_acc and loss_val < 0.002:
                    break
        return loss_val, max_int_err

    @torch.no_grad()
    def _generate_mental_hindsight(
        self,
        seed_states: list[State],
        *,
        num_rollouts: int = 180,
        rollout_len: int = MAX_SEARCH_DEPTH,
    ) -> int:
        n_active = self.vm.num_ops()
        eye_active = self._eye_ops[:n_active]
        added = 0

        for _ in range(num_rollouts):
            cur = self.rng.choice(seed_states)
            states: list[State] = [cur]
            ops: list[int] = []
            seen = {cur}
            for _step in range(rollout_len):
                s_batch = torch.tensor(norm_state(cur), dtype=torch.float32).unsqueeze(0).expand(
                    n_active, -1
                )
                ok_l, pred_d = self.world_model(s_batch, eye_active)
                ok_probs = torch.sigmoid(ok_l).tolist()
                d_vals = pred_d.tolist()

                valid_moves: list[tuple[int, State]] = []
                for op in range(n_active):
                    if ok_probs[op] < 0.70:
                        continue
                    nxt = tuple(
                        cur[k] + int(round(d_vals[op][k] * SCALE)) for k in range(4)
                    )
                    if all(0 <= v <= BOUND for v in nxt) and nxt not in seen:
                        valid_moves.append((op, nxt))  # type: ignore[arg-type]
                if not valid_moves:
                    break
                wm_moves = [m for m in valid_moves if m[0] >= 6]
                if wm_moves and self.rng.random() < 0.65:
                    op, nxt = self.rng.choice(wm_moves)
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

    def _train_planner(self, max_epochs: int = 160, target_loss: float = 0.25) -> float:
        if not self.hindsight:
            return 0.0
        n_active = self.vm.num_ops()
        items = list(self.hindsight.items())
        if len(items) > 2400:
            items = self.rng.sample(items, 2400)

        cur_rows = [norm_state(s) for (s, _), _ in items]
        del_rows = [norm_delta(s, g) for (s, g), _ in items]
        op_targets = [op for _, (_, op) in items]
        dist_targets = [float(dist) for _, (dist, _) in items]

        cur_t = torch.tensor(cur_rows, dtype=torch.float32)
        del_t = torch.tensor(del_rows, dtype=torch.float32)
        op_t = torch.tensor(op_targets, dtype=torch.long)
        dist_t = torch.tensor(dist_targets, dtype=torch.float32)

        anc_s = torch.tensor([norm_state(st) for st in PROBE_ANCHORS], dtype=torch.float32)
        anc_z = torch.zeros_like(anc_s)
        anc_d = torch.zeros(len(PROBE_ANCHORS), dtype=torch.float32)

        ce = nn.CrossEntropyLoss()
        huber = nn.SmoothL1Loss()

        loss_val = 0.0
        for _ in range(max_epochs):
            self.planner_opt.zero_grad()
            logits, d_pred = self.planner(cur_t, del_t)
            _, d_anc = self.planner(anc_s, anc_z)
            loss = (
                ce(logits[:, :n_active], op_t)
                + 0.4 * huber(d_pred, dist_t)
                + 0.4 * huber(d_anc, anc_d)
            )
            loss.backward()
            self.planner_opt.step()
            loss_val = loss.item()
            if loss_val < target_loss:
                break
        return loss_val

    @torch.no_grad()
    def _neural_mental_beam_search(
        self,
        start: State,
        target: State,
        *,
        allowed_ops: tuple[int, ...] | None = None,
        beam_width: int = 16,
        top_k: int = 5,
        max_depth: int = MAX_SEARCH_DEPTH,
    ) -> list[tuple[State, int]] | None:
        n_active = self.vm.num_ops()
        if start == target:
            return [(start, MAX_OPS)]

        allowed_set = set(range(n_active)) if allowed_ops is None else set(allowed_ops)
        mask_vec = torch.tensor(
            [0.0 if i in allowed_set else -1e9 for i in range(n_active)], dtype=torch.float32
        )

        beam: list[tuple[State, list[tuple[State, int]]]] = [(start, [])]
        visited: set[State] = {start}

        for _depth in range(max_depth):
            if not beam:
                break

            p_cur = torch.tensor([norm_state(st) for st, _ in beam], dtype=torch.float32)
            p_del = torch.tensor([norm_delta(st, target) for st, _ in beam], dtype=torch.float32)
            op_logits, _ = self.planner(p_cur, p_del)
            masked_logits = op_logits[:, :n_active] + mask_vec.unsqueeze(0)
            k_eff = min(top_k, len(allowed_set))
            top_vals, top_ops_batch = torch.topk(masked_logits, k=k_eff, dim=-1)

            wm_s: list[list[float]] = []
            wm_ops: list[int] = []
            meta: list[tuple[int, int]] = []
            for b_idx, (cur_s, _) in enumerate(beam):
                for j in range(k_eff):
                    if top_vals[b_idx, j].item() < -1e8:
                        break
                    op = int(top_ops_batch[b_idx, j].item())
                    wm_s.append(norm_state(cur_s))
                    wm_ops.append(op)
                    meta.append((b_idx, op))

            if not wm_s:
                break

            ok_l, pred_d = self.world_model(
                torch.tensor(wm_s, dtype=torch.float32),
                self._eye_ops[wm_ops],
            )
            ok_probs = torch.sigmoid(ok_l).tolist()
            d_vals = pred_d.tolist()

            candidates: dict[State, list[tuple[State, int]]] = {}
            for m_idx, (b_idx, op) in enumerate(meta):
                if ok_probs[m_idx] < 0.50:
                    continue
                cur_s, tr = beam[b_idx]
                nxt = tuple(cur_s[k] + int(round(d_vals[m_idx][k] * SCALE)) for k in range(4))
                if not all(0 <= v <= BOUND for v in nxt):
                    continue
                if nxt == cur_s or nxt in visited:
                    continue
                nxt_tr = tr + [(cur_s, op)]
                if nxt == target:
                    return nxt_tr + [(nxt, MAX_OPS)]  # type: ignore[list-item]
                if nxt not in candidates:
                    candidates[nxt] = nxt_tr  # type: ignore[index]

            if not candidates:
                break

            cand_list = list(candidates.items())
            c_cur = torch.tensor([norm_state(st) for st, _ in cand_list], dtype=torch.float32)
            c_del = torch.tensor(
                [norm_delta(st, target) for st, _ in cand_list], dtype=torch.float32
            )
            _, pred_dists = self.planner(c_cur, c_del)
            dist_vals = pred_dists.tolist()

            ranked = sorted(range(len(cand_list)), key=lambda i: dist_vals[i])[:beam_width]
            beam = []
            for idx in ranked:
                st_c, tr_c = cand_list[idx]
                visited.add(st_c)
                beam.append((st_c, tr_c))

        return None

    def _verify_trace_real(
        self, inp: State, tgt: State, trace: list[tuple[State, int]]
    ) -> bool:
        cur = inp
        for _st, op in trace:
            if op == MAX_OPS:
                break
            ok, nx, ny, nacc, ntmp = self.vm.step_op(op, *cur)
            nxt = (nx, ny, nacc, ntmp)
            self.replay[(cur, op)] = (ok, nxt)
            if not ok:
                return False
            cur = nxt
        return cur == tgt

    def _search_all_examples(
        self,
        train_examples: list[Example],
        *,
        allowed_ops: tuple[int, ...] | None = None,
    ) -> tuple[dict[int, list[tuple[State, int]]], list[int]]:
        solved: dict[int, list[tuple[State, int]]] = {}
        stalled: list[int] = []
        contradictions = 0

        for idx, (inp, tgt) in enumerate(train_examples):
            tr = self._neural_mental_beam_search(inp, tgt, allowed_ops=allowed_ops)
            if tr is None:
                stalled.append(idx)
                continue
            if self._verify_trace_real(inp, tgt, tr):
                solved[idx] = tr
            else:
                contradictions += 1
                stalled.append(idx)

        if contradictions > 0:
            w_loss, max_err = self._train_world_model(max_epochs=300)
            self._log(
                f"    ! [Boundary #1] {contradictions} mental-vs-real mismatch(es) -> "
                f"retrained WorldModel (loss={w_loss:.5f}, max_int_err={max_err})"
            )
            still_stalled: list[int] = []
            for idx in stalled:
                inp, tgt = train_examples[idx]
                tr = self._neural_mental_beam_search(inp, tgt, allowed_ops=allowed_ops)
                if tr is not None and self._verify_trace_real(inp, tgt, tr):
                    solved[idx] = tr
                else:
                    still_stalled.append(idx)
            stalled = still_stalled

        return solved, stalled

    def _consolidate_minimal_vocab(
        self,
        train_examples: list[Example],
        current_solved: dict[int, list[tuple[State, int]]],
    ) -> dict[int, list[tuple[State, int]]]:
        n_active = self.vm.num_ops()
        target_indices = sorted(current_solved.keys())
        target_examples = [train_examples[i] for i in target_indices]

        op_order = list(range(n_active - 1, -1, -1))
        subsets: list[tuple[int, ...]] = [(o,) for o in op_order]
        for idx_i, o1 in enumerate(op_order):
            for o2 in op_order[idx_i + 1 :]:
                subsets.append((o1, o2))

        for subset in subsets:
            sub_traces: dict[int, list[tuple[State, int]]] = {}
            ok_all = True
            for orig_idx, (inp, tgt) in zip(target_indices, target_examples):
                tr = self._neural_mental_beam_search(inp, tgt, allowed_ops=subset)
                if tr is None:
                    ok_all = False
                    break
                sub_traces[orig_idx] = tr
            if ok_all and all(
                self._verify_trace_real(train_examples[i][0], train_examples[i][1], sub_traces[i])
                for i in target_indices
            ):
                self._log(
                    f"[Consolidate] Unified all {len(target_indices)} traces onto "
                    f"minimal vocabulary: {[self.vm.decode_op(o) for o in subset]}"
                )
                return sub_traces
        return current_solved

    def _train_live_controller(
        self, traces: list[list[tuple[State, int]]], *, seed: int = 42, max_epochs: int = 450
    ) -> float:
        torch.manual_seed(seed)
        self.controller = LiveNeuralController(MAX_OPS, hidden=48)
        opt = torch.optim.Adam(self.controller.parameters(), lr=0.015)
        ce = nn.CrossEntropyLoss()

        loss_val = 0.0
        for epoch in range(max_epochs):
            opt.zero_grad()
            total_loss = torch.tensor(0.0)
            total_steps = 0
            correct = 0

            for tr in traces:
                h = torch.zeros(1, self.controller.hidden_size, dtype=torch.float32)
                prev_act = self.controller.start_token
                for st, target_act in tr:
                    st_t = torch.tensor([norm_state(st)], dtype=torch.float32)
                    pa_t = self._eye_ctrl[prev_act].unsqueeze(0)
                    logits, h = self.controller.step_forward(st_t, pa_t, h)
                    total_loss = total_loss + ce(
                        logits, torch.tensor([target_act], dtype=torch.long)
                    )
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
        return loss_val

    @torch.no_grad()
    def execute_live(self, start: State) -> tuple[State, list[tuple[State, int]], bool]:
        """Returns (final_state, history, halted_cleanly)."""
        h = torch.zeros(1, self.controller.hidden_size, dtype=torch.float32)
        prev_act = self.controller.start_token
        cur = start
        history: list[tuple[State, int]] = []

        for _ in range(MAX_EXEC_STEPS):
            st_t = torch.tensor([norm_state(cur)], dtype=torch.float32)
            pa_t = self._eye_ctrl[prev_act].unsqueeze(0)
            logits, h = self.controller.step_forward(st_t, pa_t, h)
            act = int(logits.argmax(dim=-1).item())
            history.append((cur, act))
            if act == self.controller.halt_id:
                return cur, history, True
            ok, nx, ny, nacc, ntmp = self.vm.step_op(act, *cur)
            if not ok:
                return cur, history, False
            cur = (nx, ny, nacc, ntmp)
            prev_act = act

        return cur, history, False

    def run_session(
        self,
        train_pairs: list[tuple[int, int]],
        held_pairs: list[tuple[int, int]],
    ) -> dict[str, object]:
        train_examples: list[Example] = [
            ((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in train_pairs
        ]
        held_out: list[Example] = [
            ((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in held_pairs
        ]
        seed_states = list(dict.fromkeys(list(PROBE_ANCHORS) + [inp for inp, _ in train_examples]))

        # 1. Cold-start probe of 6 opaque primitives + train WorldModel & Planner.
        probe_calls = self._probe_ops(list(range(self.vm.num_ops())))
        w_loss, w_err = self._train_world_model()
        added = self._generate_mental_hindsight(
            seed_states, num_rollouts=180, rollout_len=MAX_SEARCH_DEPTH
        )
        p_loss = self._train_planner()
        self._log(
            f"[Init] Probed 6 opaque primitives ({probe_calls} real VM calls) -> "
            f"WorldModel loss={w_loss:.5f} (max_int_err={w_err}), "
            f"Planner loss={p_loss:.4f} (+{added} hindsight)"
        )

        # 2. Round 1: Depth-6 Pure-Neural Search
        solved, stalled = self._search_all_examples(train_examples)
        solved_before = len(solved)
        solved_xy = [train_pairs[i] for i in sorted(solved)]
        stalled_xy = [train_pairs[i] for i in stalled]
        self._log(f"[Round 1 | Depth-{MAX_SEARCH_DEPTH} Neural Search]")
        self._log(f"  Solved  ({len(solved):2d}/{len(train_examples)}): {solved_xy}")
        self._log(f"  Stalled ({len(stalled):2d}/{len(train_examples)}): {stalled_xy}")

        # 3. Up to 5 Autonomous Working-Memory Tool Invention Rounds
        invented_defs: list[str] = []
        if self.allow_tool_invention:
            for inv_round in range(1, 6):
                if not stalled:
                    self._log(f"[Invention #{inv_round}] All train examples already solved; stopping.")
                    break
                if self.vm.num_ops() >= MAX_OPS:
                    self._log(f"[Invention #{inv_round}] Reached MAX_OPS={MAX_OPS}; stopping.")
                    break
                motif, count, savings = extract_best_mdl_motif(list(solved.values()))
                if motif is None:
                    self._log(
                        f"[Invention #{inv_round}] No new motif passed MDL threshold; stopping."
                    )
                    break

                wm_id = self.vm.register_wm_tool(motif)
                wm_full = self.vm.decode_wm_full(wm_id)
                invented_defs.append(wm_full)
                self._log(
                    f"[Invention #{inv_round}] Extracted motif {motif} "
                    f"(count={count}, MDL savings={savings})"
                )
                self._log(f"  -> Registered {wm_full}")

                wm_calls = self._probe_ops([wm_id])
                w_loss, w_err = self._train_world_model(max_epochs=500)
                added = self._generate_mental_hindsight(
                    seed_states, num_rollouts=180, rollout_len=MAX_SEARCH_DEPTH
                )
                p_loss = self._train_planner(max_epochs=180)
                self._log(
                    f"  [WM Probe & Retrain] op #{wm_id} ({wm_calls} real calls) -> "
                    f"WorldModel loss={w_loss:.5f} (max_int_err={w_err}), "
                    f"Planner loss={p_loss:.4f} (+{added} hindsight)"
                )

                solved, stalled = self._search_all_examples(train_examples)
                solved_xy = [train_pairs[i] for i in sorted(solved)]
                stalled_xy = [train_pairs[i] for i in stalled]
                self._log(f"[Round {inv_round + 1} | Depth-{MAX_SEARCH_DEPTH} Neural Search]")
                self._log(f"  Solved  ({len(solved):2d}/{len(train_examples)}): {solved_xy}")
                self._log(f"  Stalled ({len(stalled):2d}/{len(train_examples)}): {stalled_xy}")

            if solved:
                solved = self._consolidate_minimal_vocab(train_examples, solved)

        # Print final discovered train traces (for diagnostic clarity)
        if self.trace:
            self._log("\nFinal Discovered Train Traces:")
            for i in range(len(train_examples)):
                xy = train_pairs[i]
                if i in solved:
                    ops = [op for _, op in solved[i] if op != MAX_OPS]
                    self._log(
                        f"  {xy} -> {train_examples[i][1]}: "
                        f"[{self.vm.decode_sequence(ops) if ops else 'HALT'}]"
                    )
                else:
                    self._log(f"  {xy} -> {train_examples[i][1]}: UNSOLVED (depth wall)")

        # 4. Train LiveNeuralController on whatever solved traces were discovered.
        traces_for_ctrl = [solved[i] for i in sorted(solved)]
        ctrl_loss = self._train_live_controller(traces_for_ctrl, seed=42)
        self._log(
            f"\n[Controller] Trained GRUCell on {len(traces_for_ctrl)} solved traces "
            f"(loss={ctrl_loss:.4f})"
        )

        # 5. Live held-out evaluation (cap = 50 steps to catch infinite loops).
        held_correct = 0
        wrong_halts = 0
        timeout_loops = 0
        formatted_held_traces: list[str] = []

        for (x, y), (inp, tgt) in zip(held_pairs, held_out):
            out, hist, halted = self.execute_live(inp)
            if halted and out == tgt:
                tag = "PASS"
                held_correct += 1
            elif halted:
                tag = f"WRONG_HALT (got {out})"
                wrong_halts += 1
            else:
                tag = f"TIMEOUT_LOOP (after {len(hist)} steps, last={out})"
                timeout_loops += 1

            parts = [f"{st} --[{self.vm.decode_op(op)}]-->" for st, op in hist]
            if hist and hist[-1][1] == MAX_OPS:
                parts[-1] = f"{hist[-1][0]} --[HALT]"
                trace_str = " ".join(parts)
            else:
                trace_str = " ".join(parts) + f" {out} [TIMEOUT/{MAX_EXEC_STEPS}]"
            formatted_held_traces.append(
                f"  ({x}, {y}) | Input {inp} -> Target {tgt} [{tag}]:\n    {trace_str}"
            )

        total_calls = self.vm.calls
        self.vm.clear_wm_tools()

        return {
            "solved_before": solved_before,
            "solved_after": len(solved),
            "train_total": len(train_examples),
            "held_correct": held_correct,
            "wrong_halts": wrong_halts,
            "timeout_loops": timeout_loops,
            "held_total": len(held_out),
            "invented_defs": invented_defs,
            "real_calls": total_calls,
            "held_traces": formatted_held_traces,
        }


def main() -> None:
    t0 = time.perf_counter()

    train_pairs = [
        (1, 0),
        (0, 2),
        (1, 1),
        (2, 1),
        (3, 1),
        (1, 2),
        (2, 2),
        (3, 2),
        (2, 3),
        (3, 3),
    ]
    held_pairs = [
        (4, 1),
        (1, 4),
        (4, 2),
        (2, 4),
        (3, 4),
        (4, 3),
    ]

    vm_base = OpaqueRegisterVM4(seed=42)
    base_core = NestedStressCore(vm_base, allow_tool_invention=False, trace=False, seed=42)

    vm_inv = OpaqueRegisterVM4(seed=42)
    inv_core = NestedStressCore(vm_inv, allow_tool_invention=True, trace=True, seed=42)

    wm_p = inv_core.world_model.param_count()
    pl_p = inv_core.planner.param_count()
    ct_p = inv_core.controller.param_count()

    print("=" * 98)
    print(
        f"DIAGNOSTIC STRESS TEST: Nested Loop Multiplication (x, y, 0, 0) -> (x, 0, x*y, 0)\n"
        f"Model Parameters: TinyWorldModel = {wm_p:,} | TinyNeuralPlanner = {pl_p:,} | "
        f"LiveNeuralController = {ct_p:,} | Total = {wm_p + pl_p + ct_p:,}\n"
        f"Strict Horizon: MAX_SEARCH_DEPTH = {MAX_SEARCH_DEPTH} | Exec Cap = {MAX_EXEC_STEPS} steps"
    )
    print("=" * 98)
    print("AUTONOMOUS TOOL INVENTION CORE — DIAGNOSTIC TRACE:\n")

    res_base = base_core.run_session(train_pairs, held_pairs)
    res_inv = inv_core.run_session(train_pairs, held_pairs)

    print("\n" + "=" * 98)
    print("HELD-OUT EXECUTION TRACES — AUTONOMOUS TOOL INVENTION CORE (cap = 50 steps)")
    print("=" * 98)
    for line in res_inv["held_traces"]:  # type: ignore[union-attr]
        print(line)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 98)
    print(f"SUMMARY TABLE (Nested Loop Stress Test | Runtime: {elapsed:.2f}s)")
    print("=" * 98)
    header = (
        f"{'Agent':<31} | {'Train (Before->After)':<21} | "
        f"{'Held-Out (PASS/WH/TO)':<21} | {'Tools':>5} | {'Real Calls':>10}"
    )
    print(header)
    print("-" * len(header))

    for name, res in [
        ("Baseline (No Tool Invention)", res_base),
        ("Autonomous Tool Invention Core", res_inv),
    ]:
        tr_s = f"{res['solved_before']}/{res['train_total']} -> {res['solved_after']}/{res['train_total']}"
        ho_s = (
            f"{res['held_correct']}/{res['held_total']} "
            f"(WH={res['wrong_halts']}, TO={res['timeout_loops']})"
        )
        tools_n = len(res["invented_defs"])  # type: ignore[arg-type]
        print(
            f"{name:<31} | {tr_s:<21} | {ho_s:<21} | {tools_n:>5} | {res['real_calls']:>10}"
        )


if __name__ == "__main__":
    main()
