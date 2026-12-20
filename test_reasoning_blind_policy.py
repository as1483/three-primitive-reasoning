"""Minimal standalone PyTorch test of Neural-Guided Blind-Policy Search inside
TinyWorldModel + Controller Distillation on a true nested-loop task:

    multiply: (x, y, 0, 0) -> (x, 0, x * y, 0)

Reuses the exact 4-register opaque VM, 6 opaque primitives, 10 train examples,
6 held-out examples, and TinyWorldModel setup from test_reasoning_nested_stress.py.
Replaces per-example answer-key search with blind-policy search (seeing only
the 4-bit boundary mask r > 0, never target states or raw register magnitudes).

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
Rule = tuple[int, tuple[int, ...]]  # (reg_idx, op_chunk of len 1 or 2)
BlindPolicy = tuple[Rule, ...]

BOUND = 64
SCALE = 16.0
NUM_REGS = 4
NUM_OPS = 6
MAX_ROLLOUT_STEPS = 40
MAX_EVAL_STEPS = 80


# ---------------------------------------------------------------------------
# 1. Exact 4-Register Black-Box Opaque VM (from test_reasoning_nested_stress.py)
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

    # Display-only helpers (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        if op_id == NUM_OPS:
            return "HALT"
        return self._prim_names[op_id]

    def decode_policy(self, policy: BlindPolicy) -> str:
        reg_names = ("r0(x)", "r1(y)", "r2(acc)", "r3(tmp)")
        lines: list[str] = []
        for idx, (reg, chunk) in enumerate(policy):
            kw = "if" if idx == 0 else "elif"
            ops_str = "; ".join(self.decode_op(o) for o in chunk)
            lines.append(f"  {kw} {reg_names[reg]} > 0: [{ops_str}]")
        lines.append("  else: HALT")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Neural Models: TinyWorldModel, TinyPolicyGuide, LiveNeuralController
# ---------------------------------------------------------------------------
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


class TinyPolicyGuide(nn.Module):
    """Tiny ~2.5K-param scorer mapping a rule embedding [reg(4), op1(6), op2(7)]
    to predicted rollout progress score for neural-guided blind-policy beam search.
    """

    def __init__(self) -> None:
        super().__init__()
        in_dim = NUM_REGS + NUM_OPS + (NUM_OPS + 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, rule_emb: torch.Tensor) -> torch.Tensor:
        return self.net(rule_emb).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LiveNeuralController(nn.Module):
    """Exact GRUCell live controller given (r0..r3)/SCALE + boundary flags (r > 0)
    + prev_act_onehot -> logits over (NUM_OPS + HALT).
    """

    def __init__(self, num_ops: int = NUM_OPS, hidden: int = 48) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.halt_id = num_ops
        self.start_token = num_ops
        self.hidden_size = hidden
        self.gru = nn.GRUCell(NUM_REGS + NUM_REGS + (num_ops + 1), hidden)
        self.head = nn.Linear(hidden, num_ops + 1)

    def step_forward(
        self,
        state_feats: torch.Tensor,
        prev_act_onehot: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([state_feats, prev_act_onehot], dim=-1)
        h_next = self.gru(inp, h)
        return self.head(h_next), h_next

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. Step 1: Probe 6 Primitives & Train TinyWorldModel to max_int_err == 0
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


def controller_features(st: State) -> list[float]:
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
            s_rows.append(controller_features(st))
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

    return model, probe_calls, loss_val, max_int_err


# ---------------------------------------------------------------------------
# 4. Batched Blind-Policy Imagination & Neural-Guided Search (TinyPolicyGuide)
# ---------------------------------------------------------------------------
def build_atomic_rules() -> list[Rule]:
    """All atomic rules (reg_idx, op_chunk) with chunk length 1 or 2."""
    chunks: list[tuple[int, ...]] = [(a,) for a in range(NUM_OPS)]
    for a in range(NUM_OPS):
        for b in range(NUM_OPS):
            chunks.append((a, b))
    return [(reg, chunk) for reg in range(NUM_REGS) for chunk in chunks]


def encode_rule(rule: Rule) -> list[float]:
    reg, chunk = rule
    vec = [0.0] * (NUM_REGS + NUM_OPS + (NUM_OPS + 1))
    vec[reg] = 1.0
    vec[NUM_REGS + chunk[0]] = 1.0
    op2_slot = chunk[1] if len(chunk) == 2 else NUM_OPS
    vec[NUM_REGS + NUM_OPS + op2_slot] = 1.0
    return vec


@torch.no_grad()
def imagine_step_batch(
    model: TinyWorldModel,
    eye_ops: torch.Tensor,
    states: torch.Tensor,
    op_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 1-step imagination inside TinyWorldModel: states [B, 4] -> (ok [B], next [B, 4])."""
    feats = torch.cat([states / SCALE, (states > 0.5).float()], dim=-1)
    ok_l, pred_d = model(feats, eye_ops[op_ids])
    ok = ok_l >= 0.0
    deltas = torch.round(pred_d * SCALE)
    nxt = states + deltas
    in_bounds = (nxt >= 0.0).all(dim=-1) & (nxt <= float(BOUND)).all(dim=-1)
    ok = ok & in_bounds
    nxt = torch.where(ok.unsqueeze(-1), nxt, states)
    return ok, nxt


@torch.no_grad()
def evaluate_policies_in_imagination(
    model: TinyWorldModel,
    policies: list[BlindPolicy],
    starts: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_steps: int = MAX_ROLLOUT_STEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized batched rollout of P blind policies across E examples inside TinyWorldModel.

    Zero real VM calls. Blind policies observe ONLY the 4-bit boundary mask (state > 0).
    Returns:
      solved_counts [P]: number of examples matching target exactly upon HALT
      progress_scores [P]: combined progress/solve/non-loop score
      halted_counts [P]: number of examples that halted cleanly within max_steps
    """
    n_pol = len(policies)
    n_ex = starts.shape[0]
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    max_k = max(len(p) for p in policies)
    # Pad rule tables to [P, max_k]: reg_idx, op1, op2 (-1 if 1-op chunk)
    rule_regs = torch.full((n_pol, max_k), -1, dtype=torch.long)
    rule_op1 = torch.zeros((n_pol, max_k), dtype=torch.long)
    rule_op2 = torch.full((n_pol, max_k), -1, dtype=torch.long)

    for p_idx, pol in enumerate(policies):
        for r_idx, (reg, chunk) in enumerate(pol):
            rule_regs[p_idx, r_idx] = reg
            rule_op1[p_idx, r_idx] = chunk[0]
            if len(chunk) == 2:
                rule_op2[p_idx, r_idx] = chunk[1]

    # States: [P, E, 4]
    cur = starts.unsqueeze(0).expand(n_pol, n_ex, NUM_REGS).clone()
    tgt = targets.unsqueeze(0).expand(n_pol, n_ex, NUM_REGS)
    init_l1 = (cur - tgt).abs().sum(dim=-1)  # [P, E]
    best_l1 = init_l1.clone()

    active = torch.ones((n_pol, n_ex), dtype=torch.bool)
    halted = torch.zeros((n_pol, n_ex), dtype=torch.bool)

    reg_idx_clamped = rule_regs.clamp(min=0)  # [P, max_k]
    valid_rule = rule_regs >= 0  # [P, max_k]

    for _step in range(max_steps):
        if not active.any():
            break

        # Boundary mask ONLY: [P, E, 4] -> gather [P, E, max_k]
        bmask = cur > 0.5  # [P, E, 4]
        gather_idx = reg_idx_clamped.unsqueeze(1).expand(n_pol, n_ex, max_k)
        fires = torch.gather(bmask, dim=2, index=gather_idx) & valid_rule.unsqueeze(1)  # [P, E, max_k]

        any_fire = fires.any(dim=-1)  # [P, E]
        # First firing rule index via argmax on int mask (tie-breaks to lowest index).
        first_rule = fires.to(torch.int64).argmax(dim=-1)  # [P, E]

        # Active trajectories with no firing rule emit HALT.
        just_halted = active & (~any_fire)
        halted |= just_halted
        active &= any_fire

        run_mask = active
        if not run_mask.any():
            break

        flat_idx = run_mask.nonzero(as_tuple=False)  # [M, 2] -> (p_idx, e_idx)
        p_sel = flat_idx[:, 0]
        e_sel = flat_idx[:, 1]
        r_sel = first_rule[p_sel, e_sel]

        st_sel = cur[p_sel, e_sel]
        op1_sel = rule_op1[p_sel, r_sel]
        op2_sel = rule_op2[p_sel, r_sel]

        ok1, nxt1 = imagine_step_batch(model, eye_ops, st_sel, op1_sel)

        # Execute op2 where op2_sel >= 0 and ok1 is True
        has_op2 = (op2_sel >= 0) & ok1
        nxt_final = nxt1.clone()
        ok_final = ok1.clone()
        if has_op2.any():
            ok2, nxt2 = imagine_step_batch(
                model, eye_ops, nxt1[has_op2], op2_sel[has_op2]
            )
            nxt_final[has_op2] = nxt2
            ok_final[has_op2] = ok2

        # Deactivate any trajectory that overflowed/errored or made zero state change (self-loop).
        no_change = (nxt_final == st_sel).all(dim=-1)
        still_ok = ok_final & (~no_change)

        cur[p_sel, e_sel] = nxt_final
        active[p_sel, e_sel] = still_ok

        cur_l1 = (cur - tgt).abs().sum(dim=-1)
        best_l1 = torch.minimum(best_l1, cur_l1)

    final_l1 = (cur - tgt).abs().sum(dim=-1)
    solved_mask = halted & (final_l1 == 0.0)
    solved_counts = solved_mask.sum(dim=-1)
    halted_counts = halted.sum(dim=-1)

    # Smooth progress score: credit per-register progress (so temporary scratchpad
    # excursions like tmp=x aren't penalized), solve count, and clean halting.
    init_reg_err = (starts.unsqueeze(0) - tgt).abs()
    cur_reg_err = (cur - tgt).abs()
    reg_progress = (init_reg_err - cur_reg_err).clamp(min=0.0).sum(dim=-1).mean(dim=-1)
    l1_gain = (init_l1 - best_l1).clamp(min=0.0).mean(dim=-1)
    progress_scores = (
        2.0 * solved_counts.float()
        + 1.0 * l1_gain
        + 1.0 * reg_progress
        + 0.25 * halted_counts.float()
    )
    return solved_counts, progress_scores, halted_counts


def train_policy_guide(
    rules: list[Rule], target_scores: torch.Tensor, *, seed: int = 42
) -> TinyPolicyGuide:
    torch.manual_seed(seed)
    guide = TinyPolicyGuide()
    opt = torch.optim.Adam(guide.parameters(), lr=0.015)
    mse = nn.SmoothL1Loss()

    x_t = torch.tensor([encode_rule(r) for r in rules], dtype=torch.float32)
    y_t = target_scores.float()
    for _ in range(250):
        opt.zero_grad()
        pred = guide(x_t)
        loss = mse(pred, y_t)
        loss.backward()
        opt.step()
    return guide


def neural_guided_blind_policy_search(
    model: TinyWorldModel,
    train_examples: list[Example],
    *,
    top_per_reg: int = 18,
    seed: int = 42,
) -> tuple[BlindPolicy | None, int, int, TinyPolicyGuide]:
    """Levin/MDL search over blind policies of complexity k = 1, 2, 3 inside TinyWorldModel.

    Uses TinyPolicyGuide (~2.5K params) trained on k=1 rollout outcomes (from start
    and 1-step excited states so initially-zero registers like tmp are also scored)
    to rank and beam-expand candidate combinations for k=2 (and k=3 if needed).
    """
    starts = torch.tensor([list(inp) for inp, _ in train_examples], dtype=torch.float32)
    targets = torch.tensor([list(tgt) for _, tgt in train_examples], dtype=torch.float32)
    n_ex = len(train_examples)
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    atomic_rules = build_atomic_rules()
    total_candidates = 0

    # --- Complexity k = 1 ---
    k1_policies: list[BlindPolicy] = [(r,) for r in atomic_rules]
    solved_k1, scores_k1, _ = evaluate_policies_in_imagination(model, k1_policies, starts, targets)
    total_candidates += len(k1_policies)

    best_k1 = int(solved_k1.argmax().item())
    if int(solved_k1[best_k1].item()) == n_ex:
        guide = train_policy_guide(atomic_rules, scores_k1, seed=seed)
        return k1_policies[best_k1], 1, total_candidates, guide

    # Also score k=1 rules on 1-step-excited states (applying each primitive once to starts
    # inside TinyWorldModel) so rules guarding initially-0 scratch registers (r2, r3) get
    # honest progress signal for TinyPolicyGuide without hardcoding which register is tmp.
    excited_scores = scores_k1.clone()
    for op in range(NUM_OPS):
        op_vec = torch.full((n_ex,), op, dtype=torch.long)
        _, excited_starts = imagine_step_batch(model, eye_ops, starts, op_vec)
        if not (excited_starts == starts).all():
            _, sc_ex, _ = evaluate_policies_in_imagination(
                model, k1_policies, excited_starts, targets, max_steps=16
            )
            excited_scores = torch.maximum(excited_scores, sc_ex)

    # Train TinyPolicyGuide on (rule_embedding -> progress_score) outcomes.
    guide = train_policy_guide(atomic_rules, excited_scores, seed=seed)
    with torch.no_grad():
        rule_embs = torch.tensor([encode_rule(r) for r in atomic_rules], dtype=torch.float32)
        guide_scores = guide(rule_embs).tolist()

    # Register-balanced top-K beam from TinyPolicyGuide (top_per_reg rules per register).
    top_rules: list[Rule] = []
    for reg in range(NUM_REGS):
        reg_indices = [i for i, r in enumerate(atomic_rules) if r[0] == reg]
        reg_indices.sort(key=lambda i: guide_scores[i], reverse=True)
        for i in reg_indices[:top_per_reg]:
            top_rules.append(atomic_rules[i])

    # --- Complexity k = 2 (ordered pairs on distinct registers, ranked by sum guide score) ---
    rule_score_map = {atomic_rules[i]: guide_scores[i] for i in range(len(atomic_rules))}
    k2_scored_init: list[tuple[float, BlindPolicy]] = []
    for r1 in top_rules:
        for r2 in top_rules:
            if r1[0] != r2[0]:
                k2_scored_init.append((rule_score_map[r1] + rule_score_map[r2], (r1, r2)))
    k2_scored_init.sort(key=lambda item: item[0], reverse=True)
    k2_policies: list[BlindPolicy] = [pol for _, pol in k2_scored_init]

    chunk_size = 256
    best_k2_scored: list[tuple[float, BlindPolicy]] = []
    for start_i in range(0, len(k2_policies), chunk_size):
        batch = k2_policies[start_i : start_i + chunk_size]
        solved_b, scores_b, _ = evaluate_policies_in_imagination(model, batch, starts, targets)
        total_candidates += len(batch)
        hits = (solved_b == n_ex).nonzero(as_tuple=False).flatten().tolist()
        if hits:
            return batch[hits[0]], 2, total_candidates, guide
        for idx_b, sc_v in enumerate(scores_b.tolist()):
            best_k2_scored.append((sc_v, batch[idx_b]))

    # --- Complexity k = 3 (if k = 2 did not solve 10/10) ---
    best_k2_scored.sort(key=lambda item: item[0], reverse=True)
    top_k2 = [pol for _, pol in best_k2_scored[:24]]
    top_k3_rules = top_rules[:16]
    k3_policies: list[BlindPolicy] = []
    for pol2 in top_k2:
        used_regs = {pol2[0][0], pol2[1][0]}
        for r3 in top_k3_rules:
            if r3[0] not in used_regs:
                k3_policies.append((pol2[0], pol2[1], r3))

    for start_i in range(0, len(k3_policies), chunk_size):
        batch = k3_policies[start_i : start_i + chunk_size]
        solved_b, _, _ = evaluate_policies_in_imagination(model, batch, starts, targets)
        total_candidates += len(batch)
        hits = (solved_b == n_ex).nonzero(as_tuple=False).flatten().tolist()
        if hits:
            return batch[hits[0]], 3, total_candidates, guide

    return None, 0, total_candidates, guide


# ---------------------------------------------------------------------------
# 5. Real-VM Execution of Blind Policy & Distillation into LiveNeuralController
# ---------------------------------------------------------------------------
def run_blind_policy_real(
    vm: OpaqueRegisterVM4,
    policy: BlindPolicy,
    start: State,
    *,
    max_steps: int = MAX_EVAL_STEPS,
) -> tuple[State, list[tuple[State, int]], bool]:
    """Execute a blind policy on the real VM, recording flat primitive-op trace."""
    cur = start
    trace: list[tuple[State, int]] = []
    prim_steps = 0

    while prim_steps < max_steps:
        fired_chunk: tuple[int, ...] | None = None
        for reg, chunk in policy:
            if cur[reg] > 0:
                fired_chunk = chunk
                break
        if fired_chunk is None:
            trace.append((cur, NUM_OPS))  # HALT
            return cur, trace, True

        for op in fired_chunk:
            if prim_steps >= max_steps:
                return cur, trace, False
            trace.append((cur, op))
            ok, nx, ny, nacc, ntmp = vm.step_op(op, *cur)
            prim_steps += 1
            if not ok:
                return cur, trace, False
            cur = (nx, ny, nacc, ntmp)

    return cur, trace, False


def train_live_controller(
    traces: list[list[tuple[State, int]]],
    *,
    seed: int = 42,
    max_epochs: int = 450,
) -> tuple[LiveNeuralController, float]:
    """Distill clean blind-policy traces into LiveNeuralController (GRUCell)."""
    torch.manual_seed(seed)
    ctrl = LiveNeuralController(NUM_OPS, hidden=48)
    opt = torch.optim.Adam(ctrl.parameters(), lr=0.015, weight_decay=1e-3)
    ce = nn.CrossEntropyLoss()
    eye_act = torch.eye(NUM_OPS + 1, dtype=torch.float32)

    loss_val = 0.0
    for epoch in range(max_epochs):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        total_steps = 0
        correct = 0

        for tr in traces:
            h = torch.zeros(1, ctrl.hidden_size, dtype=torch.float32)
            prev_act = ctrl.start_token
            for st, target_act in tr:
                f_t = torch.tensor([controller_features(st)], dtype=torch.float32)
                pa_t = eye_act[prev_act].unsqueeze(0)
                logits, h = ctrl.step_forward(f_t, pa_t, h)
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

        if epoch >= 80 and correct == total_steps and loss_val < 0.005:
            break

    return ctrl, loss_val


@torch.no_grad()
def execute_live_controller(
    vm: OpaqueRegisterVM4,
    ctrl: LiveNeuralController,
    start: State,
    *,
    max_steps: int = MAX_EVAL_STEPS,
) -> tuple[State, list[tuple[State, int]], bool]:
    eye_act = torch.eye(NUM_OPS + 1, dtype=torch.float32)
    h = torch.zeros(1, ctrl.hidden_size, dtype=torch.float32)
    prev_act = ctrl.start_token
    cur = start
    hist: list[tuple[State, int]] = []

    for _ in range(max_steps):
        f_t = torch.tensor([controller_features(cur)], dtype=torch.float32)
        pa_t = eye_act[prev_act].unsqueeze(0)
        logits, h = ctrl.step_forward(f_t, pa_t, h)
        act = int(logits.argmax(dim=-1).item())
        hist.append((cur, act))
        if act == ctrl.halt_id:
            return cur, hist, True
        ok, nx, ny, nacc, ntmp = vm.step_op(act, *cur)
        if not ok:
            return cur, hist, False
        cur = (nx, ny, nacc, ntmp)
        prev_act = act

    return cur, hist, False


def format_compact_trace(
    vm: OpaqueRegisterVM4, hist: list[tuple[State, int]], final_st: State, halted: bool
) -> str:
    if len(hist) <= 12:
        parts = [f"{st} --[{vm.decode_op(op)}]-->" for st, op in hist]
        if halted and hist and hist[-1][1] == NUM_OPS:
            parts[-1] = f"{hist[-1][0]} --[HALT]"
            return " ".join(parts)
        return " ".join(parts) + f" {final_st} [TIMEOUT/{MAX_EVAL_STEPS}]"
    # Compact display for long 40-60 step OOD nested loops
    head = " ".join(f"{st} --[{vm.decode_op(op)}]-->" for st, op in hist[:5])
    tail_items = hist[-4:]
    tail_parts = [f"{st} --[{vm.decode_op(op)}]-->" for st, op in tail_items]
    if halted and tail_items and tail_items[-1][1] == NUM_OPS:
        tail_parts[-1] = f"{tail_items[-1][0]} --[HALT]"
        tail = " ".join(tail_parts)
    else:
        tail = " ".join(tail_parts) + f" {final_st} [TIMEOUT/{MAX_EVAL_STEPS}]"
    return f"{head} ... ({len(hist) - 9} steps) ... {tail}"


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
    ood_pairs = [
        (5, 5),
        (6, 4),
    ]

    train_examples: list[Example] = [((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in train_pairs]
    held_examples: list[Example] = [((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in held_pairs]
    ood_examples: list[Example] = [((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in ood_pairs]

    # Step 1: Probe opaque VM & train TinyWorldModel to max_int_err = 0.
    vm = OpaqueRegisterVM4(seed=42)
    world_model, probe_calls, wm_loss, wm_err = probe_and_train_world_model(vm, seed=42)

    # Step 2: Neural-guided blind-policy search strictly inside TinyWorldModel (0 real calls).
    t_search = time.perf_counter()
    policy, found_k, n_candidates, guide = neural_guided_blind_policy_search(
        world_model, train_examples, top_per_reg=18, seed=42
    )
    search_sec = time.perf_counter() - t_search
    assert policy is not None, "Blind-policy search failed to find a 10/10 policy!"

    # Step 3: Verify discovered blind policy on the 10 training examples on the real VM
    #         and collect clean primitive traces (using tmp!) for GRU distillation.
    verify_calls_before = vm.calls
    train_traces: list[list[tuple[State, int]]] = []
    bp_train_ok = 0
    for inp, tgt in train_examples:
        out, tr, halted = run_blind_policy_real(vm, policy, inp)
        if halted and out == tgt:
            bp_train_ok += 1
        train_traces.append(tr)
    verify_calls = vm.calls - verify_calls_before

    # Step 4: Distill clean blind-policy traces into LiveNeuralController (GRUCell).
    ctrl, ctrl_loss = train_live_controller(train_traces, seed=42)

    # Step 5: Evaluate BOTH Blind Policy (Direct) and Distilled LiveNeuralController
    #         on held-out (6) and OOD (2) test sets.
    vm_eval = OpaqueRegisterVM4(seed=42)

    bp_held_ok = 0
    bp_ood_ok = 0
    for inp, tgt in held_examples:
        out, _, halted = run_blind_policy_real(vm_eval, policy, inp)
        if halted and out == tgt:
            bp_held_ok += 1
    for inp, tgt in ood_examples:
        out, _, halted = run_blind_policy_real(vm_eval, policy, inp)
        if halted and out == tgt:
            bp_ood_ok += 1

    gru_train_ok = 0
    for inp, tgt in train_examples:
        out, _, halted = execute_live_controller(vm_eval, ctrl, inp)
        if halted and out == tgt:
            gru_train_ok += 1

    gru_held_ok = 0
    gru_held_traces: list[str] = []
    for (x, y), (inp, tgt) in zip(held_pairs, held_examples):
        out, hist, halted = execute_live_controller(vm_eval, ctrl, inp)
        if halted and out == tgt:
            tag = "PASS"
            gru_held_ok += 1
        elif halted:
            tag = f"WRONG_HALT (got {out})"
        else:
            tag = f"TIMEOUT_LOOP (last={out})"
        gru_held_traces.append(
            f"  Held-out ({x}, {y}) -> {tgt} [{tag}, {len(hist) - (1 if halted else 0)} prim ops]:\n"
            f"    {format_compact_trace(vm_eval, hist, out, halted)}"
        )

    gru_ood_ok = 0
    gru_ood_traces: list[str] = []
    for (x, y), (inp, tgt) in zip(ood_pairs, ood_examples):
        out, hist, halted = execute_live_controller(vm_eval, ctrl, inp)
        if halted and out == tgt:
            tag = "PASS"
            gru_ood_ok += 1
        elif halted:
            tag = f"WRONG_HALT (got {out})"
        else:
            tag = f"TIMEOUT_LOOP (last={out})"
        gru_ood_traces.append(
            f"  OOD      ({x}, {y}) -> {tgt} [{tag}, {len(hist) - (1 if halted else 0)} prim ops]:\n"
            f"    {format_compact_trace(vm_eval, hist, out, halted)}"
        )

    elapsed = time.perf_counter() - t0
    wm_p = world_model.param_count()
    gd_p = guide.param_count()
    ct_p = ctrl.param_count()

    print("=" * 98)
    print(
        f"NEURAL-GUIDED BLIND-POLICY SEARCH — Nested Loop Multiplication (x, y, 0, 0) -> (x, 0, x*y, 0)\n"
        f"Params: TinyWorldModel = {wm_p:,} | TinyPolicyGuide = {gd_p:,} | "
        f"LiveNeuralController = {ct_p:,} | Total = {wm_p + gd_p + ct_p:,}\n"
        f"TinyWorldModel: {probe_calls} real probe calls -> loss={wm_loss:.5f}, max_int_err={wm_err}\n"
        f"Imagination Search: {n_candidates:,} blind policies evaluated in {search_sec:.2f}s "
        f"(0 real VM calls) -> FOUND at complexity k = {found_k}\n"
        f"Real VM Verification: {bp_train_ok}/10 train solved ({verify_calls} real primitive steps; "
        f"total discovery+verify = {probe_calls} probes + 10 train episodes)\n"
        f"Distilled GRUCell: trained on 10 clean traces (loss={ctrl_loss:.4f})"
    )
    print("=" * 98)
    print("DISCOVERED BLIND POLICY (sees ONLY 4-bit boundary mask r > 0, zero target access):")
    print(vm.decode_policy(policy))

    print("\n" + "=" * 98)
    print("LIVE EXECUTION TRACES — DISTILLED LiveNeuralController (GRUCell) ON HELD-OUT & OOD")
    print("=" * 98)
    for line in gru_held_traces:
        print(line)
    for line in gru_ood_traces:
        print(line)

    print("\n" + "=" * 98)
    print(f"SUMMARY TABLE (Nested Loop Multiplication | Total runtime: {elapsed:.2f}s)")
    print("=" * 98)
    header = (
        f"{'Agent':<38} | {'Train (10)':<12} | {'Held-Out (6)':<13} | "
        f"{'OOD (5,5)&(6,4)':<15} | {'Real Probe Calls':>16}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Previous Tool-Invention Core (stress)':<38} | {'10/10 (100%)':<12} | "
        f"{'0/6 (0%)':<13} | {'-':<15} | {'196':>16}"
    )
    print(
        f"{'Discovered Blind Policy (Direct)':<38} | "
        f"{f'{bp_train_ok}/10 ({10 * bp_train_ok}%)':<12} | "
        f"{f'{bp_held_ok}/6 ({int(round(100 * bp_held_ok / 6))}%)':<13} | "
        f"{f'{bp_ood_ok}/2 ({50 * bp_ood_ok}%)':<15} | "
        f"{f'{probe_calls} (+10 verify)':>16}"
    )
    print(
        f"{'Distilled LiveNeuralController (GRU)':<38} | "
        f"{f'{gru_train_ok}/10 ({10 * gru_train_ok}%)':<12} | "
        f"{f'{gru_held_ok}/6 ({int(round(100 * gru_held_ok / 6))}%)':<13} | "
        f"{f'{gru_ood_ok}/2 ({50 * gru_ood_ok}%)':<15} | "
        f"{f'{probe_calls} (+10 verify)':>16}"
    )


if __name__ == "__main__":
    main()
