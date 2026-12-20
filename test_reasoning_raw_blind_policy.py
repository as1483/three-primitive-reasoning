"""Minimal standalone PyTorch experiment stripping ALL remaining scaffolds
(no r > 0 boundary mask, no if/elif rule template, no 2-op chunks, no separate
distillation) to discover a single raw blind neural policy (~399 params) directly
inside TinyWorldModel imagination on nested-loop multiplication:

    multiply: (x, y, 0, 0) -> (x, 0, x * y, 0)

Compares two imagination Probing methods head-to-head:
  - Method A: Parallel Imagination Probing (Gradient-Free CEM / ES)
  - Method B: Differentiable Imagination Probing (ST-Gumbel-Softmax + Soft-Halt)

Reuses the exact OpaqueRegisterVM4, 6 shuffled primitives, 10 train pairs,
6 held-out pairs + OOD (5, 5) & (6, 4), and TinyWorldModel (96 probe calls ->
max_int_err = 0) from test_reasoning_blind_policy.py.

Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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
NUM_ACTIONS = NUM_OPS + 1  # 0..5 = primitive ops, 6 = HALT
HIDDEN_SIZE = 8

TRAIN_MAX_STEPS = 45
EVAL_MAX_STEPS = 80
SEARCH_BUDGET_SEC = 45.0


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
        if op_id == NUM_OPS:
            return "HALT"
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


def wm_state_features_hard(st: State) -> list[float]:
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
            s_rows.append(wm_state_features_hard(st))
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
def imagine_step_hard(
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


def imagine_step_diff(
    model: TinyWorldModel,
    states: torch.Tensor,
    op_onehot_st: torch.Tensor,
) -> torch.Tensor:
    """Differentiable 1-step imagination inside frozen TinyWorldModel.

    Uses straight-through (states > 0.5) for the world model's internal boundary
    feature (exact forward, smooth sigmoid backward) and ST-Gumbel-Softmax op_onehot_st.
    Note: RawBlindPolicy NEVER sees these internal world-model features.
    """
    hard_b = (states > 0.5).float()
    soft_b = torch.sigmoid(8.0 * (states - 0.5))
    st_b = hard_b - soft_b.detach() + soft_b
    feats = torch.cat([states / SCALE, st_b], dim=-1)
    _, pred_d = model(feats, op_onehot_st)
    nxt = states + pred_d * SCALE
    return nxt.clamp(0.0, float(BOUND))


# ---------------------------------------------------------------------------
# 3. RawBlindPolicy (~399 params) + Batched Parameter-Vector Evaluation
# ---------------------------------------------------------------------------
class RawBlindPolicy(nn.Module):
    """Raw blind neural policy: ONLY raw scaled state s_t / SCALE (4 floats) -> GRU(8) -> 7 logits.

    Strictly zero r > 0 flags, zero target access, zero rule templates, zero 2-op macros.
    """

    def __init__(self, hidden: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.gru = nn.GRUCell(NUM_REGS, hidden)
        self.head = nn.Linear(hidden, NUM_ACTIONS)

    def step(self, raw_state: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = raw_state / SCALE
        h_next = self.gru(x, h)
        return self.head(h_next), h_next

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def to_flat(self) -> torch.Tensor:
        return torch.cat(
            [
                self.gru.weight_ih.detach().reshape(-1),
                self.gru.bias_ih.detach().reshape(-1),
                self.gru.weight_hh.detach().reshape(-1),
                self.gru.bias_hh.detach().reshape(-1),
                self.head.weight.detach().reshape(-1),
                self.head.bias.detach().reshape(-1),
            ]
        )

    def load_from_flat(self, flat: torch.Tensor) -> None:
        w_ih, b_ih, w_hh, b_hh, w_out, b_out = unpack_policy_batch(flat.unsqueeze(0))
        with torch.no_grad():
            self.gru.weight_ih.copy_(w_ih[0])
            self.gru.bias_ih.copy_(b_ih[0])
            self.gru.weight_hh.copy_(w_hh[0])
            self.gru.bias_hh.copy_(b_hh[0])
            self.head.weight.copy_(w_out[0])
            self.head.bias.copy_(b_out[0])


PARAM_SHAPES = (
    (3 * HIDDEN_SIZE, NUM_REGS),     # weight_ih: 24 x 4 = 96
    (3 * HIDDEN_SIZE,),              # bias_ih:   24
    (3 * HIDDEN_SIZE, HIDDEN_SIZE),  # weight_hh: 24 x 8 = 192
    (3 * HIDDEN_SIZE,),              # bias_hh:   24
    (NUM_ACTIONS, HIDDEN_SIZE),      # head.w:    7 x 8 = 56
    (NUM_ACTIONS,),                  # head.b:    7
)
POLICY_PARAM_DIM = sum(math.prod(sh) for sh in PARAM_SHAPES)  # 399


def unpack_policy_batch(
    flat_params: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack [P, 399] into batched GRUCell + Linear weight tensors."""
    p = flat_params.shape[0]
    out: list[torch.Tensor] = []
    offset = 0
    for sh in PARAM_SHAPES:
        size = math.prod(sh)
        out.append(flat_params[:, offset : offset + size].view(p, *sh))
        offset += size
    return out[0], out[1], out[2], out[3], out[4], out[5]


def batched_policy_step(
    raw_states: torch.Tensor,
    h: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized 1-step forward of P RawBlindPolicies across E examples.

    raw_states: [P, E, 4] (ONLY raw scaled state s_t / SCALE fed into GRU)
    h:          [P, E, 8]
    Returns:    logits [P, E, 7], h_next [P, E, 8]
    """
    w_ih, b_ih, w_hh, b_hh, w_out, b_out = weights
    x = raw_states / SCALE
    gi = torch.bmm(x, w_ih.transpose(1, 2)) + b_ih.unsqueeze(1)
    gh = torch.bmm(h, w_hh.transpose(1, 2)) + b_hh.unsqueeze(1)
    i_r, i_z, i_n = gi.chunk(3, dim=-1)
    h_r, h_z, h_n = gh.chunk(3, dim=-1)
    r = torch.sigmoid(i_r + h_r)
    z = torch.sigmoid(i_z + h_z)
    n = torch.tanh(i_n + r * h_n)
    h_next = (1.0 - z) * n + z * h
    logits = torch.bmm(h_next, w_out.transpose(1, 2)) + b_out.unsqueeze(1)
    return logits, h_next


@torch.no_grad()
def evaluate_raw_policies_hard_imagination(
    wm: TinyWorldModel,
    flat_params: torch.Tensor,
    starts: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_steps: int = TRAIN_MAX_STEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hard-argmax batched rollout of P RawBlindPolicies inside TinyWorldModel.

    Returns:
      solved_counts [P]
      fitness_scores [P]
      halted_counts [P]
      mean_final_l1 [P]
    """
    n_pol = flat_params.shape[0]
    n_ex = starts.shape[0]
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)
    weights = unpack_policy_batch(flat_params)

    cur = starts.unsqueeze(0).expand(n_pol, n_ex, NUM_REGS).clone()
    tgt = targets.unsqueeze(0).expand(n_pol, n_ex, NUM_REGS)
    h = torch.zeros((n_pol, n_ex, HIDDEN_SIZE), dtype=torch.float32)

    init_l1 = (cur - tgt).abs().sum(dim=-1).clamp(min=1.0)  # [P, E]
    active = torch.ones((n_pol, n_ex), dtype=torch.bool)
    halted = torch.zeros((n_pol, n_ex), dtype=torch.bool)

    for _ in range(max_steps):
        if not active.any():
            break
        logits, h_next = batched_policy_step(cur, h, weights)
        actions = logits.argmax(dim=-1)  # [P, E]

        is_halt = actions == NUM_OPS
        just_halted = active & is_halt
        halted |= just_halted
        active &= ~is_halt

        # Update hidden state only for active trajectories
        h = torch.where(active.unsqueeze(-1), h_next, h)

        if not active.any():
            break

        flat_idx = active.nonzero(as_tuple=False)
        p_sel = flat_idx[:, 0]
        e_sel = flat_idx[:, 1]
        st_sel = cur[p_sel, e_sel]
        op_sel = actions[p_sel, e_sel]

        ok, nxt = imagine_step_hard(wm, eye_ops, st_sel, op_sel)
        cur[p_sel, e_sel] = nxt
        active[p_sel, e_sel] = ok

    final_l1 = (cur - tgt).abs().sum(dim=-1)  # [P, E]
    solved_mask = halted & (final_l1 == 0.0)
    solved_counts = solved_mask.sum(dim=-1)
    halted_counts = halted.sum(dim=-1)
    mean_final_l1 = final_l1.mean(dim=-1)

    # Normalized L1 reduction + exact solve count + clean halt bonus - timeout penalty
    norm_l1_red = ((init_l1 - final_l1) / init_l1).clamp(min=-2.0, max=1.0).mean(dim=-1)
    timeout_frac = (~halted).float().mean(dim=-1)
    fitness = (
        2.0 * solved_counts.float()
        + 3.0 * norm_l1_red
        + 0.4 * halted_counts.float() / float(n_ex)
        - 0.6 * timeout_frac
    )
    return solved_counts, fitness, halted_counts, mean_final_l1


# ---------------------------------------------------------------------------
# 4. Method A: Parallel Imagination Probing (Gradient-Free CEM / ES)
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    method_name: str
    best_policy: RawBlindPolicy
    best_train_solved_imag: int
    best_train_l1_imag: float
    iterations: int
    rollouts_evaluated: int
    elapsed_sec: float


def run_method_a_cem(
    wm: TinyWorldModel,
    train_examples: list[Example],
    *,
    pop_size: int = 384,
    elite_size: int = 32,
    budget_sec: float = SEARCH_BUDGET_SEC,
    seed: int = 42,
) -> SearchResult:
    """Method A: Parallel gradient-free CEM/ES inside TinyWorldModel (0 real VM calls)."""
    torch.manual_seed(seed)
    starts = torch.tensor([list(inp) for inp, _ in train_examples], dtype=torch.float32)
    targets = torch.tensor([list(tgt) for _, tgt in train_examples], dtype=torch.float32)
    n_ex = len(train_examples)

    t0 = time.perf_counter()
    mu = torch.zeros(POLICY_PARAM_DIM, dtype=torch.float32)
    sigma = torch.full((POLICY_PARAM_DIM,), 0.85, dtype=torch.float32)

    global_best_vec = mu.clone()
    global_best_solved = -1
    global_best_fit = -1e9
    global_best_l1 = 1e9

    local_best_fit = -1e9
    stagnant_iters = 0
    iters = 0
    total_rollouts = 0
    restart_count = 0

    while (time.perf_counter() - t0) < budget_sec:
        iters += 1
        n_explore = 32
        n_main = pop_size - n_explore - 1

        eps_main = torch.randn((n_main, POLICY_PARAM_DIM))
        pop_main = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps_main
        pop_explore = torch.randn((n_explore, POLICY_PARAM_DIM)) * 0.9
        pop = torch.cat([global_best_vec.unsqueeze(0), pop_main, pop_explore], dim=0)

        solved, fitness, _, mean_l1 = evaluate_raw_policies_hard_imagination(
            wm, pop, starts, targets, max_steps=TRAIN_MAX_STEPS
        )
        total_rollouts += pop_size

        # Pick best candidate in this generation (prioritize exact solved, then fitness)
        combined = solved.float() * 100.0 + fitness
        best_idx = int(combined.argmax().item())
        gen_solved = int(solved[best_idx].item())
        gen_fit = float(fitness[best_idx].item())
        gen_l1 = float(mean_l1[best_idx].item())

        if (gen_solved > global_best_solved) or (
            gen_solved == global_best_solved and gen_fit > global_best_fit
        ):
            global_best_solved = gen_solved
            global_best_fit = gen_fit
            global_best_l1 = gen_l1
            global_best_vec = pop[best_idx].clone()

        if gen_solved == n_ex:
            break

        if gen_fit > local_best_fit + 1e-3:
            local_best_fit = gen_fit
            stagnant_iters = 0
        else:
            stagnant_iters += 1

        # Elite update (CEM with smoothing)
        elite_idx = torch.topk(combined, k=elite_size).indices
        elites = pop[elite_idx]
        new_mu = elites.mean(dim=0)
        new_std = elites.std(dim=0, unbiased=False).clamp(min=0.06, max=1.4)
        mu = 0.65 * new_mu + 0.35 * mu
        sigma = 0.65 * new_std + 0.35 * sigma

        # Restart into a fresh basin if stagnant
        if stagnant_iters >= 45:
            restart_count += 1
            stagnant_iters = 0
            local_best_fit = -1e9
            if restart_count % 2 == 1:
                # Perturb around global best with wide sigma
                mu = global_best_vec.clone()
                sigma = torch.full((POLICY_PARAM_DIM,), 0.65, dtype=torch.float32)
            else:
                # Fresh random basin
                mu = torch.randn(POLICY_PARAM_DIM) * 0.4
                sigma = torch.full((POLICY_PARAM_DIM,), 0.90, dtype=torch.float32)

    elapsed = time.perf_counter() - t0
    best_pol = RawBlindPolicy()
    best_pol.load_from_flat(global_best_vec)
    return SearchResult(
        method_name="Method A: Parallel CEM/ES",
        best_policy=best_pol,
        best_train_solved_imag=global_best_solved,
        best_train_l1_imag=global_best_l1,
        iterations=iters,
        rollouts_evaluated=total_rollouts,
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# 5. Method B: Differentiable Imagination Probing (ST-Gumbel-Softmax + Soft-Halt)
# ---------------------------------------------------------------------------
def st_gumbel_softmax(logits: torch.Tensor, tau: float, gumbel_scale: float) -> torch.Tensor:
    """Straight-through Gumbel-Softmax over the last dimension."""
    if gumbel_scale > 0.0:
        u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        y_soft = torch.softmax((logits + gumbel_scale * g) / tau, dim=-1)
    else:
        y_soft = torch.softmax(logits / tau, dim=-1)
    idx = y_soft.argmax(dim=-1, keepdim=True)
    y_hard = torch.zeros_like(y_soft).scatter_(-1, idx, 1.0)
    return y_hard - y_soft.detach() + y_soft


def run_method_b_differentiable(
    wm: TinyWorldModel,
    train_examples: list[Example],
    *,
    num_seeds: int = 24,
    budget_sec: float = SEARCH_BUDGET_SEC,
    seed: int = 42,
) -> SearchResult:
    """Method B: Differentiable rollout through frozen TinyWorldModel (0 real VM calls)."""
    torch.manual_seed(seed)
    starts = torch.tensor([list(inp) for inp, _ in train_examples], dtype=torch.float32)
    targets = torch.tensor([list(tgt) for _, tgt in train_examples], dtype=torch.float32)
    n_ex = len(train_examples)

    # Initialize S parallel RawBlindPolicy parameter vectors cleanly
    init_vecs: list[torch.Tensor] = []
    for s_idx in range(num_seeds):
        torch.manual_seed(seed + 1000 + s_idx)
        p_init = RawBlindPolicy()
        init_vecs.append(p_init.to_flat())
    params = nn.Parameter(torch.stack(init_vecs, dim=0))  # [S, 399]
    opt = torch.optim.Adam([params], lr=0.03)

    t0 = time.perf_counter()
    global_best_vec = params.detach()[0].clone()
    global_best_solved = -1
    global_best_fit = -1e9
    global_best_l1 = 1e9

    step = 0
    total_rollouts = 0
    smooth_l1 = nn.SmoothL1Loss(reduction="none", beta=0.25)

    while (time.perf_counter() - t0) < budget_sec:
        step += 1
        frac = min(1.0, (time.perf_counter() - t0) / budget_sec)
        tau = 1.6 * (0.35 / 1.6) ** frac
        gumbel_scale = max(0.0, 0.35 * (1.0 - frac))

        opt.zero_grad()
        weights = unpack_policy_batch(params)

        cur = starts.unsqueeze(0).expand(num_seeds, n_ex, NUM_REGS)
        tgt = targets.unsqueeze(0).expand(num_seeds, n_ex, NUM_REGS)
        h = torch.zeros((num_seeds, n_ex, HIDDEN_SIZE), dtype=torch.float32)

        alive = torch.ones((num_seeds, n_ex), dtype=torch.float32)
        s_final = torch.zeros_like(cur)

        for _t in range(TRAIN_MAX_STEPS):
            logits, h = batched_policy_step(cur, h, weights)
            probs7 = torch.softmax(logits / tau, dim=-1)
            p_halt = probs7[..., NUM_OPS]  # 7th logit -> differentiable halt prob

            stop_prob = alive * p_halt
            s_final = s_final + stop_prob.unsqueeze(-1) * cur
            alive = alive * (1.0 - p_halt)

            op_st = st_gumbel_softmax(logits[..., :NUM_OPS], tau=tau, gumbel_scale=gumbel_scale)
            nxt = imagine_step_diff(
                wm,
                cur.reshape(-1, NUM_REGS),
                op_st.reshape(-1, NUM_OPS),
            ).view(num_seeds, n_ex, NUM_REGS)
            cur = nxt

        s_final = s_final + alive.unsqueeze(-1) * cur

        # Per-seed terminal loss + small unhalted-mass penalty (summed across independent seeds)
        term_loss = smooth_l1(s_final / SCALE, tgt / SCALE).sum(dim=-1).mean(dim=-1)  # [S]
        unhalted_pen = 0.25 * alive.mean(dim=-1)  # [S]
        total_loss = (term_loss + unhalted_pen).sum()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([params], max_norm=4.0)
        opt.step()
        total_rollouts += num_seeds

        # Every 25 steps, test hard-argmax rollouts of all parallel seeds in imagination
        if step % 25 == 0 or step == 1:
            solved, fitness, _, mean_l1 = evaluate_raw_policies_hard_imagination(
                wm, params.detach(), starts, targets, max_steps=TRAIN_MAX_STEPS
            )
            combined = solved.float() * 100.0 + fitness
            best_idx = int(combined.argmax().item())
            s_sol = int(solved[best_idx].item())
            s_fit = float(fitness[best_idx].item())
            s_l1 = float(mean_l1[best_idx].item())
            if (s_sol > global_best_solved) or (
                s_sol == global_best_solved and s_fit > global_best_fit
            ):
                global_best_solved = s_sol
                global_best_fit = s_fit
                global_best_l1 = s_l1
                global_best_vec = params.detach()[best_idx].clone()
            if s_sol == n_ex:
                break

    # Final hard-argmax check on end weights
    solved, fitness, _, mean_l1 = evaluate_raw_policies_hard_imagination(
        wm, params.detach(), starts, targets, max_steps=TRAIN_MAX_STEPS
    )
    combined = solved.float() * 100.0 + fitness
    best_idx = int(combined.argmax().item())
    s_sol = int(solved[best_idx].item())
    s_fit = float(fitness[best_idx].item())
    s_l1 = float(mean_l1[best_idx].item())
    if (s_sol > global_best_solved) or (
        s_sol == global_best_solved and s_fit > global_best_fit
    ):
        global_best_solved = s_sol
        global_best_fit = s_fit
        global_best_l1 = s_l1
        global_best_vec = params.detach()[best_idx].clone()

    elapsed = time.perf_counter() - t0
    best_pol = RawBlindPolicy()
    best_pol.load_from_flat(global_best_vec)
    return SearchResult(
        method_name="Method B: Diff ST-Gumbel + Soft-Halt",
        best_policy=best_pol,
        best_train_solved_imag=global_best_solved,
        best_train_l1_imag=global_best_l1,
        iterations=step,
        rollouts_evaluated=total_rollouts,
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# 6. Direct Real-VM Verification (Zero Distillation)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_raw_policy_real(
    vm: OpaqueRegisterVM4,
    policy: RawBlindPolicy,
    start: State,
    *,
    max_steps: int = EVAL_MAX_STEPS,
) -> tuple[State, list[tuple[State, int]], bool]:
    """Execute RawBlindPolicy directly on the real VM via hard argmax."""
    cur = start
    h = torch.zeros((1, policy.hidden_size), dtype=torch.float32)
    trace: list[tuple[State, int]] = []

    for _ in range(max_steps):
        st_t = torch.tensor([list(cur)], dtype=torch.float32)
        logits, h = policy.step(st_t, h)
        act = int(logits[0].argmax().item())
        trace.append((cur, act))
        if act == NUM_OPS:
            return cur, trace, True
        ok, nx, ny, nacc, ntmp = vm.step_op(act, *cur)
        if not ok:
            return cur, trace, False
        cur = (nx, ny, nacc, ntmp)

    return cur, trace, False


def format_trace(
    vm: OpaqueRegisterVM4, trace: list[tuple[State, int]], final_state: State, halted: bool
) -> str:
    if not trace:
        return f"{final_state} (empty)"
    parts: list[str] = []
    if len(trace) <= 10:
        for st, act in trace:
            parts.append(f"{st} --[{vm.decode_op(act)}]-->")
    else:
        for st, act in trace[:4]:
            parts.append(f"{st} --[{vm.decode_op(act)}]-->")
        parts.append(f"... ({len(trace) - 7} steps) ...")
        for st, act in trace[-3:]:
            parts.append(f"{st} --[{vm.decode_op(act)}]-->")
    tail = "HALT" if halted else f"{final_state} [TIMEOUT]"
    if halted:
        # Last entry in trace was already --[HALT]-->, trim trailing arrow
        return " ".join(parts)[:-4]
    return " ".join(parts) + f" {tail}"


@dataclass
class EvalReport:
    train_pass: int
    held_pass: int
    ood_pass: int
    used_tmp: bool
    sample_traces: dict[tuple[int, int], tuple[str, bool, State, State, int]]


def verify_on_real_vm(
    vm: OpaqueRegisterVM4,
    policy: RawBlindPolicy,
    train_examples: list[Example],
    held_examples: list[Example],
    ood_examples: list[Example],
) -> EvalReport:
    train_pass = 0
    held_pass = 0
    ood_pass = 0
    used_tmp = False
    sample_traces: dict[tuple[int, int], tuple[str, bool, State, State, int]] = {}

    for start, target in train_examples:
        final_st, trace, halted = run_raw_policy_real(vm, policy, start, max_steps=TRAIN_MAX_STEPS)
        if any(st[3] > 0 for st, _ in trace) or final_st[3] > 0:
            used_tmp = True
        passed = halted and (final_st == target)
        if passed:
            train_pass += 1
        if (start[0], start[1]) == (3, 2):
            sample_traces[(3, 2)] = (
                format_trace(vm, trace, final_st, halted),
                passed,
                final_st,
                target,
                len(trace) - (1 if halted else 0),
            )

    for start, target in held_examples:
        final_st, trace, halted = run_raw_policy_real(vm, policy, start, max_steps=EVAL_MAX_STEPS)
        if any(st[3] > 0 for st, _ in trace) or final_st[3] > 0:
            used_tmp = True
        passed = halted and (final_st == target)
        if passed:
            held_pass += 1
        if (start[0], start[1]) == (4, 3):
            sample_traces[(4, 3)] = (
                format_trace(vm, trace, final_st, halted),
                passed,
                final_st,
                target,
                len(trace) - (1 if halted else 0),
            )

    for start, target in ood_examples:
        final_st, trace, halted = run_raw_policy_real(vm, policy, start, max_steps=EVAL_MAX_STEPS)
        if any(st[3] > 0 for st, _ in trace) or final_st[3] > 0:
            used_tmp = True
        if halted and (final_st == target):
            ood_pass += 1

    return EvalReport(
        train_pass=train_pass,
        held_pass=held_pass,
        ood_pass=ood_pass,
        used_tmp=used_tmp,
        sample_traces=sample_traces,
    )


def make_examples(pairs: list[tuple[int, int]]) -> list[Example]:
    return [((x, y, 0, 0), (x, 0, x * y, 0)) for x, y in pairs]


def main() -> None:
    t_total = time.perf_counter()

    # Sanity-check exact equivalence between batched GRU and nn.GRUCell
    torch.manual_seed(0)
    ref_pol = RawBlindPolicy()
    flat = ref_pol.to_flat()
    test_s = torch.tensor([[3.0, 2.0, 1.0, 4.0]])
    test_h = torch.zeros((1, HIDDEN_SIZE))
    l1, h1 = ref_pol.step(test_s, test_h)
    l2, h2 = batched_policy_step(test_s.unsqueeze(0), test_h.unsqueeze(0), unpack_policy_batch(flat.unsqueeze(0)))
    assert (l1 - l2[0]).abs().max().item() < 1e-6 and (h1 - h2[0]).abs().max().item() < 1e-6

    train_pairs = [(1, 0), (0, 2), (1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3)]
    held_pairs = [(4, 1), (1, 4), (4, 2), (2, 4), (3, 4), (4, 3)]
    ood_pairs = [(5, 5), (6, 4)]

    train_examples = make_examples(train_pairs)
    held_examples = make_examples(held_pairs)
    ood_examples = make_examples(ood_pairs)

    # Step 1: Probe 6 opaque primitives (96 real VM calls) & train TinyWorldModel
    vm = OpaqueRegisterVM4(seed=42)
    wm, probe_calls, wm_loss, wm_max_err = probe_and_train_world_model(vm, seed=42)

    print("=" * 102)
    print("RAW BLIND NEURAL POLICY DISCOVERY — ZERO SCAFFOLDS (No r>0 flags, no rules, no 2-op chunks, no distillation)")
    print(f"Params: TinyWorldModel = {wm.param_count():,} | RawBlindPolicy (GRUCell 4->8 + Linear 8->7) = {POLICY_PARAM_DIM}")
    print(f"TinyWorldModel: {probe_calls} real probe calls -> loss={wm_loss:.5f}, max_int_err={wm_max_err}")
    print(f"Search budget per method: {SEARCH_BUDGET_SEC:.0f}s in batched imagination (0 real VM calls during search)")
    print("=" * 102)

    # Step 2: Method A — Parallel Imagination Probing (Gradient-Free CEM / ES)
    res_a = run_method_a_cem(wm, train_examples, budget_sec=SEARCH_BUDGET_SEC, seed=42)
    eval_a = verify_on_real_vm(vm, res_a.best_policy, train_examples, held_examples, ood_examples)

    # Step 3: Method B — Differentiable Imagination Probing (ST-Gumbel-Softmax + Soft-Halt)
    res_b = run_method_b_differentiable(wm, train_examples, budget_sec=SEARCH_BUDGET_SEC, seed=42)
    eval_b = verify_on_real_vm(vm, res_b.best_policy, train_examples, held_examples, ood_examples)

    for res, ev in ((res_a, eval_a), (res_b, eval_b)):
        print(f"\n--- {res.method_name} ---")
        print(
            f"  Imagination Search: {res.elapsed_sec:.2f}s | {res.iterations} iters | "
            f"{res.rollouts_evaluated:,} policy rollouts (0 real VM calls)"
        )
        print(
            f"  Best in Imagination: {res.best_train_solved_imag}/10 exact train solves "
            f"(mean final L1 = {res.best_train_l1_imag:.2f}) | Used tmp? {'YES' if ev.used_tmp else 'NO'}"
        )
        print(
            f"  Real VM Direct Eval: Train = {ev.train_pass}/10 | "
            f"Held-Out = {ev.held_pass}/6 | OOD (5,5)&(6,4) = {ev.ood_pass}/2"
        )
        for pair in ((3, 2), (4, 3)):
            tr_str, passed, final_st, tgt, n_ops = ev.sample_traces[pair]
            status = "PASS" if passed else f"FAIL (got {final_st}, want {tgt})"
            print(f"  Trace {pair} [{status}, {n_ops} ops]:")
            print(f"    {tr_str}")

    total_sec = time.perf_counter() - t_total
    print("\n" + "=" * 102)
    print(f"SUMMARY TABLE (Nested Loop Multiplication | Total runtime: {total_sec:.2f}s)")
    print("=" * 102)
    header = (
        f"{'Method':<40} | {'Imag Rollouts':>13} | {'Time':>6} | "
        f"{'Train':>7} | {'Held-Out':>8} | {'OOD':>5} | {'Used tmp?':>9}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Scaffolded Blind Policy (reference)':<40} | {'680':>13} | {'0.59s':>6} | "
        f"{'10/10':>7} | {'6/6':>8} | {'2/2':>5} | {'YES':>9}"
    )
    for res, ev in ((res_a, eval_a), (res_b, eval_b)):
        print(
            f"{res.method_name:<40} | {res.rollouts_evaluated:>13,} | {res.elapsed_sec:>5.2f}s | "
            f"{f'{ev.train_pass}/10':>7} | {f'{ev.held_pass}/6':>8} | "
            f"{f'{ev.ood_pass}/2':>5} | {'YES' if ev.used_tmp else 'NO':>9}"
        )


if __name__ == "__main__":
    main()
