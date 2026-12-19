"""Minimal standalone test comparing:
  A) Brute-Force BFS
  B) Hand-Written Single-Switch Core (breaks on 2-switch AND locks)
  C) Tiny Neural 3-Primitive Core (PyTorch MLP world model + online contradiction
     learning + mental 'what-if' simulation via input-gradient saliency)

Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

State = dict[int, int]
Cond = tuple[int, int]  # (reg, required_val)
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the real env.step call budget."""


@dataclass(frozen=True)
class _HiddenAction:
    reg: int
    val: int
    preconds: tuple[Cond, ...] = ()  # 0, 1, or 2+ required (reg, val) switches


class CompoundOpaqueVaultEnv:
    """Strictly encapsulated Black-Box Opaque Vault supporting 0-, 1-, and 2-switch locks.

    Holds self._state and shuffled hidden action specs privately.
    Exposed API ONLY: num_actions(), get_state(), step(action_id), reset().
    """

    def __init__(
        self,
        num_regs: int,
        start: State,
        preconds: dict[tuple[int, int], list[Cond]],
        *,
        seed: int = 42,
        budget: int = BUDGET,
    ) -> None:
        self._initial_state: State = dict(start)
        self._state: State = dict(start)
        self.budget = budget
        self.calls = 0

        specs: list[_HiddenAction] = []
        for reg in range(num_regs):
            for val in (0, 1):
                conds = tuple(preconds.get((reg, val), []))
                specs.append(_HiddenAction(reg=reg, val=val, preconds=conds))
        rng = random.Random(seed)
        rng.shuffle(specs)
        self._actions: list[_HiddenAction] = specs

    def num_actions(self) -> int:
        return len(self._actions)

    def get_state(self) -> State:
        return dict(self._state)

    def reset(self) -> State:
        self._state = dict(self._initial_state)
        return dict(self._state)

    def step(self, action_id: int) -> tuple[bool, State]:
        if self.calls >= self.budget:
            raise BudgetExhausted()
        self.calls += 1

        if action_id < 0 or action_id >= len(self._actions):
            return False, dict(self._state)

        act = self._actions[action_id]
        for dep_reg, req_val in act.preconds:
            if self._state[dep_reg] != req_val:
                return False, dict(self._state)

        if self._state[act.reg] == act.val:
            return False, dict(self._state)

        self._state[act.reg] = act.val
        return True, dict(self._state)


def is_goal(state: State, goal: State) -> bool:
    return all(state.get(k) == v for k, v in goal.items())


def state_key(state: State) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(state.items()))


@dataclass
class RunResult:
    solved: bool
    real_calls: int
    mental_what_ifs: int
    plan: list[int]


# ---------------------------------------------------------------------------
# Agent A: Brute-Force BFS (strictly via env.reset + env.step replay)
# ---------------------------------------------------------------------------
def solve_bfs(env: CompoundOpaqueVaultEnv, goal: State) -> RunResult:
    init_state = env.get_state()
    if is_goal(init_state, goal):
        return RunResult(True, env.calls, 0, [])

    num_actions = env.num_actions()
    visited = {state_key(init_state)}
    queue: deque[list[int]] = deque([[]])

    def sync_to(path: list[int]) -> None:
        env.reset()
        for act in path:
            changed, _ = env.step(act)
            assert changed

    try:
        while queue:
            path = queue.popleft()
            synced = False
            for act in range(num_actions):
                if not synced:
                    sync_to(path)
                    synced = True
                changed, nxt = env.step(act)
                if not changed:
                    continue
                synced = False
                key = state_key(nxt)
                if key in visited:
                    continue
                nxt_path = path + [act]
                if is_goal(nxt, goal):
                    return RunResult(True, env.calls, 0, nxt_path)
                visited.add(key)
                queue.append(nxt_path)
    except BudgetExhausted:
        return RunResult(False, env.calls, 0, [])

    return RunResult(False, env.calls, 0, [])


# ---------------------------------------------------------------------------
# Agent B: Old Hand-Written Single-Switch Core (Baseline that breaks on 2-switch locks)
# ---------------------------------------------------------------------------
class SingleSwitchCore:
    """Assumes every lock is at most ONE switch (state[dep] == req)."""

    def __init__(self, env: CompoundOpaqueVaultEnv) -> None:
        self.env = env
        self.num_actions = env.num_actions()
        self.effects: dict[int, Cond] = {}
        self.effect_to_action: dict[Cond, int] = {}
        self.preconds: dict[int, Cond] = {}
        self.failed_states: dict[int, list[State]] = {a: [] for a in range(self.num_actions)}
        self.succeeded_states: dict[int, list[State]] = {a: [] for a in range(self.num_actions)}

    def _infer_single_precond(self, action_id: int) -> Cond | None:
        if action_id in self.preconds or action_id not in self.effects:
            return self.preconds.get(action_id)
        reg, val = self.effects[action_id]
        genuine_fails = [s for s in self.failed_states[action_id] if s[reg] != val]
        succs = self.succeeded_states[action_id]
        if not genuine_fails or not succs:
            return None
        candidates = [
            (d, succs[0][d])
            for d in succs[0]
            if d != reg
            and all(s[d] == succs[0][d] for s in succs)
            and all(s[d] != succs[0][d] for s in genuine_fails)
        ]
        if len(candidates) == 1:
            self.preconds[action_id] = candidates[0]
            return candidates[0]
        return None

    def _probe(self, action_id: int) -> tuple[bool, State]:
        s_before = self.env.get_state()
        changed, s_after = self.env.step(action_id)
        if not changed:
            self.failed_states[action_id].append(s_before)
            return False, s_after
        self.succeeded_states[action_id].append(s_before)
        if action_id not in self.effects:
            reg = next(r for r in s_before if s_before[r] != s_after[r])
            val = s_after[reg]
            self.effects[action_id] = (reg, val)
            self.effect_to_action[(reg, val)] = action_id
        self._infer_single_precond(action_id)
        return True, s_after

    def _explore_single_flips(self, target: Cond) -> bool:
        """Only sweeps single-register flips (cannot coordinate 2-switch locks)."""
        swept: set[Cond] = set()
        pending: deque[Cond] = deque()

        def sweep(focus: Cond | None) -> bool:
            for a in [i for i in range(self.num_actions) if i not in self.effects]:
                if focus is not None and self.env.get_state()[focus[0]] != focus[1]:
                    act_r = self.effect_to_action.get(focus)
                    if act_r is not None:
                        self._probe(act_r)
                changed, _ = self._probe(a)
                if not changed:
                    continue
                eff = self.effects[a]
                if eff == target:
                    return True
                if eff not in swept and eff not in pending:
                    pending.append(eff)
                if focus is not None and eff[0] == focus[0] and eff[1] != focus[1]:
                    act_r = self.effect_to_action.get(focus)
                    if act_r is not None:
                        self._probe(act_r)
            return False

        if sweep(None):
            return True
        for eff in self.effect_to_action:
            if eff not in swept and eff not in pending:
                pending.append(eff)
        while pending and target not in self.effect_to_action:
            focus = pending.popleft()
            if focus in swept:
                continue
            swept.add(focus)
            # Single-switch baseline resets to isolate one register at a time.
            self.env.reset()
            act_id = self.effect_to_action.get(focus)
            if act_id is None:
                continue
            ok, _ = self._probe(act_id)
            if ok and sweep(focus):
                return True
        return target in self.effect_to_action

    def solve(self, goal: State) -> RunResult:
        try:
            for k, v in goal.items():
                if self.env.get_state()[k] == v:
                    continue
                if (k, v) not in self.effect_to_action:
                    if not self._explore_single_flips((k, v)):
                        return RunResult(False, self.env.calls, 0, [])
                act_id = self.effect_to_action[(k, v)]
                changed, _ = self._probe(act_id)
                if not changed:
                    if self._infer_single_precond(act_id) is None:
                        return RunResult(False, self.env.calls, 0, [])
            return RunResult(is_goal(self.env.get_state(), goal), self.env.calls, 0, [])
        except BudgetExhausted:
            return RunResult(False, self.env.calls, 0, [])


# ---------------------------------------------------------------------------
# Agent C: Tiny Neural 3-Primitive Core (PyTorch World Model + Mental What-If)
# ---------------------------------------------------------------------------
class TinyWorldModel(nn.Module):
    """Tiny ~6k-param MLP predicting (changed_prob, next_state) from (state, action_onehot)."""

    def __init__(self, num_regs: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.num_regs = num_regs
        self.num_actions = num_actions
        self.trunk = nn.Sequential(
            nn.Linear(num_regs + num_actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.changed_head = nn.Linear(hidden, 1)
        self.next_state_head = nn.Linear(hidden, num_regs)

    def forward(
        self, state_vec: torch.Tensor, action_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([state_vec, action_onehot], dim=-1))
        return self.changed_head(h).squeeze(-1), self.next_state_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def state_to_list(state: State, num_regs: int) -> list[float]:
    return [float(state[i]) for i in range(num_regs)]


class NeuralThreePrimitiveCore:
    """3-Primitive Reasoning Core backed by a TinyWorldModel MLP.

    - Persistence (#2): Replay buffer + TinyWorldModel weights + LIFO goal stack.
    - Boundary (#1): Online Adam retraining on real-world prediction contradictions,
      followed by mental 'what-if' simulation inside the MLP using input-gradient
      saliency + 1-bit/2-bit mental flips (zero real env.step calls).
    - Probing (#3): Active cumulative + toggle exploration when an action for a
      needed register flip has not yet been unlocked/observed.
    """

    def __init__(
        self, env: CompoundOpaqueVaultEnv, num_regs: int, trace: bool = False, seed: int = 42
    ) -> None:
        torch.manual_seed(seed)
        self.env = env
        self.num_regs = num_regs
        self.num_actions = env.num_actions()
        self.trace = trace

        self.model = TinyWorldModel(num_regs, self.num_actions, hidden=64)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.015)

        # Replay buffer: deduplicated (state_tuple, action_id) -> (changed_float, next_state_tuple)
        self.replay: dict[tuple[tuple[float, ...], int], tuple[float, tuple[float, ...]]] = {}
        self.effects: dict[int, Cond] = {}
        self.effect_to_action: dict[Cond, int] = {}
        self.mental_what_ifs = 0
        self.train_cycles = 0

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _action_onehot(self, action_id: int) -> torch.Tensor:
        vec = torch.zeros(self.num_actions, dtype=torch.float32)
        vec[action_id] = 1.0
        return vec

    @torch.no_grad()
    def _predict_changed_prob(self, state_vec: list[float], action_id: int) -> float:
        s_t = torch.tensor(state_vec, dtype=torch.float32).unsqueeze(0)
        a_t = self._action_onehot(action_id).unsqueeze(0)
        c_logit, _ = self.model(s_t, a_t)
        return torch.sigmoid(c_logit).item()

    def _train_world_model(self, max_epochs: int = 120, target_loss: float = 0.025) -> float:
        """Online Adam training on the replay buffer (weighted for rare changed=1 events)."""
        if not self.replay:
            return 0.0

        states: list[tuple[float, ...]] = []
        actions: list[list[float]] = []
        changed_targets: list[float] = []
        next_states: list[tuple[float, ...]] = []

        for (s_tup, act_id), (chg, nxt_tup) in self.replay.items():
            states.append(s_tup)
            a_vec = [0.0] * self.num_actions
            a_vec[act_id] = 1.0
            actions.append(a_vec)
            changed_targets.append(chg)
            next_states.append(nxt_tup)

        s_t = torch.tensor(states, dtype=torch.float32)
        a_t = torch.tensor(actions, dtype=torch.float32)
        c_t = torch.tensor(changed_targets, dtype=torch.float32)
        n_t = torch.tensor(next_states, dtype=torch.float32)

        n_pos = max(1.0, float(c_t.sum().item()))
        n_neg = max(1.0, float((1.0 - c_t).sum().item()))
        pos_weight = torch.tensor([min(8.0, n_neg / n_pos)], dtype=torch.float32)
        bce_changed = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        bce_next = nn.BCEWithLogitsLoss()

        loss_val = 0.0
        for _ in range(max_epochs):
            self.optimizer.zero_grad()
            c_logits, n_logits = self.model(s_t, a_t)
            loss = bce_changed(c_logits, c_t) + 0.5 * bce_next(n_logits, n_t)
            loss.backward()
            self.optimizer.step()
            loss_val = loss.item()
            if loss_val < target_loss:
                break

        self.train_cycles += 1
        return loss_val

    def _step_and_learn(
        self, action_id: int, *, retrain_on_surprise: bool = True
    ) -> tuple[bool, State, bool]:
        """Execute a real env.step(), record into replay buffer, and retrain on surprise."""
        s_before = self.env.get_state()
        s_vec = state_to_list(s_before, self.num_regs)
        pred_prob = self._predict_changed_prob(s_vec, action_id) if self.train_cycles > 0 else 0.5

        changed, s_after = self.env.step(action_id)
        n_vec = state_to_list(s_after, self.num_regs)
        self.replay[(tuple(s_vec), action_id)] = (1.0 if changed else 0.0, tuple(n_vec))

        if changed and action_id not in self.effects:
            reg = next(r for r in s_before if s_before[r] != s_after[r])
            val = s_after[reg]
            self.effects[action_id] = (reg, val)
            self.effect_to_action[(reg, val)] = action_id
            self._log(
                f"      [Effect discovered] action #{action_id} -> set r{reg} = {val}"
            )

        surprised = (
            self.train_cycles > 0
            and (((pred_prob >= 0.5) != changed) or abs(pred_prob - (1.0 if changed else 0.0)) > 0.35)
        )
        if surprised and retrain_on_surprise:
            loss = self._train_world_model()
            self._log(
                f"      [Boundary #1 contradiction] action #{action_id}: predicted P(pass)={pred_prob:.2f}, "
                f"real={'PASS' if changed else 'FAIL'} -> retrained MLP (loss={loss:.4f}, buf={len(self.replay)})"
            )
        return changed, s_after, surprised

    def _mental_what_if(
        self, cur_state: State, action_id: int, target_reg: int
    ) -> list[Cond] | None:
        """Pure mental simulation inside the PyTorch MLP (ZERO real env.step calls).

        1. Computes input-gradient saliency |d(logit_changed)/d(state)|.
        2. Tests 1-bit mental flips in saliency order.
        3. If no 1-bit flip unlocks the prediction, tests 2-bit mental flips
           (AND combinations) ranked by combined saliency.
        """
        s_list = state_to_list(cur_state, self.num_regs)
        s_tensor = torch.tensor(s_list, dtype=torch.float32, requires_grad=True)
        a_onehot = self._action_onehot(action_id)

        c_logit, _ = self.model(s_tensor.unsqueeze(0), a_onehot.unsqueeze(0))
        self.mental_what_ifs += 1
        base_prob = torch.sigmoid(c_logit).item()
        if base_prob >= 0.65:
            return []

        c_logit.backward()
        assert s_tensor.grad is not None
        saliency = s_tensor.grad.abs().detach().tolist()

        # Rank candidate registers by descending input-gradient saliency, excluding
        # flips directly contradicted by observed real successes in the replay buffer.
        succ_states = [
            s_tup
            for (s_tup, a_id), (chg, _) in self.replay.items()
            if a_id == action_id and chg > 0.5
        ]
        other_regs = [
            r
            for r in range(self.num_regs)
            if r != target_reg
            and (
                not succ_states
                or all(int(s[r]) == 1 - cur_state[r] for s in succ_states)
            )
        ]
        other_regs.sort(key=lambda r: saliency[r], reverse=True)
        if not other_regs:
            return None

        # 1. Try 1-bit mental flips.
        one_bit_states: list[list[float]] = []
        one_bit_conds: list[Cond] = []
        for r in other_regs:
            flipped_val = 1 - cur_state[r]
            cand = list(s_list)
            cand[r] = float(flipped_val)
            one_bit_states.append(cand)
            one_bit_conds.append((r, flipped_val))

        with torch.no_grad():
            s_batch = torch.tensor(one_bit_states, dtype=torch.float32)
            a_batch = a_onehot.unsqueeze(0).expand(len(one_bit_states), -1)
            probs = torch.sigmoid(self.model(s_batch, a_batch)[0]).tolist()
            self.mental_what_ifs += len(one_bit_states)

        best_1_idx = max(range(len(probs)), key=lambda i: probs[i])
        if probs[best_1_idx] >= 0.70:
            cond = one_bit_conds[best_1_idx]
            self._log(
                f"    [Mental What-If] action #{action_id} (1-switch unlock, "
                f"P={probs[best_1_idx]:.2f}, sal={saliency[cond[0]]:.2f}): requires r{cond[0]}=={cond[1]}"
            )
            return [cond]

        # 2. Try 2-bit mental flips (2-switch AND locks), ranked by combined saliency.
        pairs: list[tuple[float, int, int]] = []
        for idx_i, r1 in enumerate(other_regs):
            for r2 in other_regs[idx_i + 1 :]:
                pairs.append((saliency[r1] + saliency[r2], r1, r2))
        pairs.sort(reverse=True)

        two_bit_states: list[list[float]] = []
        two_bit_conds: list[tuple[Cond, Cond]] = []
        for _, r1, r2 in pairs:
            v1, v2 = 1 - cur_state[r1], 1 - cur_state[r2]
            cand = list(s_list)
            cand[r1] = float(v1)
            cand[r2] = float(v2)
            two_bit_states.append(cand)
            two_bit_conds.append(((r1, v1), (r2, v2)))

        if two_bit_states:
            with torch.no_grad():
                s_batch = torch.tensor(two_bit_states, dtype=torch.float32)
                a_batch = a_onehot.unsqueeze(0).expand(len(two_bit_states), -1)
                probs2 = torch.sigmoid(self.model(s_batch, a_batch)[0]).tolist()
                self.mental_what_ifs += len(two_bit_states)

            best_2_idx = max(range(len(probs2)), key=lambda i: probs2[i])
            if probs2[best_2_idx] >= 0.70:
                c1, c2 = two_bit_conds[best_2_idx]
                self._log(
                    f"    [Mental What-If] action #{action_id} (2-SWITCH AND LOCK, "
                    f"P={probs2[best_2_idx]:.2f}, sal=[{saliency[c1[0]]:.2f}, {saliency[c2[0]]:.2f}]): "
                    f"requires r{c1[0]}=={c1[1]} AND r{c2[0]}=={c2[1]}"
                )
                return [c1, c2]

        return None

    def _explore_for_target(self, target: Cond) -> bool:
        """Probing (#3): actively discover unknown actions via cumulative switch activation
        + targeted single-switch toggles to expose both AND(1, 1) and AND(1, 0) locks.
        """
        self._log(f"    -> Unknown action for r{target[0]}={target[1]}; probing real env...")

        def sweep_unknown(keep_on: set[int]) -> bool:
            """Sweep unknown actions while keeping registers in keep_on turned ON."""
            for a in [i for i in range(self.num_actions) if i not in self.effects]:
                changed, _s_after, _ = self._step_and_learn(a, retrain_on_surprise=False)
                if not changed:
                    continue
                reg, val = self.effects[a]
                if (reg, val) == target:
                    return True
                # If an inverse action turned OFF a register we're holding ON, restore it
                # so compound locks stay exposed during the rest of the sweep.
                if reg in keep_on and val == 0 and (reg, 1) in self.effect_to_action:
                    self._step_and_learn(self.effect_to_action[(reg, 1)], retrain_on_surprise=False)
                elif val == 1:
                    keep_on.add(reg)
            return False

        # Track registers currently ON in the real state.
        keep_on = {r for r, v in self.env.get_state().items() if v == 1}

        # Phase A: Cumulative ON sweeps (unlocks single locks + AND(a=1, b=1) locks).
        while target not in self.effect_to_action:
            before_count = len(self.effects)
            if sweep_unknown(keep_on):
                break
            # Turn ON any known register that is currently 0 to expose compound locks.
            turned_on_any = False
            cur = self.env.get_state()
            for r in range(self.num_regs):
                if cur[r] == 0 and (r, 1) in self.effect_to_action:
                    ok, _, _ = self._step_and_learn(
                        self.effect_to_action[(r, 1)], retrain_on_surprise=False
                    )
                    if ok:
                        keep_on.add(r)
                        turned_on_any = True
            if not turned_on_any and len(self.effects) == before_count:
                break

        # Phase B: If target still locked, toggle individual ON registers OFF one at a time
        # (exposes compound locks requiring a=1 AND b=0, e.g., r3==1 AND r0==0).
        if target not in self.effect_to_action:
            on_regs = sorted(r for r, v in self.env.get_state().items() if v == 1)
            for r in on_regs:
                if (r, 0) not in self.effect_to_action:
                    continue
                ok_off, _, _ = self._step_and_learn(
                    self.effect_to_action[(r, 0)], retrain_on_surprise=False
                )
                if not ok_off:
                    continue
                keep_now = {k for k, v in self.env.get_state().items() if v == 1}
                if sweep_unknown(keep_now):
                    break
                # Restore r=1 if possible before trying the next toggle.
                if (r, 1) in self.effect_to_action and self.env.get_state()[r] == 0:
                    self._step_and_learn(self.effect_to_action[(r, 1)], retrain_on_surprise=False)

        loss = self._train_world_model()
        self._log(
            f"    -> Trained TinyWorldModel on {len(self.replay)} real transitions (loss={loss:.4f})"
        )
        return target in self.effect_to_action

    def _probe_negatives_for_action(self, action_id: int, target_reg: int) -> None:
        """If mental what-if cannot find a clear unlock condition yet, collect a few
        targeted real probes around action_id and retrain the MLP online.
        """
        cur = self.env.get_state()
        for r in range(self.num_regs):
            if r == target_reg:
                continue
            desired = 1 - cur[r]
            flip_act = self.effect_to_action.get((r, desired))
            if flip_act is None:
                continue
            ok, _, _ = self._step_and_learn(flip_act, retrain_on_surprise=False)
            if ok:
                self._step_and_learn(action_id, retrain_on_surprise=False)
                # Try restoring r so we isolate single vs. compound effects cleanly.
                back_act = self.effect_to_action.get((r, cur[r]))
                if back_act is not None and self.env.get_state()[r] != cur[r]:
                    self._step_and_learn(back_act, retrain_on_surprise=False)
        self._train_world_model()

    def _topological_order(
        self, base_order: list[int], precedences: list[tuple[int, int]]
    ) -> list[int]:
        remaining = list(base_order)
        ordered: list[int] = []
        edges = set(precedences)
        while remaining:
            ready = [
                g
                for g in remaining
                if not any(b in remaining for b, a in edges if a == g)
            ]
            pick = ready[0] if ready else remaining[0]
            ordered.append(pick)
            remaining.remove(pick)
        return ordered

    def solve(self, goal: State) -> RunResult:
        # Order initially-satisfied goals first so Sussman conflicts surface clearly,
        # then resolve them via clobber-driven topological reordering.
        init_state = self.env.get_state()
        base_order = sorted(
            goal.keys(), key=lambda k: (0 if init_state[k] == goal[k] else 1, k)
        )
        precedences: list[tuple[int, int]] = []
        attempt = 0

        try:
            while True:
                attempt += 1
                state = self.env.get_state() if attempt == 1 else self.env.reset()
                goal_order = self._topological_order(base_order, precedences)
                self._log(
                    f"--- Plan Attempt #{attempt} | Goal order: "
                    + ", ".join(f"r{k}={goal[k]}" for k in goal_order)
                    + (" | env.reset()" if attempt > 1 else "")
                    + " ---"
                )

                plan: list[int] = []
                achieved: set[int] = set()
                clobber_edge: tuple[int, int] | None = None
                needs_clean_replay = False

                for top_k in goal_order:
                    top_val = goal[top_k]
                    if state[top_k] == top_val:
                        achieved.add(top_k)
                        self._log(f"  [Skip] r{top_k}={top_val} already satisfied (locked).")
                        continue

                    stack: list[Cond] = [(top_k, top_val)]
                    seen_subgoals: set[Cond] = set()

                    while stack:
                        k, v = stack[-1]
                        if state[k] == v:
                            stack.pop()
                            continue

                        role = "Main goal" if len(stack) == 1 else f"Subgoal (depth {len(stack) - 1})"
                        self._log(f"  [{role}] Active target: r{k} -> {v}")

                        # Sussman clobber detection on already-achieved goals.
                        if k in achieved and goal[k] != v:
                            requester = top_k
                            for sk, _ in reversed(stack[:-1]):
                                if sk in goal and sk not in achieved and sk != k:
                                    requester = sk
                                    break
                            self._log(
                                f"    ! CLOBBER detected: setting r{k}={v} would undo "
                                f"achieved goal r{k}={goal[k]}."
                            )
                            self._log(
                                f"    ! Backtracking via env.reset(): schedule "
                                f"'r{requester}={goal[requester]}' before 'r{k}={goal[k]}'."
                            )
                            clobber_edge = (requester, k)
                            break

                        # Discover missing causal action via active probing.
                        if (k, v) not in self.effect_to_action:
                            found = self._explore_for_target((k, v))
                            if not found:
                                return RunResult(False, self.env.calls, self.mental_what_ifs, [])
                            self._log("    -> Discovery complete; resetting for clean plan.")
                            needs_clean_replay = True
                            break

                        act_id = self.effect_to_action[(k, v)]

                        # Consult Neural World Model FIRST (mental what-if, 0 real steps).
                        pred_prob = self._predict_changed_prob(
                            state_to_list(state, self.num_regs), act_id
                        )
                        if pred_prob < 0.50:
                            conds = self._mental_what_if(state, act_id, target_reg=k)
                            if conds:
                                unmet = [c for c in conds if state[c[0]] != c[1]]
                                if unmet and not any(c in seen_subgoals for c in unmet):
                                    for c in reversed(unmet):
                                        seen_subgoals.add(c)
                                        stack.append(c)
                                    continue
                                # If mental what-if cycled, fall through to ground truth in real env!

                        # Execute in real environment and check for contradiction/surprise.
                        self._log(f"    Execute real action #{act_id} (for r{k}->{v}, pred P={pred_prob:.2f}) ...")
                        changed, nxt, _ = self._step_and_learn(act_id, retrain_on_surprise=True)
                        if changed:
                            state = nxt
                            plan.append(act_id)
                            stack.pop()
                            self._log(f"    -> VALID | New state: {state}")
                            continue

                        # Real execution failed (contradiction): query mental what-if after retraining!
                        conds = self._mental_what_if(state, act_id, target_reg=k)
                        if conds:
                            unmet = [c for c in conds if state[c[0]] != c[1]]
                            if unmet and not any(c in seen_subgoals for c in unmet):
                                for c in reversed(unmet):
                                    seen_subgoals.add(c)
                                    stack.append(c)
                                continue

                        # If MLP still unsure or cycling, gather targeted probes, retrain, and reset cleanly.
                        self._probe_negatives_for_action(act_id, target_reg=k)
                        needs_clean_replay = True
                        break

                    if clobber_edge is not None or needs_clean_replay:
                        break
                    achieved.add(top_k)

                if needs_clean_replay:
                    continue

                if clobber_edge is None and is_goal(state, goal):
                    self._log(f"  => GOAL REACHED in {len(plan)} verified moves!")
                    return RunResult(True, self.env.calls, self.mental_what_ifs, plan)

                if clobber_edge is None or clobber_edge in precedences:
                    return RunResult(False, self.env.calls, self.mental_what_ifs, [])
                precedences.append(clobber_edge)

        except BudgetExhausted:
            return RunResult(False, self.env.calls, self.mental_what_ifs, [])


def verify_plan(
    num_regs: int,
    start: State,
    goal: State,
    preconds: dict[tuple[int, int], list[Cond]],
    plan: list[int],
    seed: int = 42,
) -> bool:
    env = CompoundOpaqueVaultEnv(num_regs, start, preconds, seed=seed, budget=len(plan) + 1)
    state = env.reset()
    for act in plan:
        changed, state = env.step(act)
        if not changed:
            return False
    return is_goal(state, goal)


def main() -> None:
    t0 = time.perf_counter()

    # Stage 1: 5-Register 2-Switch Sussman Trap (10 opaque actions)
    s1_n = 5
    s1_start: State = {i: 0 for i in range(s1_n)}
    s1_goal: State = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}
    s1_preconds: dict[tuple[int, int], list[Cond]] = {
        (2, 1): [(0, 1), (1, 1)],  # 2-switch AND lock + double Sussman trap (goal wants r0=0, r1=0)
        (3, 1): [(2, 1)],          # 1-switch downstream lock
        (4, 1): [(3, 1), (0, 0)],  # 2-switch AND lock requiring r0 restored to 0
    }

    # Stage 2: 10-Register Compound Vault (20 opaque actions, multiple 2-switch locks & depth-8 chain)
    s2_n = 10
    s2_start: State = {i: 0 for i in range(s2_n)}
    s2_goal: State = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 1, 6: 1, 7: 0, 8: 1, 9: 1}
    s2_preconds: dict[tuple[int, int], list[Cond]] = {
        (2, 1): [(0, 1), (1, 1)],  # 2-switch AND lock + double Sussman trap (r0=0, r1=0)
        (3, 1): [(2, 1)],
        (4, 1): [(3, 1)],          # temporary flip (goal wants r4=0)
        (5, 1): [(3, 1), (4, 1)],  # 2-switch AND lock + Sussman trap (r4=0)
        (6, 1): [(5, 1), (0, 0)],  # 2-switch AND lock requiring r0 restored to 0
        (7, 1): [(6, 1)],          # temporary flip (goal wants r7=0)
        (8, 1): [(6, 1), (7, 1)],  # 2-switch AND lock + Sussman trap (r7=0)
        (9, 1): [(8, 1), (4, 0)],  # 2-switch AND lock requiring r4 restored to 0
    }

    s1_env_neural = CompoundOpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET)
    s1_neural_core = NeuralThreePrimitiveCore(s1_env_neural, s1_n, trace=True, seed=42)

    s2_env_neural = CompoundOpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET)
    s2_neural_core = NeuralThreePrimitiveCore(s2_env_neural, s2_n, trace=False, seed=42)

    print("=" * 88)
    print(
        f"TinyWorldModel Parameter Count: "
        f"Stage 1 (5-reg) = {s1_neural_core.model.param_count():,} params | "
        f"Stage 2 (10-reg) = {s2_neural_core.model.param_count():,} params"
    )
    print("=" * 88)
    print("STAGE 1 TRACE: 5-Register 2-Switch Sussman Trap (Tiny Neural 3-Primitive Core)")
    print("=" * 88)
    print(f"Start: {s1_start}")
    print(f"Goal : {s1_goal}\n")

    s1_neural = s1_neural_core.solve(s1_goal)
    assert s1_neural.solved and verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_neural.plan)

    s1_bfs = solve_bfs(
        CompoundOpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET), s1_goal
    )
    if s1_bfs.solved:
        assert verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_bfs.plan)

    s1_single = SingleSwitchCore(
        CompoundOpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET)
    ).solve(s1_goal)

    s2_bfs = solve_bfs(
        CompoundOpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET), s2_goal
    )
    s2_single = SingleSwitchCore(
        CompoundOpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET)
    ).solve(s2_goal)
    s2_neural = s2_neural_core.solve(s2_goal)
    assert s2_neural.solved and verify_plan(s2_n, s2_start, s2_goal, s2_preconds, s2_neural.plan)

    elapsed = time.perf_counter() - t0
    print()
    print("=" * 88)
    print(
        f"SUMMARY TABLE (Strict Budget: {BUDGET} real env.step calls | Total runtime: {elapsed:.2f}s)"
    )
    print("=" * 88)
    header = (
        f"{'Stage':<27} | {'Agent':<21} | {'Solved':<6} | "
        f"{'Real Steps':>10} | {'Mental What-Ifs':>15} | {'Plan Len':>8}"
    )
    print(header)
    print("-" * len(header))

    rows = [
        ("Stage 1: 5-Reg 2-Sw (10a)", "Brute-Force BFS", s1_bfs),
        ("Stage 1: 5-Reg 2-Sw (10a)", "Single-Switch Core", s1_single),
        ("Stage 1: 5-Reg 2-Sw (10a)", "Tiny Neural Core", s1_neural),
        ("Stage 2: 10-Reg Cmpd (20a)", "Brute-Force BFS", s2_bfs),
        ("Stage 2: 10-Reg Cmpd (20a)", "Single-Switch Core", s2_single),
        ("Stage 2: 10-Reg Cmpd (20a)", "Tiny Neural Core", s2_neural),
    ]
    for stage_name, agent_name, res in rows:
        solved_str = "Y" if res.solved else "N"
        plan_str = str(len(res.plan)) if res.solved else "-"
        print(
            f"{stage_name:<27} | {agent_name:<21} | {solved_str:<6} | "
            f"{res.real_calls:>10} | {res.mental_what_ifs:>15} | {plan_str:>8}"
        )


if __name__ == "__main__":
    main()
