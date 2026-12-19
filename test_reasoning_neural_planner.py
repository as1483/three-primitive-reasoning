"""Minimal standalone test of a Pure Neural 3-Primitive Reasoning Core
(TinyWorldModel + TinyNeuralPlanner + Hindsight Self-Training + Mental Beam Search)
with ZERO hand-written planner rules, ZERO goal stack, ZERO clobber detector,
ZERO switch enumerator, and ZERO action-effect dictionary.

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
StateTup = tuple[int, ...]
Cond = tuple[int, int]
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the real env.step call budget."""


@dataclass(frozen=True)
class _HiddenAction:
    reg: int
    val: int
    preconds: tuple[Cond, ...] = ()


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


def to_tup(state: State, num_regs: int) -> StateTup:
    return tuple(state[i] for i in range(num_regs))


def to_floats(s_tup: StateTup) -> list[float]:
    return [float(v) for v in s_tup]


@dataclass
class RunResult:
    solved: bool
    real_calls: int
    mental_nodes: int
    plan: list[int]


# ---------------------------------------------------------------------------
# Baseline A: Brute-Force BFS (strictly via env.reset + env.step replay)
# ---------------------------------------------------------------------------
def solve_bfs(env: CompoundOpaqueVaultEnv, goal: State, num_regs: int) -> RunResult:
    init_state = env.get_state()
    if is_goal(init_state, goal):
        return RunResult(True, env.calls, 0, [])

    num_actions = env.num_actions()
    visited = {to_tup(init_state, num_regs)}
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
                key = to_tup(nxt, num_regs)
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
# Network 1: TinyWorldModel (Persistence #2)
# ---------------------------------------------------------------------------
class TinyWorldModel(nn.Module):
    """Tiny 2-layer MLP: (state, action_onehot) -> (changed_logit, flip_delta_logits)."""

    def __init__(self, num_regs: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(num_regs + num_actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.changed_head = nn.Linear(hidden, 1)
        self.delta_head = nn.Linear(hidden, num_regs)

    def forward(
        self, state_vec: torch.Tensor, action_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([state_vec, action_onehot], dim=-1))
        return self.changed_head(h).squeeze(-1), self.delta_head(h)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Network 2: TinyNeuralPlanner (Learned Multi-Step Policy & Value/Distance)
# ---------------------------------------------------------------------------
class TinyNeuralPlanner(nn.Module):
    """Tiny 2-layer MLP: (current_state, goal_state) -> (action_logits, pred_dist)."""

    def __init__(self, num_regs: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(2 * num_regs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(hidden, num_actions)
        self.dist_head = nn.Linear(hidden, 1)

    def forward(
        self, cur_state: torch.Tensor, goal_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Condition on (current_state, goal_delta) so learned policy/distance
        # generalizes cleanly to unseen multi-register goals (same 2*N input dim).
        h = self.trunk(torch.cat([cur_state, goal_state - cur_state], dim=-1))
        return self.action_head(h), self.dist_head(h).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Pure Neural 3-Primitive Core (Zero hand-written planner rules)
# ---------------------------------------------------------------------------
class PureNeuralReasoningCore:
    """Pure neural reasoning core built from 3 primitives:
      - Boundary (#1): Online retraining on real-world prediction contradictions.
      - Persistence (#2): Replay buffer, TinyWorldModel, TinyNeuralPlanner,
        and hindsight experience memory.
      - Probing (#3): Curiosity/novelty probing in reality + neural-guided
        mental beam search in imagination.

    Anti-cheating audit:
      - NO Python goal stack or subgoal list.
      - NO clobber detector or topological goal reordering.
      - NO hardcoded 1-bit / 2-bit mental switch-flipping loop.
      - NO hardcoded action -> (reg, val) dictionary.
    """

    def __init__(
        self,
        env: CompoundOpaqueVaultEnv,
        num_regs: int,
        *,
        trace: bool = False,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.env = env
        self.num_regs = num_regs
        self.num_actions = env.num_actions()
        self.trace = trace

        self.world_model = TinyWorldModel(num_regs, self.num_actions, hidden=64)
        self.world_opt = torch.optim.Adam(self.world_model.parameters(), lr=0.015)

        self.planner = TinyNeuralPlanner(num_regs, self.num_actions, hidden=64)
        self.planner_opt = torch.optim.Adam(self.planner.parameters(), lr=0.015)

        # Replay buffer: (s_tup, action_id) -> (changed_bool, s_next_tup)
        self.replay: dict[tuple[StateTup, int], tuple[bool, StateTup]] = {}
        # Pure visitation & novelty stats (no semantic action-effect mapping):
        self.state_visits: dict[StateTup, int] = {}
        self.action_ever_changed: list[bool] = [False] * self.num_actions
        # Hindsight dataset: (s_cur, s_goal) -> (best_dist, best_action)
        self.hindsight: dict[tuple[StateTup, StateTup], tuple[int, int]] = {}
        # Precomputed identity matrix for fast action one-hot encoding.
        self._eye_actions = torch.eye(self.num_actions, dtype=torch.float32)

        self.mental_nodes = 0
        self.world_trained = False
        self.planner_trained = False

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    # --- Real environment interaction & hindsight recording -----------------
    def _record_transition(
        self, s_before: StateTup, act: int, changed: bool, s_after: StateTup
    ) -> None:
        self.replay[(s_before, act)] = (changed, s_after)
        self.state_visits[s_before] = self.state_visits.get(s_before, 0) + 1
        self.state_visits[s_after] = self.state_visits.get(s_after, 0) + 1
        if changed:
            self.action_ever_changed[act] = True

    def _ingest_trajectory_hindsight(
        self, traj: list[tuple[StateTup, int, StateTup]], max_horizon: int = 16
    ) -> int:
        """Extract clean, loop-free (s_i, s_j) -> (a_i, j - i) hindsight pairs."""
        if not traj:
            return 0

        # Strip state-revisit cycles so hindsight distances aren't polluted by detours.
        states: list[StateTup] = [traj[0][0]]
        actions: list[int] = []
        seen_idx: dict[StateTup, int] = {traj[0][0]: 0}
        for _cur, act, nxt in traj:
            if nxt in seen_idx:
                cut = seen_idx[nxt]
                for removed in states[cut + 1 :]:
                    seen_idx.pop(removed, None)
                states = states[: cut + 1]
                actions = actions[:cut]
            else:
                seen_idx[nxt] = len(states)
                states.append(nxt)
                actions.append(act)

        added = 0
        n = len(actions)
        for i in range(n):
            s_i = states[i]
            a_i = actions[i]
            limit = min(n, i + max_horizon)
            for j in range(i + 1, limit + 1):
                s_j = states[j]
                dist = j - i
                prev = self.hindsight.get((s_i, s_j))
                if prev is None or dist < prev[0]:
                    self.hindsight[(s_i, s_j)] = (dist, a_i)
                    added += 1
        return added

    # --- Online Neural Training (World Model + Hindsight Planner) -----------
    def _train_world_model(self, max_epochs: int = 140, target_loss: float = 0.020) -> float:
        if not self.replay:
            return 0.0

        s_rows: list[list[float]] = []
        a_ids: list[int] = []
        c_rows: list[float] = []
        d_rows: list[list[float]] = []

        for (s_tup, act_id), (chg, n_tup) in self.replay.items():
            s_rows.append(to_floats(s_tup))
            a_ids.append(act_id)
            c_rows.append(1.0 if chg else 0.0)
            # Residual delta target: 1.0 where bit flipped, 0.0 where unchanged.
            d_rows.append([1.0 if s_tup[i] != n_tup[i] else 0.0 for i in range(self.num_regs)])

        s_t = torch.tensor(s_rows, dtype=torch.float32)
        a_t = self._eye_actions[a_ids]
        c_t = torch.tensor(c_rows, dtype=torch.float32)
        d_t = torch.tensor(d_rows, dtype=torch.float32)

        pos_mask = c_t > 0.5
        # Inverse-frequency sample weights so newly unlocked rare actions aren't drowned
        # out by hundreds of earlier transitions in the replay buffer.
        pos_counts: dict[int, int] = {}
        for act_id, chg_v in zip(a_ids, c_rows):
            if chg_v > 0.5:
                pos_counts[act_id] = pos_counts.get(act_id, 0) + 1
        sample_w = [
            min(25.0, len(c_rows) / max(1.0, 2.0 * self.num_actions * pos_counts[act_id]))
            if chg_v > 0.5
            else 1.0
            for act_id, chg_v in zip(a_ids, c_rows)
        ]
        sw_t = torch.tensor(sample_w, dtype=torch.float32)
        bce_none = nn.BCEWithLogitsLoss(reduction="none")
        bce_delta = nn.BCEWithLogitsLoss()

        loss_val = 0.0
        for _ in range(max_epochs):
            self.world_opt.zero_grad()
            c_logits, d_logits = self.world_model(s_t, a_t)
            loss_c = (bce_none(c_logits, c_t) * sw_t).mean()
            loss_d = bce_delta(d_logits[pos_mask], d_t[pos_mask]) if pos_mask.any() else 0.0
            loss = loss_c + loss_d
            loss.backward()
            self.world_opt.step()
            loss_val = loss.item()
            if loss_val < target_loss and (not pos_mask.any() or bool((c_logits[pos_mask] > 0.5).all().item())):
                break

        self.world_trained = True
        return loss_val

    @staticmethod
    def _decode_next(cur_s: StateTup, flip_bits: list[int]) -> StateTup:
        return tuple(cur_s[i] ^ flip_bits[i] for i in range(len(cur_s)))

    @torch.no_grad()
    def _generate_mental_hindsight(
        self, num_rollouts: int = 12, rollout_len: int = 10
    ) -> int:
        """Roll out short high-confidence trajectories inside TinyWorldModel to
        augment TinyNeuralPlanner's hindsight memory (zero real env.step calls).
        """
        if not self.world_trained or not self.state_visits or len(self.hindsight) >= 2500:
            return 0

        known_states = list(self.state_visits.keys())
        added = 0
        for _ in range(num_rollouts):
            cur = self.rng.choice(known_states)
            traj: list[tuple[StateTup, int, StateTup]] = []
            visited_local = {cur}
            for _step in range(rollout_len):
                s_batch = torch.tensor(to_floats(cur), dtype=torch.float32).unsqueeze(0).expand(
                    self.num_actions, -1
                )
                c_logits, d_logits = self.world_model(s_batch, self._eye_actions)
                probs = torch.sigmoid(c_logits).tolist()
                confident = [a for a, p in enumerate(probs) if p >= 0.90]
                if not confident:
                    break
                flip_bits = (torch.sigmoid(d_logits) >= 0.5).int().tolist()
                novel = [a for a in confident if self._decode_next(cur, flip_bits[a]) not in visited_local]
                act = self.rng.choice(novel if novel else confident)
                nxt = self._decode_next(cur, flip_bits[act])
                if nxt == cur:
                    break
                traj.append((cur, act, nxt))
                visited_local.add(nxt)
                cur = nxt
            added += self._ingest_trajectory_hindsight(traj, max_horizon=rollout_len)
        return added

    def _train_planner(self, max_epochs: int = 120, target_loss: float = 0.12) -> float:
        if not self.hindsight:
            return 0.0

        items = list(self.hindsight.items())
        if len(items) > 2000:
            # Stratified sample across distances so long-horizon Sussman pairs are kept.
            by_dist: dict[int, list[tuple[tuple[StateTup, StateTup], tuple[int, int]]]] = {}
            for kv in items:
                by_dist.setdefault(kv[1][0], []).append(kv)
            per_bucket = max(1, 2000 // max(1, len(by_dist)))
            sampled: list[tuple[tuple[StateTup, StateTup], tuple[int, int]]] = []
            for bucket in by_dist.values():
                if len(bucket) <= per_bucket:
                    sampled.extend(bucket)
                else:
                    sampled.extend(self.rng.sample(bucket, per_bucket))
            items = sampled

        cur_rows = [to_floats(s_i) for (s_i, _), _ in items]
        goal_rows = [to_floats(s_j) for (_, s_j), _ in items]
        act_targets = [act for _, (_, act) in items]
        dist_targets = [float(dist) for _, (dist, _) in items]

        cur_t = torch.tensor(cur_rows, dtype=torch.float32)
        goal_t = torch.tensor(goal_rows, dtype=torch.float32)
        act_t = torch.tensor(act_targets, dtype=torch.long)
        dist_t = torch.tensor(dist_targets, dtype=torch.float32)

        # Self-consistency anchors: distance from any visited state to itself is 0.
        anchor_states = list(self.state_visits.keys())
        if len(anchor_states) > 128:
            anchor_states = self.rng.sample(anchor_states, 128)
        anc_t = torch.tensor([to_floats(s) for s in anchor_states], dtype=torch.float32)
        anc_zero = torch.zeros(len(anchor_states), dtype=torch.float32)

        ce_loss = nn.CrossEntropyLoss()
        mse_loss = nn.SmoothL1Loss()

        loss_val = 0.0
        for _ in range(max_epochs):
            self.planner_opt.zero_grad()
            a_logits, d_pred = self.planner(cur_t, goal_t)
            _, d_anc = self.planner(anc_t, anc_t)
            loss = (
                ce_loss(a_logits, act_t)
                + 0.35 * mse_loss(d_pred, dist_t)
                + 0.35 * mse_loss(d_anc, anc_zero)
            )
            loss.backward()
            self.planner_opt.step()
            loss_val = loss.item()
            if loss_val < target_loss:
                break

        self.planner_trained = True
        return loss_val

    def _retrain_all(self, reason: str) -> None:
        w_loss = self._train_world_model()
        mental_added = self._generate_mental_hindsight(num_rollouts=12, rollout_len=10)
        p_loss = self._train_planner()
        self._log(
            f"  [Retrain: {reason}] WorldModel loss={w_loss:.4f} (buf={len(self.replay)}) | "
            f"Planner loss={p_loss:.4f} (hindsight={len(self.hindsight)}, +{mental_added} mental)"
        )

    # --- Mental Planning Loop (Neural-Guided Beam Search inside WorldModel) --
    @torch.no_grad()
    def _plan_in_imagination(
        self,
        start_tup: StateTup,
        goal_tup: StateTup,
        *,
        beam_width: int = 12,
        top_k: int = 6,
        max_depth: int = 20,
    ) -> list[int] | None:
        """Purely neural-guided mental beam search inside TinyWorldModel (0 real steps).

        For each state in the beam:
        1. TinyWorldModel predicts which actions are unlocked (P(changed) >= 0.5)
           and their residual bit-flip delta.
        2. TinyNeuralPlanner scores unlocked actions via action_logits and selects
           only the top-k highest-scoring unlocked actions.
        3. Imagined successor states are ranked strictly by TinyNeuralPlanner's
           pred_dist_to_goal, keeping the top beam_width states per depth.
        """
        if not self.world_trained or not self.planner_trained:
            return None
        if start_tup == goal_tup:
            return []

        goal_t_single = torch.tensor(to_floats(goal_tup), dtype=torch.float32)
        beam: list[tuple[StateTup, list[int]]] = [(start_tup, [])]
        visited_imagined: set[StateTup] = {start_tup}

        for _depth in range(max_depth):
            if not beam:
                break

            b_size = len(beam)
            b_states = torch.tensor(
                [to_floats(s) for s, _ in beam], dtype=torch.float32
            )
            b_goals = goal_t_single.unsqueeze(0).expand(b_size, -1)

            # 1. Batched planner policy logits for current beam.
            action_logits, _ = self.planner(b_states, b_goals)

            # 2. Batched world-model rollout for all (beam_state, action) pairs.
            ws_t = b_states.unsqueeze(1).expand(b_size, self.num_actions, self.num_regs).reshape(
                b_size * self.num_actions, self.num_regs
            )
            wa_t = self._eye_actions.unsqueeze(0).expand(b_size, self.num_actions, self.num_actions).reshape(
                b_size * self.num_actions, self.num_actions
            )
            c_logits, d_logits = self.world_model(ws_t, wa_t)
            c_probs = torch.sigmoid(c_logits).view(b_size, self.num_actions)
            flip_bits = (torch.sigmoid(d_logits) >= 0.5).int().view(b_size, self.num_actions, self.num_regs)

            # 3. Mask locked actions, then pick top-k unlocked actions per planner logits.
            masked_logits = action_logits.masked_fill(c_probs < 0.50, -1e9)
            k_eff = min(top_k, self.num_actions)
            top_vals, top_acts = torch.topk(masked_logits, k=k_eff, dim=-1)

            candidates: dict[StateTup, list[int]] = {}
            for idx, (cur_s, path) in enumerate(beam):
                for j in range(k_eff):
                    if top_vals[idx, j].item() < -1e8:
                        break
                    act = int(top_acts[idx, j].item())
                    self.mental_nodes += 1
                    nxt_s = self._decode_next(cur_s, flip_bits[idx, act].tolist())
                    if nxt_s == cur_s or nxt_s in visited_imagined:
                        continue
                    nxt_path = path + [act]
                    if nxt_s == goal_tup:
                        return nxt_path
                    if nxt_s not in candidates:
                        candidates[nxt_s] = nxt_path

            if not candidates:
                break

            cand_list = list(candidates.items())
            c_states_t = torch.tensor(
                [to_floats(s) for s, _ in cand_list], dtype=torch.float32
            )
            c_goals_t = goal_t_single.unsqueeze(0).expand(len(cand_list), -1)
            _, pred_dists = self.planner(c_states_t, c_goals_t)
            dist_vals = pred_dists.tolist()

            ranked = sorted(range(len(cand_list)), key=lambda i: dist_vals[i])[:beam_width]

            beam = []
            for idx in ranked:
                s_cand, p_cand = cand_list[idx]
                visited_imagined.add(s_cand)
                beam.append((s_cand, p_cand))

        return None

    # --- Curiosity / Novelty Probing (Probing #3 in real env) ---------------
    @torch.no_grad()
    def _curiosity_probe_episode(self, goal_tup: StateTup, max_steps: int = 35) -> list[int] | None:
        """Run a short real-env curiosity episode guided by (state, action) novelty
        and TinyWorldModel uncertainty. Returns plan immediately if goal is stumbled upon.
        """
        cur = to_tup(self.env.get_state(), self.num_regs)
        traj: list[tuple[StateTup, int, StateTup]] = []
        episode_actions: list[int] = []

        for _ in range(max_steps):
            if self.world_trained:
                s_batch = torch.tensor(to_floats(cur), dtype=torch.float32).unsqueeze(0).expand(
                    self.num_actions, -1
                )
                c_logits, d_logits = self.world_model(s_batch, self._eye_actions)
                probs = torch.sigmoid(c_logits).tolist()
                flip_bits = (torch.sigmoid(d_logits) >= 0.5).int().tolist()
                nxt_states = [self._decode_next(cur, flip_bits[a]) for a in range(self.num_actions)]
            else:
                probs = [0.5] * self.num_actions
                nxt_states = [cur] * self.num_actions

            best_score = -1e9
            best_actions: list[int] = []
            for a in range(self.num_actions):
                untested = (cur, a) not in self.replay
                p = probs[a]
                uncertainty = 4.0 * p * (1.0 - p)
                score = 0.0
                if untested:
                    if not self.action_ever_changed[a]:
                        # Highest curiosity: locked button never seen working yet!
                        score += 4.0 + uncertainty
                    elif p >= 0.5 and self.state_visits.get(nxt_states[a], 0) == 0:
                        # High curiosity: predicted to reach a brand-new state!
                        score += 3.5 + uncertainty
                    else:
                        score += 1.0 + 2.0 * uncertainty
                else:
                    chg_prev, nxt_prev = self.replay[(cur, a)]
                    if chg_prev:
                        # Walk toward least-visited states to reach fresh frontiers.
                        score += 2.0 / (1.0 + self.state_visits.get(nxt_prev, 0))
                    else:
                        score -= 5.0

                if score > best_score + 1e-9:
                    best_score = score
                    best_actions = [a]
                elif abs(score - best_score) <= 1e-9:
                    best_actions.append(a)

            if best_score < -1.0:
                break

            act = self.rng.choice(best_actions)
            changed, nxt_dict = self.env.step(act)
            nxt = to_tup(nxt_dict, self.num_regs)
            self._record_transition(cur, act, changed, nxt)

            if changed:
                traj.append((cur, act, nxt))
                episode_actions.append(act)
                cur = nxt
                if cur == goal_tup:
                    self._ingest_trajectory_hindsight(traj)
                    return episode_actions

        self._ingest_trajectory_hindsight(traj)
        return None

    # --- Main Closed Loop: Plan -> Execute -> Contradict/Probe -> Retrain ---
    def solve(self, goal: State) -> RunResult:
        start_tup = to_tup(self.env.get_state(), self.num_regs)
        goal_tup = to_tup(goal, self.num_regs)
        if start_tup == goal_tup:
            return RunResult(True, self.env.calls, self.mental_nodes, [])

        round_num = 0
        try:
            while True:
                round_num += 1

                # 1. Try neural-guided mental beam search inside TinyWorldModel (0 real steps).
                if self.world_trained and self.planner_trained:
                    nodes_before = self.mental_nodes
                    plan = self._plan_in_imagination(start_tup, goal_tup)
                    nodes_used = self.mental_nodes - nodes_before
                    if plan is not None:
                        self._log(
                            f"--- Round #{round_num} | Mental Beam Search found {len(plan)}-step "
                            f"plan ({nodes_used} imagined nodes, 0 real steps) ---"
                        )
                        # 2. Execute candidate plan in the real environment from env.reset().
                        cur = to_tup(self.env.reset(), self.num_regs)
                        traj: list[tuple[StateTup, int, StateTup]] = []
                        contradiction = False

                        for step_i, act in enumerate(plan):
                            with torch.no_grad():
                                s_t = torch.tensor(to_floats(cur), dtype=torch.float32).unsqueeze(0)
                                a_t = self._eye_actions[act].unsqueeze(0)
                                c_logit, d_logit = self.world_model(s_t, a_t)
                                pred_p = torch.sigmoid(c_logit).item()
                                pred_chg = pred_p >= 0.5
                                pred_flips = (torch.sigmoid(d_logit[0]) >= 0.5).int().tolist()
                                pred_nxt = self._decode_next(cur, pred_flips)

                            real_chg, real_nxt_dict = self.env.step(act)
                            real_nxt = to_tup(real_nxt_dict, self.num_regs)
                            self._record_transition(cur, act, real_chg, real_nxt)
                            if real_chg:
                                traj.append((cur, act, real_nxt))

                            if real_chg != pred_chg or (real_chg and real_nxt != pred_nxt):
                                self._log(
                                    f"  ! [Boundary #1 Contradiction at plan step {step_i + 1}] "
                                    f"action #{act}: predicted {'PASS' if pred_chg else 'FAIL'} "
                                    f"(P={pred_p:.2f}), real={'PASS' if real_chg else 'FAIL'} -> halting & retraining."
                                )
                                contradiction = True
                                break

                            self._log(
                                f"  [Exec step {step_i + 1:2d}] action #{act:2d} -> VALID | state={list(real_nxt)}"
                            )
                            cur = real_nxt

                        self._ingest_trajectory_hindsight(traj)
                        if not contradiction and cur == goal_tup:
                            self._log(
                                f"  => GOAL REACHED in {len(plan)} verified moves "
                                f"(real steps={self.env.calls}, mental nodes={self.mental_nodes})!"
                            )
                            return RunResult(True, self.env.calls, self.mental_nodes, plan)

                        self._retrain_all("real-world contradiction")
                        continue
                    else:
                        self._log(
                            f"--- Round #{round_num} | Mental Beam Search could not yet reach goal "
                            f"({nodes_used} imagined nodes); running curiosity probe ---"
                        )
                else:
                    self._log(
                        f"--- Round #{round_num} | Cold start (0 experience); running curiosity probe ---"
                    )

                # 3. Curiosity / Uncertainty Probing in real env (stay on frontier to climb deep locks).
                calls_before = self.env.calls
                buf_before = len(self.replay)
                cur_is_start = to_tup(self.env.get_state(), self.num_regs) == start_tup
                found_plan = self._curiosity_probe_episode(
                    goal_tup, max_steps=max(30, 3 * self.num_actions)
                )
                calls_used = self.env.calls - calls_before
                unlocked_now = sum(self.action_ever_changed)
                self._log(
                    f"  [Curiosity Probe] used {calls_used} real steps | "
                    f"states visited={len(self.state_visits)} | "
                    f"active actions seen={unlocked_now}/{self.num_actions}"
                )

                if found_plan is not None and cur_is_start:
                    self._log(
                        f"  => GOAL REACHED during exploration in {len(found_plan)} moves!"
                    )
                    return RunResult(True, self.env.calls, self.mental_nodes, found_plan)

                # Only reset if curiosity discovered zero new (s, a) pairs on this frontier.
                if len(self.replay) == buf_before:
                    self.env.reset()

                self._retrain_all("curiosity + hindsight")

        except BudgetExhausted:
            return RunResult(False, self.env.calls, self.mental_nodes, [])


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
        (2, 1): [(0, 1), (1, 1)],  # 2-switch AND lock + double Sussman trap
        (3, 1): [(2, 1)],
        (4, 1): [(3, 1), (0, 0)],  # 2-switch AND lock requiring r0 restored to 0
    }

    # Stage 2: 10-Register Compound Vault (20 opaque actions)
    s2_n = 10
    s2_start: State = {i: 0 for i in range(s2_n)}
    s2_goal: State = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 1, 6: 1, 7: 0, 8: 1, 9: 1}
    s2_preconds: dict[tuple[int, int], list[Cond]] = {
        (2, 1): [(0, 1), (1, 1)],
        (3, 1): [(2, 1)],
        (4, 1): [(3, 1)],
        (5, 1): [(3, 1), (4, 1)],
        (6, 1): [(5, 1), (0, 0)],
        (7, 1): [(6, 1)],
        (8, 1): [(6, 1), (7, 1)],
        (9, 1): [(8, 1), (4, 0)],
    }

    s1_env_neural = CompoundOpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET)
    s1_core = PureNeuralReasoningCore(s1_env_neural, s1_n, trace=True, seed=42)

    s2_env_neural = CompoundOpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET)
    s2_core = PureNeuralReasoningCore(s2_env_neural, s2_n, trace=False, seed=42)

    print("=" * 92)
    print(
        f"Stage 1 (5-reg)  params: TinyWorldModel = {s1_core.world_model.param_count():,} | "
        f"TinyNeuralPlanner = {s1_core.planner.param_count():,} "
        f"(total = {s1_core.world_model.param_count() + s1_core.planner.param_count():,})"
    )
    print(
        f"Stage 2 (10-reg) params: TinyWorldModel = {s2_core.world_model.param_count():,} | "
        f"TinyNeuralPlanner = {s2_core.planner.param_count():,} "
        f"(total = {s2_core.world_model.param_count() + s2_core.planner.param_count():,})"
    )
    print("=" * 92)
    print("STAGE 1 TRACE: 5-Register 2-Switch Sussman Trap (Pure Neural WorldModel + NeuralPlanner)")
    print("=" * 92)
    print(f"Start: {list(to_tup(s1_start, s1_n))}")
    print(f"Goal : {list(to_tup(s1_goal, s1_n))}\n")

    s1_neural = s1_core.solve(s1_goal)
    assert s1_neural.solved and verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_neural.plan)

    s1_bfs = solve_bfs(
        CompoundOpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET), s1_goal, s1_n
    )
    if s1_bfs.solved:
        assert verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_bfs.plan)

    s2_bfs = solve_bfs(
        CompoundOpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET), s2_goal, s2_n
    )
    s2_neural = s2_core.solve(s2_goal)
    assert s2_neural.solved and verify_plan(s2_n, s2_start, s2_goal, s2_preconds, s2_neural.plan)

    elapsed = time.perf_counter() - t0
    print()
    print("=" * 92)
    print(
        f"SUMMARY TABLE (Strict Budget: {BUDGET} real env.step calls | Total runtime: {elapsed:.2f}s)"
    )
    print("=" * 92)
    header = (
        f"{'Stage':<27} | {'Agent':<27} | {'Solved':<6} | "
        f"{'Real Steps':>10} | {'Mental Nodes':>12} | {'Plan Len':>8}"
    )
    print(header)
    print("-" * len(header))

    rows = [
        ("Stage 1: 5-Reg 2-Sw (10a)", "Brute-Force BFS", s1_bfs),
        ("Stage 1: 5-Reg 2-Sw (10a)", "Pure Neural 3-Prim Core", s1_neural),
        ("Stage 2: 10-Reg Cmpd (20a)", "Brute-Force BFS", s2_bfs),
        ("Stage 2: 10-Reg Cmpd (20a)", "Pure Neural 3-Prim Core", s2_neural),
    ]
    for stage_name, agent_name, res in rows:
        solved_str = "Y" if res.solved else "N"
        plan_str = str(len(res.plan)) if res.solved else "-"
        print(
            f"{stage_name:<27} | {agent_name:<27} | {solved_str:<6} | "
            f"{res.real_calls:>10} | {res.mental_nodes:>12} | {plan_str:>8}"
        )


if __name__ == "__main__":
    main()
