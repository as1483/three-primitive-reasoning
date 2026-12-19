"""Minimal standalone test comparing a 3-Primitive Reasoning Core
(Boundary + Persistence + Probing) vs. Brute-Force BFS on an Opaque Vault
environment where actions are shuffled integers with hidden effects and preconditions.

Pure Python (zero external dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random

State = dict[int, int]
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the env.step call budget."""


@dataclass(frozen=True)
class _HiddenAction:
    reg: int
    val: int
    precond: tuple[int, int] | None = None  # (dep_reg, req_val)


class OpaqueVaultEnv:
    """Strictly encapsulated Black-Box Opaque Vault environment.

    Holds self._state and shuffled hidden action specs privately.
    Exposed API: num_actions(), get_state(), step(action_id), reset().
    """

    def __init__(
        self,
        num_regs: int,
        start: State,
        preconds: dict[tuple[int, int], tuple[int, int]],
        *,
        seed: int = 42,
        budget: int = BUDGET,
    ) -> None:
        self._initial_state: State = dict(start)
        self._state: State = dict(start)
        self.budget = budget
        self.calls = 0

        # Build 2*N actions (set reg k to 0 or 1) and deterministically shuffle IDs.
        specs: list[_HiddenAction] = []
        for reg in range(num_regs):
            for val in (0, 1):
                specs.append(_HiddenAction(reg=reg, val=val, precond=preconds.get((reg, val))))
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
        if act.precond is not None:
            dep_reg, req_val = act.precond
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
    calls: int
    learned_effects: int
    learned_preconds: int
    plan: list[int]


# ---------------------------------------------------------------------------
# Baseline A: Brute-Force BFS (strictly via env.reset + env.step replay)
# ---------------------------------------------------------------------------
def solve_bfs(env: OpaqueVaultEnv, goal: State) -> RunResult:
    init_state = env.get_state()
    if is_goal(init_state, goal):
        return RunResult(True, env.calls, 0, 0, [])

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
                    return RunResult(True, env.calls, 0, 0, nxt_path)
                visited.add(key)
                queue.append(nxt_path)
    except BudgetExhausted:
        return RunResult(False, env.calls, 0, 0, [])

    return RunResult(False, env.calls, 0, 0, [])


# ---------------------------------------------------------------------------
# Agent B: 3-Primitive Reasoning Core (Opaque Actions, Zero Hardcoded Rules)
# ---------------------------------------------------------------------------
class OpaqueThreePrimitiveCore:
    """Discovers causal action effects, hidden preconditions, and conflict-free
    subgoal orderings purely through env.step() probing and state diffing.
    """

    def __init__(self, env: OpaqueVaultEnv, trace: bool = False) -> None:
        self.env = env
        self.trace = trace
        self.num_actions = env.num_actions()

        # Persistent learned models (Primitive #2):
        self.effects: dict[int, tuple[int, int]] = {}          # action_id -> (reg, val)
        self.effect_to_action: dict[tuple[int, int], int] = {} # (reg, val) -> action_id
        self.preconds: dict[int, tuple[int, int]] = {}         # action_id -> (dep, req)

        # Observations for Boundary (#1) precondition diffing:
        self.failed_states: dict[int, list[State]] = {a: [] for a in range(self.num_actions)}
        self.succeeded_states: dict[int, list[State]] = {a: [] for a in range(self.num_actions)}

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _infer_precond_from_history(self, action_id: int) -> tuple[int, int] | None:
        """Boundary (#1): intersect state diffs between genuine failures and successes."""
        if action_id in self.preconds or action_id not in self.effects:
            return self.preconds.get(action_id)

        reg, val = self.effects[action_id]
        # Exclude trivial no-op failures where reg already equaled val.
        genuine_fails = [s for s in self.failed_states[action_id] if s[reg] != val]
        succs = self.succeeded_states[action_id]
        if not genuine_fails or not succs:
            return None

        # A valid single precondition (d, req) must hold in ALL successes
        # and fail in ALL genuine failures.
        candidates: list[tuple[int, int]] = []
        for d in succs[0]:
            if d == reg:
                continue
            req = succs[0][d]
            if all(s[d] == req for s in succs) and all(s[d] != req for s in genuine_fails):
                candidates.append((d, req))

        if len(candidates) == 1:
            self.preconds[action_id] = candidates[0]
            return candidates[0]
        return None

    def _probe_action(
        self,
        action_id: int,
        last_flip: tuple[State, int, int] | None = None,
    ) -> tuple[bool, State]:
        """Execute env.step(action_id) and update causal & boundary models via diff."""
        s_before = self.env.get_state()
        changed, s_after = self.env.step(action_id)

        if not changed:
            self.failed_states[action_id].append(s_before)
            return False, s_after

        self.succeeded_states[action_id].append(s_before)
        if action_id not in self.effects:
            diff_regs = [r for r in s_before if s_before[r] != s_after[r]]
            reg = diff_regs[0]
            val = s_after[reg]
            self.effects[action_id] = (reg, val)
            self.effect_to_action[(reg, val)] = action_id
            self._log(
                f"      [Effect discovered] action #{action_id} -> set reg[{reg}] = {val}"
            )

        # Boundary #1: if action_id failed right before a single-register flip and
        # immediately unlocked right after it, that flip IS its exact precondition!
        if action_id not in self.preconds and last_flip is not None:
            s_prev, flipped_reg, flipped_val = last_flip
            eff_reg, eff_val = self.effects[action_id]
            if (
                flipped_reg != eff_reg
                and any(
                    s == s_prev and s[eff_reg] != eff_val
                    for s in self.failed_states[action_id]
                )
            ):
                self.preconds[action_id] = (flipped_reg, flipped_val)
                self._log(
                    f"      [Boundary #1 discovered] action #{action_id} "
                    f"(reg[{eff_reg}]={eff_val}) requires reg[{flipped_reg}] == {flipped_val}"
                )

        if action_id not in self.preconds:
            inferred = self._infer_precond_from_history(action_id)
            if inferred is not None:
                eff_reg, eff_val = self.effects[action_id]
                self._log(
                    f"      [Boundary #1 inferred] action #{action_id} "
                    f"(reg[{eff_reg}]={eff_val}) requires reg[{inferred[0]}] == {inferred[1]}"
                )

        return True, s_after

    def _explore_for_target(self, target: tuple[int, int]) -> bool:
        """Probing (#3): sweep unknown actions while holding each newly reachable
        register value across a full sweep so inverse actions cannot mask unlocks.
        """
        self._log(f"    -> Missing action for reg[{target[0]}]={target[1]}; probing opaque actions...")
        swept_flips: set[tuple[int, int]] = set()
        pending_flips: deque[tuple[int, int]] = deque()

        def achieve_known(reg: int, val: int, visiting: set[tuple[int, int]]) -> tuple[bool, tuple[State, int, int] | None]:
            if self.env.get_state()[reg] == val:
                return True, None
            if (reg, val) in visiting:
                return False, None
            act_id = self.effect_to_action.get((reg, val))
            if act_id is None:
                return False, None
            visiting.add((reg, val))
            if act_id in self.preconds:
                dep, req = self.preconds[act_id]
                ok_dep, _ = achieve_known(dep, req, visiting)
                if not ok_dep:
                    return False, None
            s_pre = self.env.get_state()
            ok, _ = self._probe_action(act_id)
            if ok:
                return True, (s_pre, reg, val)
            return False, None

        def sweep_unknown(
            focus: tuple[int, int] | None,
            last_flip: tuple[State, int, int] | None,
        ) -> bool:
            unknown = [a for a in range(self.num_actions) if a not in self.effects]
            for a in unknown:
                # Ensure focus register still holds its target value before probing a.
                if focus is not None and self.env.get_state()[focus[0]] != focus[1]:
                    ok_r, flip_info = achieve_known(focus[0], focus[1], set())
                    if ok_r and flip_info is not None:
                        last_flip = flip_info

                s_pre = self.env.get_state()
                changed, _ = self._probe_action(a, last_flip=last_flip)
                if not changed:
                    continue

                reg, val = self.effects[a]
                if (reg, val) == target:
                    return True

                if (reg, val) not in swept_flips and (reg, val) not in pending_flips:
                    pending_flips.append((reg, val))

                # If a flipped our focus register away, immediately restore focus
                # so remaining unknown actions are tested under focus.
                if focus is not None and reg == focus[0] and val != focus[1]:
                    ok_r, flip_info = achieve_known(focus[0], focus[1], set())
                    if ok_r and flip_info is not None:
                        last_flip = flip_info
                elif focus is None:
                    last_flip = (s_pre, reg, val)
            return False

        # Initial sweep from current state.
        if sweep_unknown(focus=None, last_flip=None):
            return True

        # Seed pending_flips with any already-known effects not yet swept.
        for eff in self.effect_to_action:
            if eff not in swept_flips and eff not in pending_flips:
                pending_flips.append(eff)

        while pending_flips and target not in self.effect_to_action:
            focus = pending_flips.popleft()
            if focus in swept_flips:
                continue
            swept_flips.add(focus)

            ok, flip_info = achieve_known(focus[0], focus[1], set())
            if not ok:
                continue

            if sweep_unknown(focus=focus, last_flip=flip_info):
                return True

        return target in self.effect_to_action

    def _isolate_precond_for_action(self, action_id: int) -> tuple[int, int] | None:
        """When a known action fails unexpectedly, isolate its precondition by
        diffing against a known success state and probing candidate register flips.
        """
        inferred = self._infer_precond_from_history(action_id)
        if inferred is not None:
            return inferred

        succs = self.succeeded_states[action_id]
        if not succs:
            return None

        reg, _ = self.effects[action_id]
        s_fail = self.env.get_state()
        s_succ = succs[-1]
        diffs = [(d, s_succ[d]) for d in s_fail if d != reg and s_fail[d] != s_succ[d]]

        # Flip differing registers one by one toward s_succ and retry action_id.
        for dep, req in diffs:
            flip_act = self.effect_to_action.get((dep, req))
            if flip_act is None:
                continue
            s_pre = self.env.get_state()
            ok_flip, _ = self._probe_action(flip_act)
            if not ok_flip:
                continue
            ok_target, _ = self._probe_action(action_id, last_flip=(s_pre, dep, req))
            if ok_target:
                return self.preconds.get(action_id)

        return self._infer_precond_from_history(action_id)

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
        # Order initially-satisfied goals first so Sussman conflicts surface immediately,
        # then let clobber-driven topological reordering resolve them.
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

                    stack: list[tuple[int, int]] = [(top_k, top_val)]
                    seen_subgoals: set[tuple[int, int]] = set()

                    while stack:
                        k, v = stack[-1]
                        if state[k] == v:
                            stack.pop()
                            continue

                        role = "Main goal" if len(stack) == 1 else f"Subgoal (depth {len(stack) - 1})"
                        self._log(f"  [{role}] Active target: r{k} -> {v}")

                        # Check if executing this subgoal would clobber an achieved goal.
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

                        # Look up learned action for (k, v); explore if unknown.
                        if (k, v) not in self.effect_to_action:
                            found = self._explore_for_target((k, v))
                            if not found:
                                return RunResult(
                                    False,
                                    self.env.calls,
                                    len(self.effects),
                                    len(self.preconds),
                                    [],
                                )
                            # Exploration perturbed the real state; restart cleanly with new knowledge.
                            self._log(
                                "    -> Discovery complete; resetting via env.reset() for clean plan."
                            )
                            needs_clean_replay = True
                            break

                        act_id = self.effect_to_action[(k, v)]

                        # If we already know a precondition for act_id, chain it first.
                        if act_id in self.preconds:
                            dep, req = self.preconds[act_id]
                            if state[dep] != req:
                                subgoal = (dep, req)
                                if subgoal in seen_subgoals:
                                    clobber_edge = (top_k, dep)
                                    break
                                seen_subgoals.add(subgoal)
                                self._log(
                                    f"    -> Action #{act_id} requires r{dep}=={req}; "
                                    f"pushing subgoal r{dep}->{req} (pausing r{k}->{v})"
                                )
                                stack.append(subgoal)
                                continue

                        self._log(f"    Execute action #{act_id} (for r{k}->{v}) ...")
                        changed, nxt = self._probe_action(act_id)
                        if changed:
                            state = nxt
                            plan.append(act_id)
                            stack.pop()
                            self._log(f"    -> VALID | New state: {state}")
                            continue

                        # Known action failed: isolate its hidden precondition!
                        self._log(
                            f"    -> LOCKED (action #{act_id} returned False); "
                            f"isolating precondition..."
                        )
                        pre = self._isolate_precond_for_action(act_id)
                        if pre is None:
                            return RunResult(
                                False,
                                self.env.calls,
                                len(self.effects),
                                len(self.preconds),
                                [],
                            )
                        self._log(
                            f"    -> Isolated precondition for action #{act_id}: "
                            f"r{pre[0]}=={pre[1]}; resetting for clean plan."
                        )
                        needs_clean_replay = True
                        break

                    if clobber_edge is not None or needs_clean_replay:
                        break
                    achieved.add(top_k)

                if needs_clean_replay:
                    continue

                if clobber_edge is None and is_goal(state, goal):
                    self._log(f"  => GOAL REACHED in {len(plan)} moves!")
                    return RunResult(
                        True,
                        self.env.calls,
                        len(self.effects),
                        len(self.preconds),
                        plan,
                    )

                if clobber_edge is None or clobber_edge in precedences:
                    return RunResult(
                        False,
                        self.env.calls,
                        len(self.effects),
                        len(self.preconds),
                        [],
                    )
                precedences.append(clobber_edge)

        except BudgetExhausted:
            return RunResult(
                False, self.env.calls, len(self.effects), len(self.preconds), []
            )


def verify_plan(
    num_regs: int,
    start: State,
    goal: State,
    preconds: dict[tuple[int, int], tuple[int, int]],
    plan: list[int],
    seed: int = 42,
) -> bool:
    env = OpaqueVaultEnv(num_regs, start, preconds, seed=seed, budget=len(plan) + 1)
    state = env.get_state()
    for act in plan:
        changed, state = env.step(act)
        if not changed:
            return False
    return is_goal(state, goal)


def main() -> None:
    # Stage 1: 4-Register Sussman Trap (8 opaque actions)
    s1_n = 4
    s1_start: State = {0: 0, 1: 0, 2: 0, 3: 0}
    s1_goal: State = {0: 1, 1: 0, 2: 1, 3: 1}
    s1_preconds: dict[tuple[int, int], tuple[int, int]] = {
        (0, 1): (1, 1),  # Sussman conflict: goal wants 1 == 0
        (2, 1): (0, 1),
        (3, 1): (2, 1),
    }

    # Stage 2: 12-Register Opaque Vault (24 opaque actions, chained deps + 3 Sussman traps)
    s2_n = 12
    s2_start: State = {i: 0 for i in range(s2_n)}
    s2_goal: State = {
        0: 1, 1: 0, 2: 1, 3: 1,
        4: 1, 5: 0, 6: 1, 7: 1,
        8: 1, 9: 0, 10: 1, 11: 1,
    }
    s2_preconds: dict[tuple[int, int], tuple[int, int]] = {
        (0, 1): (1, 1),   # Sussman trap #1 (goal wants r1=0)
        (2, 1): (0, 1),
        (3, 1): (2, 1),
        (4, 1): (3, 1),
        (5, 1): (4, 1),
        (6, 1): (5, 1),   # Sussman trap #2 (goal wants r5=0)
        (7, 1): (6, 1),
        (8, 1): (7, 1),
        (9, 1): (8, 1),
        (10, 1): (9, 1),  # Sussman trap #3 (goal wants r9=0)
        (11, 1): (10, 1),
    }

    print("=" * 84)
    print("STAGE 1 TRACE: 4-Register Opaque Sussman Trap (3-Primitive Reasoning Core)")
    print("=" * 84)
    print(f"Start: {s1_start}")
    print(f"Goal : {s1_goal}\n")

    s1_env_core = OpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET)
    s1_core = OpaqueThreePrimitiveCore(s1_env_core, trace=True).solve(s1_goal)
    assert s1_core.solved and verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_core.plan)

    s1_env_bfs = OpaqueVaultEnv(s1_n, s1_start, s1_preconds, seed=42, budget=BUDGET)
    s1_bfs = solve_bfs(s1_env_bfs, s1_goal)
    assert s1_bfs.solved and verify_plan(s1_n, s1_start, s1_goal, s1_preconds, s1_bfs.plan)

    s2_env_bfs = OpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET)
    s2_bfs = solve_bfs(s2_env_bfs, s2_goal)

    s2_env_core = OpaqueVaultEnv(s2_n, s2_start, s2_preconds, seed=42, budget=BUDGET)
    s2_core = OpaqueThreePrimitiveCore(s2_env_core, trace=False).solve(s2_goal)
    assert s2_core.solved and verify_plan(s2_n, s2_start, s2_goal, s2_preconds, s2_core.plan)

    print()
    print("=" * 84)
    print(f"SUMMARY TABLE (Opaque Vault Env | Strict Budget: {BUDGET} env.step calls)")
    print("=" * 84)
    header = (
        f"{'Stage':<29} | {'Agent':<18} | {'Solved':<6} | "
        f"{'Steps':>6} | {'Effects':>7} | {'Preconds':>8} | {'Plan':>4}"
    )
    print(header)
    print("-" * len(header))

    rows = [
        ("Stage 1: 4-Reg Sussman (8a)", "Brute-Force BFS", s1_bfs),
        ("Stage 1: 4-Reg Sussman (8a)", "3-Primitive Core", s1_core),
        ("Stage 2: 12-Reg Vault (24a)", "Brute-Force BFS", s2_bfs),
        ("Stage 2: 12-Reg Vault (24a)", "3-Primitive Core", s2_core),
    ]
    for stage_name, agent_name, res in rows:
        solved_str = "Y" if res.solved else "N"
        plan_str = str(len(res.plan)) if res.solved else "-"
        print(
            f"{stage_name:<29} | {agent_name:<18} | {solved_str:<6} | "
            f"{res.calls:>6} | {res.learned_effects:>7} | {res.learned_preconds:>8} | {plan_str:>4}"
        )


if __name__ == "__main__":
    main()
