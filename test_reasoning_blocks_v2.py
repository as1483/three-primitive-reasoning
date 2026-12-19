"""Minimal standalone test comparing a Strict 3-Primitive Reasoning Core
(Boundary + Persistence + Probing via real-move diffing, zero god-mode editing)
vs. Brute-Force BFS on a strictly encapsulated Black-Box Blocks World.

Pure Python (zero external dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

State = dict[str, str]
Move = tuple[str, str]
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the env.step call budget."""


class StrictBlocksEnv:
    """Strictly encapsulated Black-Box Blocks World environment.

    Holds self._state privately. Callers cannot pass or mutate state dicts.
    Exposed API: get_state(), step(block, dest), reset().
    """

    def __init__(self, initial_state: State, budget: int = BUDGET) -> None:
        self._initial_state: State = dict(initial_state)
        self._state: State = dict(initial_state)
        self.budget = budget
        self.calls = 0

    def get_state(self) -> State:
        return dict(self._state)

    def reset(self) -> State:
        self._state = dict(self._initial_state)
        return dict(self._state)

    def step(self, block: str, dest: str) -> tuple[bool, State]:
        if self.calls >= self.budget:
            raise BudgetExhausted()
        self.calls += 1

        # Hidden Blocks World rules (never exposed to any solver):
        if block == dest or block not in self._state:
            return False, dict(self._state)
        if dest != "table" and dest not in self._state:
            return False, dict(self._state)
        values = self._state.values()
        if block in values:
            return False, dict(self._state)
        if dest != "table" and dest in values:
            return False, dict(self._state)

        self._state[block] = dest
        return True, dict(self._state)


def is_goal(state: State, goal: State) -> bool:
    return all(state.get(k) == v for k, v in goal.items())


def state_key(state: State) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(state.items()))


@dataclass
class RunResult:
    solved: bool
    calls: int
    learned_rules: int
    plan: list[Move]


# ---------------------------------------------------------------------------
# Baseline A: Brute-Force BFS (strictly via env.reset + env.step replay)
# ---------------------------------------------------------------------------
def solve_bfs(start: State, goal: State, budget: int = BUDGET) -> RunResult:
    env = StrictBlocksEnv(start, budget=budget)
    init_state = env.get_state()
    if is_goal(init_state, goal):
        return RunResult(True, env.calls, 0, [])

    blocks = sorted(init_state.keys())
    neutral_vals = sorted((set(init_state.values()) | set(goal.values())) - set(blocks))
    destinations = neutral_vals + blocks

    visited = {state_key(init_state)}
    queue: deque[tuple[State, list[Move]]] = deque([(init_state, [])])

    def sync_to(path: list[Move]) -> State:
        cur = env.reset()
        for blk, dst in path:
            ok, cur = env.step(blk, dst)
            assert ok
        return cur

    try:
        while queue:
            cur_state, path = queue.popleft()
            synced = False
            for block in blocks:
                for dest in destinations:
                    if dest == block or dest == cur_state[block]:
                        continue
                    if not synced:
                        sync_to(path)
                        synced = True
                    ok, nxt = env.step(block, dest)
                    if not ok:
                        continue
                    # env._state has now moved away from cur_state.
                    synced = False
                    key = state_key(nxt)
                    if key in visited:
                        continue
                    nxt_path = path + [(block, dest)]
                    if is_goal(nxt, goal):
                        return RunResult(True, env.calls, 0, nxt_path)
                    visited.add(key)
                    queue.append((nxt, nxt_path))
    except BudgetExhausted:
        return RunResult(False, env.calls, 0, [])

    return RunResult(False, env.calls, 0, [])


# ---------------------------------------------------------------------------
# Agent B: Strict 3-Primitive Reasoning Core (Real-Move Diffing, Zero God-Mode)
# ---------------------------------------------------------------------------
class StrictThreePrimitiveCore:
    """Domain-agnostic solver using Real-Move Diffing (Boundary #1 + Probing #3)
    and Persistent Goal Stack + Learned Boundaries (Persistence #2).
    """

    def __init__(self, env: StrictBlocksEnv, neutral: str, trace: bool = False) -> None:
        self.env = env
        self.neutral = neutral
        self.trace = trace
        self.learned_boundaries: list[str] = []

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _match_learned_boundary(
        self, state: State, block: str, dest: str
    ) -> tuple[str, str] | None:
        """Check persistent learned boundary rules before probing."""
        for rule in self.learned_boundaries:
            if rule == "val_eq_block":
                for k, v in state.items():
                    if v == block:
                        return k, f"learned boundary (state[{k}] == block '{block}')"
            elif rule == "val_eq_dest":
                for k, v in state.items():
                    if v == dest and dest != self.neutral:
                        return k, f"learned boundary (state[{k}] == dest '{dest}')"
        return None

    def _candidate_order(self, state: State, x: str, y: str) -> list[str]:
        """Rank non-neutral blocks by reference proximity to x or y (no domain rules)."""
        # Build dependency distance from {x, y} along key -> value links.
        targets = {x} | ({y} if y != self.neutral else set())
        dist: dict[str, int] = {}
        frontier = set(targets)
        depth = 1
        while frontier:
            nxt_frontier: set[str] = set()
            for k, v in state.items():
                if k != x and v in frontier and k not in dist and v != self.neutral:
                    dist[k] = depth
                    nxt_frontier.add(k)
            frontier = nxt_frontier
            depth += 1

        non_neutral = [k for k, v in state.items() if k != x and v != self.neutral]
        # Prefer entries referencing x/y directly, then transitive dependents, then others.
        return sorted(non_neutral, key=lambda k: (0 if k in dist else 1, dist.get(k, 999), k))

    def _discover_via_real_moves(
        self, x: str, y: str
    ) -> tuple[bool, list[Move], State]:
        """Boundary (#1) + Probing (#3) via real-move diffing.

        Executes real env.step(z, neutral) probes and retries env.step(x, y) after
        each successful real move. When env.step(x, y) flips False -> True, diffs
        s_before vs s_after to isolate the exact blocker and generalize the rule.
        """
        self._log(f"    -> No learned boundary matches; probing real moves to isolate blocker...")
        real_moves: list[Move] = []
        moved_blocks: set[str] = set()

        while True:
            s_before = self.env.get_state()
            candidates = [
                k for k in self._candidate_order(s_before, x, y) if k not in moved_blocks
            ]
            if not candidates:
                return False, real_moves, s_before

            progressed = False
            for z in candidates:
                self._log(f"      [Real probe] env.step({z}, {self.neutral}) ...")
                ok_z, s_after = self.env.step(z, self.neutral)
                if not ok_z:
                    self._log(f"      -> INVALID (cannot move {z} right now)")
                    continue

                progressed = True
                moved_blocks.add(z)
                real_moves.append((z, self.neutral))
                self._log(f"      -> VALID | Real state: {s_after}")

                self._log(f"      [Retry target] env.step({x}, {y}) ...")
                ok_xy, s_after_xy = self.env.step(x, y)
                if ok_xy:
                    # Diff s_before vs s_after: the single changed entry flipped False -> True!
                    changed = [k for k in s_before if s_before[k] != s_after[k]]
                    blocker = changed[0]
                    old_val = s_before[blocker]
                    new_val = s_after[blocker]
                    self._log(
                        f"      -> FLIPPED False -> True! Diff(s_before, s_after): "
                        f"{blocker}: '{old_val}' -> '{new_val}'"
                    )
                    if old_val == x and "val_eq_block" not in self.learned_boundaries:
                        self.learned_boundaries.append("val_eq_block")
                        self._log(
                            f"      -> LEARNED Boundary #1 rule: state[z] == block "
                            f"(from state[{blocker}] == '{x}')"
                        )
                    elif old_val == y and "val_eq_dest" not in self.learned_boundaries:
                        self.learned_boundaries.append("val_eq_dest")
                        self._log(
                            f"      -> LEARNED Boundary #1 rule: state[z] == dest "
                            f"(from state[{blocker}] == '{y}')"
                        )
                    real_moves.append((x, y))
                    self._log(f"    -> VALID | New state: {s_after_xy}")
                    return True, real_moves, s_after_xy

                self._log(f"      -> Still INVALID on ({x} -> {y}); continuing real-move search")
                # Restart candidate scan from the updated real state.
                break

            if not progressed:
                return False, real_moves, self.env.get_state()

    def _topological_order(
        self, base_order: list[str], precedences: list[tuple[str, str]]
    ) -> list[str]:
        remaining = list(base_order)
        ordered: list[str] = []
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
        base_order = list(goal.keys())
        precedences: list[tuple[str, str]] = []
        attempt = 0

        try:
            while True:
                attempt += 1
                state = self.env.get_state() if attempt == 1 else self.env.reset()
                goal_order = self._topological_order(base_order, precedences)
                self._log(
                    f"--- Plan Attempt #{attempt} | Goal order: "
                    + ", ".join(f"{k}->{goal[k]}" for k in goal_order)
                    + (f" | env.reset()" if attempt > 1 else "")
                    + " ---"
                )

                plan: list[Move] = []
                achieved: set[str] = set()
                clobber_edge: tuple[str, str] | None = None

                for top_k in goal_order:
                    top_dest = goal[top_k]
                    if state[top_k] == top_dest:
                        achieved.add(top_k)
                        self._log(f"  [Skip] {top_k}->{top_dest} already satisfied.")
                        continue

                    stack: list[Move] = [(top_k, top_dest)]
                    seen_in_subtask: set[Move] = set()

                    while stack:
                        x, y = stack[-1]
                        if state[x] == y:
                            stack.pop()
                            continue

                        role = "Main goal" if len(stack) == 1 else f"Subgoal (depth {len(stack) - 1})"
                        self._log(f"  [{role}] Active target: {x} -> {y}")

                        if x in achieved and goal[x] != y:
                            requester = top_k
                            for sk, _ in reversed(stack[:-1]):
                                if sk in goal and sk not in achieved and sk != x:
                                    requester = sk
                                    break
                            self._log(
                                f"    ! CLOBBER detected: moving {x}->{y} would undo "
                                f"achieved goal {x}->{goal[x]}."
                            )
                            self._log(
                                f"    ! Backtracking via env.reset(): schedule "
                                f"'{requester}->{goal[requester]}' before '{x}->{goal[x]}'."
                            )
                            clobber_edge = (requester, x)
                            break

                        self._log(f"    Probe env.step({x}, {y}) ...")
                        ok, nxt = self.env.step(x, y)
                        if ok:
                            state = nxt
                            plan.append((x, y))
                            stack.pop()
                            self._log(f"    -> VALID | New state: {state}")
                            continue

                        self._log(f"    -> INVALID clash on ({x} -> {y})")
                        known = self._match_learned_boundary(state, x, y)
                        if known is not None:
                            blocker, reason = known
                            self._log(f"    -> Blocker isolated: {blocker} ({reason})")
                            subgoal = (blocker, self.neutral)
                            if subgoal in seen_in_subtask:
                                clobber_edge = (top_k, blocker)
                                break
                            seen_in_subtask.add(subgoal)
                            self._log(
                                f"    -> Push subgoal: {blocker} -> {self.neutral} "
                                f"(pausing {x} -> {y})"
                            )
                            stack.append(subgoal)
                            continue

                        # No learned rule explains the failure: discover via real-move diffing.
                        resolved, real_moves, state = self._discover_via_real_moves(x, y)
                        clobbered_during_probe = [
                            blk for blk, dst in real_moves if blk in achieved and goal[blk] != dst
                        ]
                        if clobbered_during_probe:
                            clob_blk = clobbered_during_probe[0]
                            requester = top_k
                            for sk, _ in reversed(stack):
                                if sk in goal and sk not in achieved and sk != clob_blk:
                                    requester = sk
                                    break
                            self._log(
                                f"    ! Discovery probe clobbered achieved goal "
                                f"{clob_blk}->{goal[clob_blk]}; backtracking via env.reset() "
                                f"(keeping learned rules)."
                            )
                            clobber_edge = (requester, clob_blk)
                            break

                        if not resolved:
                            return RunResult(
                                False, self.env.calls, len(self.learned_boundaries), []
                            )

                        plan.extend(real_moves)
                        stack.pop()

                    if clobber_edge is not None:
                        break
                    achieved.add(top_k)

                if clobber_edge is None and is_goal(state, goal):
                    self._log(f"  => GOAL REACHED in {len(plan)} moves!")
                    return RunResult(
                        True, self.env.calls, len(self.learned_boundaries), plan
                    )

                if clobber_edge is None or clobber_edge in precedences:
                    return RunResult(
                        False, self.env.calls, len(self.learned_boundaries), []
                    )
                precedences.append(clobber_edge)

        except BudgetExhausted:
            return RunResult(False, self.env.calls, len(self.learned_boundaries), [])


def solve_strict_core(
    start: State, goal: State, budget: int = BUDGET, trace: bool = False
) -> RunResult:
    env = StrictBlocksEnv(start, budget=budget)
    init_state = env.get_state()
    non_keys = (set(init_state.values()) | set(goal.values())) - set(init_state.keys())
    neutral = sorted(non_keys)[0]
    core = StrictThreePrimitiveCore(env=env, neutral=neutral, trace=trace)
    return core.solve(goal)


def verify_plan(start: State, goal: State, plan: list[Move]) -> bool:
    env = StrictBlocksEnv(start, budget=len(plan) + 1)
    state = env.get_state()
    for block, dest in plan:
        ok, state = env.step(block, dest)
        if not ok:
            return False
    return is_goal(state, goal)


def main() -> None:
    # Stage 1: 3-block Sussman Anomaly
    s1_start: State = {"A": "table", "B": "table", "C": "A"}
    s1_goal: State = {"A": "B", "B": "C", "C": "table"}

    # Stage 2: 12-block Scrambled Towers (3 tangled stacks of 4 -> 1 ordered tower A..L)
    s2_start: State = {
        "L": "table", "I": "L", "E": "I", "A": "E",
        "D": "table", "J": "D", "F": "J", "B": "F",
        "H": "table", "K": "H", "G": "K", "C": "G",
    }
    s2_goal: State = {
        "A": "B", "B": "C", "C": "D", "D": "E",
        "E": "F", "F": "G", "G": "H", "H": "I",
        "I": "J", "J": "K", "K": "L", "L": "table",
    }

    print("=" * 80)
    print("STAGE 1 TRACE: 3-Block Sussman Anomaly (Strict 3-Primitive Core, No God-Mode)")
    print("=" * 80)
    print(f"Start: {s1_start}")
    print(f"Goal : {s1_goal}\n")
    s1_core = solve_strict_core(s1_start, s1_goal, budget=BUDGET, trace=True)
    s1_bfs = solve_bfs(s1_start, s1_goal, budget=BUDGET)

    assert s1_core.solved and verify_plan(s1_start, s1_goal, s1_core.plan)
    assert s1_bfs.solved and verify_plan(s1_start, s1_goal, s1_bfs.plan)

    s2_bfs = solve_bfs(s2_start, s2_goal, budget=BUDGET)
    s2_core = solve_strict_core(s2_start, s2_goal, budget=BUDGET, trace=False)
    assert s2_core.solved and verify_plan(s2_start, s2_goal, s2_core.plan)

    print()
    print("=" * 80)
    print(f"SUMMARY TABLE (Strict Encapsulated Env | Budget: {BUDGET} env.step calls)")
    print("=" * 80)
    header = (
        f"{'Stage':<27} | {'Agent':<19} | {'Solved':<6} | "
        f"{'Steps':>6} | {'Rules':>5} | {'Plan Len':>8}"
    )
    print(header)
    print("-" * len(header))

    rows = [
        ("Stage 1: Sussman (3 blk)", "Brute-Force BFS", s1_bfs),
        ("Stage 1: Sussman (3 blk)", "Strict 3-Prim Core", s1_core),
        ("Stage 2: Scrambled (12 blk)", "Brute-Force BFS", s2_bfs),
        ("Stage 2: Scrambled (12 blk)", "Strict 3-Prim Core", s2_core),
    ]
    for stage_name, agent_name, res in rows:
        solved_str = "Y" if res.solved else "N"
        plan_str = str(len(res.plan)) if res.solved else "-"
        print(
            f"{stage_name:<27} | {agent_name:<19} | {solved_str:<6} | "
            f"{res.calls:>6} | {res.learned_rules:>5} | {plan_str:>8}"
        )


if __name__ == "__main__":
    main()
