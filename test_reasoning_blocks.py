"""Minimal standalone test comparing a 3-Primitive Reasoning Core
(Boundary + Persistence + Probing) vs. Brute-Force BFS on Blocks World.

Pure Python (zero external dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

State = dict[str, str]
Move = tuple[str, str]
BUDGET = 2000


class BudgetExhausted(Exception):
    """Raised when an agent reaches the env.move call budget."""


class BlackBoxBlocksEnv:
    """Black-box Blocks World environment.

    Exposes ONLY env.move(state, block, dest) -> (bool, new_state | None).
    All physics rules remain hidden inside this class.
    """

    def __init__(self, budget: int = BUDGET) -> None:
        self.budget = budget
        self.calls = 0

    def move(self, state: State, block: str, dest: str) -> tuple[bool, State | None]:
        if self.calls >= self.budget:
            raise BudgetExhausted()
        self.calls += 1

        # Hidden Blocks World rules (never exposed to any solver):
        if block == dest or block not in state:
            return False, None
        if dest != "table" and dest not in state:
            return False, None
        values = state.values()
        if block in values:
            return False, None
        if dest != "table" and dest in values:
            return False, None

        new_state = dict(state)
        new_state[block] = dest
        return True, new_state


def is_goal(state: State, goal: State) -> bool:
    return all(state.get(k) == v for k, v in goal.items())


def state_key(state: State) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(state.items()))


@dataclass
class RunResult:
    solved: bool
    calls: int
    plan: list[Move]


# ---------------------------------------------------------------------------
# Baseline A: Brute-Force BFS
# ---------------------------------------------------------------------------
def solve_bfs(start: State, goal: State, budget: int = BUDGET) -> RunResult:
    env = BlackBoxBlocksEnv(budget=budget)
    if is_goal(start, goal):
        return RunResult(True, env.calls, [])

    blocks = sorted(start.keys())
    neutral_vals = sorted((set(start.values()) | set(goal.values())) - set(blocks))
    destinations = neutral_vals + blocks

    visited = {state_key(start)}
    queue: deque[tuple[State, list[Move]]] = deque([(dict(start), [])])

    try:
        while queue:
            cur_state, path = queue.popleft()
            for block in blocks:
                for dest in destinations:
                    if dest == block or dest == cur_state[block]:
                        continue
                    ok, nxt = env.move(cur_state, block, dest)
                    if not ok or nxt is None:
                        continue
                    key = state_key(nxt)
                    if key in visited:
                        continue
                    nxt_path = path + [(block, dest)]
                    if is_goal(nxt, goal):
                        return RunResult(True, env.calls, nxt_path)
                    visited.add(key)
                    queue.append((nxt, nxt_path))
    except BudgetExhausted:
        return RunResult(False, env.calls, [])

    return RunResult(False, env.calls, [])


# ---------------------------------------------------------------------------
# Agent B: 3-Primitive Reasoning Core (Boundary #1 + Persistence #2 + Probing #3)
# ---------------------------------------------------------------------------
class ThreePrimitiveCore:
    """Domain-agnostic solver using Boundary discovery, Goal Persistence, and Probing."""

    def __init__(self, env: BlackBoxBlocksEnv, neutral: str, trace: bool = False) -> None:
        self.env = env
        self.neutral = neutral
        self.trace = trace
        # Learned blocker boundary predicates (discovered via counterfactual probing):
        #   "val_eq_block" -> any entry k with state[k] == block blocks move(block, dest)
        #   "val_eq_dest"  -> any entry k with state[k] == dest  blocks move(block, dest)
        self.learned_boundaries: list[str] = []

    def _log(self, msg: str) -> None:
        if self.trace:
            print(msg)

    def _match_learned_boundary(
        self, state: State, block: str, dest: str
    ) -> tuple[str, str] | None:
        """Check already-discovered boundary rules before spending new probes."""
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

    def _discover_blocker(
        self, state: State, block: str, dest: str
    ) -> tuple[str, str] | None:
        """Primitive #1 (Boundary) + #3 (Probing): isolate a blocking entry via
        O(log n) counterfactual binary search without any hardcoded rules.
        """
        known = self._match_learned_boundary(state, block, dest)
        if known is not None:
            return known

        # Only entries not currently at the neutral value can be mutated to neutral.
        candidates = [k for k, v in state.items() if v != self.neutral]
        if not candidates:
            return None

        def probe_keeping(active_keys: list[str]) -> bool:
            active_set = set(active_keys)
            mutated = {
                k: (v if k in active_set else self.neutral) for k, v in state.items()
            }
            ok, _ = self.env.move(mutated, block, dest)
            return ok

        # Confirm clearing all candidates flips INVALID -> VALID (establishes clash).
        if not probe_keeping([]):
            return None

        # Binary search to isolate a single entry whose presence alone causes INVALID.
        lo_set = list(candidates)
        while len(lo_set) > 1:
            mid = len(lo_set) // 2
            left = lo_set[:mid]
            right = lo_set[mid:]
            if not probe_keeping(left):
                lo_set = left
            else:
                lo_set = right

        blocker = lo_set[0]
        blocker_val = state[blocker]

        # Generalize the observed contradiction into a persistent boundary rule.
        if blocker_val == block and "val_eq_block" not in self.learned_boundaries:
            self.learned_boundaries.append("val_eq_block")
            desc = (
                f"DISCOVERED boundary via counterfactual probe: "
                f"state[{blocker}] == '{blocker_val}' (matches block '{block}')"
            )
        elif blocker_val == dest and "val_eq_dest" not in self.learned_boundaries:
            self.learned_boundaries.append("val_eq_dest")
            desc = (
                f"DISCOVERED boundary via counterfactual probe: "
                f"state[{blocker}] == '{blocker_val}' (matches dest '{dest}')"
            )
        else:
            desc = (
                f"DISCOVERED blocker entry via counterfactual probe: "
                f"state[{blocker}] == '{blocker_val}'"
            )
        return blocker, desc

    def _topological_order(
        self, base_order: list[str], precedences: list[tuple[str, str]]
    ) -> list[str]:
        """Order goals respecting discovered (before -> after) precedence edges."""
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

    def solve(self, start: State, goal: State) -> RunResult:
        base_order = list(goal.keys())
        precedences: list[tuple[str, str]] = []
        attempt = 0

        try:
            while True:
                attempt += 1
                goal_order = self._topological_order(base_order, precedences)
                self._log(
                    f"--- Plan Attempt #{attempt} | Goal order: "
                    + ", ".join(f"{k}->{goal[k]}" for k in goal_order)
                    + " ---"
                )

                state = dict(start)
                plan: list[Move] = []
                achieved: set[str] = set()
                clobber_edge: tuple[str, str] | None = None

                for top_k in goal_order:
                    top_dest = goal[top_k]
                    if state[top_k] == top_dest:
                        achieved.add(top_k)
                        self._log(f"  [Skip] {top_k}->{top_dest} already satisfied.")
                        continue

                    # Persistent goal/subgoal stack (Primitive #2): LIFO stack of (block, dest).
                    stack: list[Move] = [(top_k, top_dest)]
                    seen_in_subtask: set[tuple[str, str]] = set()

                    while stack:
                        x, y = stack[-1]
                        if state[x] == y:
                            stack.pop()
                            continue

                        role = "Main goal" if len(stack) == 1 else f"Subgoal (depth {len(stack) - 1})"
                        self._log(f"  [{role}] Active target: {x} -> {y}")

                        # Check if executing this subgoal would clobber an already-achieved goal.
                        if x in achieved and goal[x] != y:
                            # Attribute the conflict to the nearest unachieved goal on the stack
                            # that required moving x (falling back to top_k).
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
                                f"    ! Backtracking & reordering: schedule "
                                f"'{requester}->{goal[requester]}' before '{x}->{goal[x]}'."
                            )
                            clobber_edge = (requester, x)
                            break

                        self._log(f"    Probe env.move({x}, {y}) ...")
                        ok, nxt = self.env.move(state, x, y)
                        if ok and nxt is not None:
                            state = nxt
                            plan.append((x, y))
                            stack.pop()
                            self._log(f"    -> VALID | New state: {state}")
                            continue

                        self._log(f"    -> INVALID clash on ({x} -> {y})")
                        found = self._discover_blocker(state, x, y)
                        if found is None:
                            return RunResult(False, self.env.calls, [])

                        blocker, reason = found
                        self._log(f"    -> Blocker isolated: {blocker} ({reason})")

                        subgoal = (blocker, self.neutral)
                        if subgoal in seen_in_subtask:
                            # Cycle detected while resolving subgoal; abort this ordering.
                            clobber_edge = (top_k, blocker)
                            break
                        seen_in_subtask.add(subgoal)

                        self._log(
                            f"    -> Push subgoal: {blocker} -> {self.neutral} "
                            f"(pausing {x} -> {y})"
                        )
                        stack.append(subgoal)

                    if clobber_edge is not None:
                        break
                    achieved.add(top_k)

                if clobber_edge is None and is_goal(state, goal):
                    self._log(f"  => GOAL REACHED in {len(plan)} moves!")
                    return RunResult(True, self.env.calls, plan)

                if clobber_edge is None or clobber_edge in precedences:
                    return RunResult(False, self.env.calls, [])
                precedences.append(clobber_edge)

        except BudgetExhausted:
            return RunResult(False, self.env.calls, [])


def solve_three_primitive(
    start: State, goal: State, budget: int = BUDGET, trace: bool = False
) -> RunResult:
    env = BlackBoxBlocksEnv(budget=budget)
    non_keys = (set(start.values()) | set(goal.values())) - set(start.keys())
    neutral = sorted(non_keys)[0]
    core = ThreePrimitiveCore(env=env, neutral=neutral, trace=trace)
    return core.solve(start, goal)


def verify_plan(start: State, goal: State, plan: list[Move]) -> bool:
    env = BlackBoxBlocksEnv(budget=len(plan) + 1)
    state = dict(start)
    for block, dest in plan:
        ok, nxt = env.move(state, block, dest)
        if not ok or nxt is None:
            return False
        state = nxt
    return is_goal(state, goal)


def main() -> None:
    # Stage 1: 3-block Sussman Anomaly
    s1_start: State = {"A": "table", "B": "table", "C": "A"}
    s1_goal: State = {"A": "B", "B": "C", "C": "table"}

    # Stage 2: 12-block Scrambled Towers (3 tangled stacks of 4 blocks)
    # Stack 1: A on E on I on L on table
    # Stack 2: B on F on J on D on table
    # Stack 3: C on G on K on H on table
    # Goal:    A on B on C on D on E on F on G on H on I on J on K on L on table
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

    print("=" * 78)
    print("STAGE 1 TRACE: 3-Block Sussman Anomaly (3-Primitive Reasoning Core)")
    print("=" * 78)
    print(f"Start: {s1_start}")
    print(f"Goal : {s1_goal}\n")
    s1_core = solve_three_primitive(s1_start, s1_goal, budget=BUDGET, trace=True)
    s1_bfs = solve_bfs(s1_start, s1_goal, budget=BUDGET)

    assert s1_core.solved and verify_plan(s1_start, s1_goal, s1_core.plan)
    assert s1_bfs.solved and verify_plan(s1_start, s1_goal, s1_bfs.plan)

    s2_bfs = solve_bfs(s2_start, s2_goal, budget=BUDGET)
    s2_core = solve_three_primitive(s2_start, s2_goal, budget=BUDGET, trace=False)
    assert s2_core.solved and verify_plan(s2_start, s2_goal, s2_core.plan)

    print()
    print("=" * 78)
    print(f"SUMMARY TABLE (Strict Budget: {BUDGET} env.move calls)")
    print("=" * 78)
    header = f"{'Stage':<28} | {'Agent':<18} | {'Solved':<6} | {'Probes':>7} | {'Plan Len':>8}"
    print(header)
    print("-" * len(header))

    rows = [
        ("Stage 1: Sussman (3 blk)", "Brute-Force BFS", s1_bfs),
        ("Stage 1: Sussman (3 blk)", "3-Primitive Core", s1_core),
        ("Stage 2: Scrambled (12 blk)", "Brute-Force BFS", s2_bfs),
        ("Stage 2: Scrambled (12 blk)", "3-Primitive Core", s2_core),
    ]
    for stage_name, agent_name, res in rows:
        solved_str = "Y" if res.solved else "N"
        plan_str = str(len(res.plan)) if res.solved else "-"
        print(
            f"{stage_name:<28} | {agent_name:<18} | {solved_str:<6} | "
            f"{res.calls:>7} | {plan_str:>8}"
        )


if __name__ == "__main__":
    main()
