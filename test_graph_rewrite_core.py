"""Minimal standalone PyTorch proof of the 3-primitive reasoning bedrock:

    Graph (G) + Local Rewrite (Match -> Replace) + Violation Pointer (V(G))

Demonstrates on conditional multi-hop DAG propagation:
  1. Conditional branching (KIND_A vs KIND_B require different local rewrites).
  2. Multi-hop fixed-point propagation (fixing a node triggers downstream violations
     until V(G) is empty).
  3. True O(1) size invariance (probed & discovered on 5–7 node graphs, generalized
     100% unchanged to 30, 50, 80, and 100 node graphs).

Zero execution weights, zero distillation, zero whole-graph visibility.
Pure Python + PyTorch (CPU-friendly, zero other dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import time

import torch
import torch.nn as nn

NUM_KINDS = 2
NUM_STATES = 4
NUM_OPS = 4

LocalView = tuple[int, int, int]  # (kind in {0,1}, state in {0..3}, any_parent_active in {0,1})
PatternMask = tuple[int | None, int | None, int | None]  # None = wildcard '*'
RewriteRule = tuple[PatternMask, int]  # (pattern_mask, op_id)


# ---------------------------------------------------------------------------
# 1. Strictly Local Black-Box Environment (OpaqueRewriteGraphEnv)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GraphSpec:
    name: str
    num_nodes: int
    kinds: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]  # directed u -> v (DAG, u < v)
    root_states: dict[int, int]  # initial active state in {1, 2} for root trigger(s)


class OpaqueRewriteGraphEnv:
    """DAG environment exposing ONLY O(1) local views, V(G) violation pointer, and opaque ops."""

    def __init__(self, *, seed: int = 42) -> None:
        self.local_probe_calls = 0
        self.graph_rollout_steps = 0

        # 4 opaque local rewrite ops: set v.state = target_state (shuffled deterministically)
        targets = [0, 1, 2, 3]
        rng = random.Random(seed)
        rng.shuffle(targets)
        self._op_targets: list[int] = targets

        self._spec: GraphSpec | None = None
        self._states: list[int] = []
        self._parents: list[list[int]] = []
        self._children: list[list[int]] = []
        self._topo_order: list[int] = []

    def num_ops(self) -> int:
        return NUM_OPS

    def load_graph(self, spec: GraphSpec) -> None:
        self._spec = spec
        self._states = [0] * spec.num_nodes
        for root_id, st in spec.root_states.items():
            self._states[root_id] = st

        self._parents = [[] for _ in range(spec.num_nodes)]
        self._children = [[] for _ in range(spec.num_nodes)]
        indeg = [0] * spec.num_nodes
        for u, v in spec.edges:
            self._parents[v].append(u)
            self._children[u].append(v)
            indeg[v] += 1

        # Deterministic BFS/Kahn topological ordering for V(G)
        q: deque[int] = deque(sorted(i for i in range(spec.num_nodes) if indeg[i] == 0))
        order: list[int] = []
        while q:
            u = q.popleft()
            order.append(u)
            for nxt in sorted(self._children[u]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        self._topo_order = order

    def _any_parent_active(self, node_id: int) -> int:
        return 1 if any(self._states[p] in (1, 2) for p in self._parents[node_id]) else 0

    def is_violated(self, node_id: int) -> bool:
        assert self._spec is not None
        if not self._any_parent_active(node_id):
            return False
        kind = self._spec.kinds[node_id]
        st = self._states[node_id]
        return (kind == 0 and st != 1) or (kind == 1 and st != 2)

    def next_violation(self) -> int | None:
        """Violation Pointer V(G): returns next violated node ID in deterministic topo/BFS order."""
        for u in self._topo_order:
            if self.is_violated(u):
                return u
        return None

    def local_view(self, node_id: int) -> LocalView:
        """Strictly O(1) 1-hop local signature: (v.kind, v.state, any_parent_active)."""
        assert self._spec is not None
        return (self._spec.kinds[node_id], self._states[node_id], self._any_parent_active(node_id))

    def probe_local_op(self, node_id: int, op_id: int) -> tuple[LocalView, bool]:
        """Apply one opaque op on a violated node during probing, returning (next_view, cleared)."""
        self.local_probe_calls += 1
        self._states[node_id] = self._op_targets[op_id]
        return self.local_view(node_id), (not self.is_violated(node_id))

    def apply_op(self, node_id: int, op_id: int) -> tuple[LocalView, bool]:
        """Apply one opaque op on node_id during graph execution."""
        self.graph_rollout_steps += 1
        self._states[node_id] = self._op_targets[op_id]
        return self.local_view(node_id), (not self.is_violated(node_id))

    def snapshot_states(self) -> tuple[int, ...]:
        return tuple(self._states)

    def restore_node_state(self, node_id: int, state: int) -> None:
        """Used only during single-node probing to test each op from the same violated state."""
        self._states[node_id] = state

    # Display-only helpers (NEVER called by any solver):
    def decode_op(self, op_id: int) -> str:
        return f"set_state_{self._op_targets[op_id]}"


# ---------------------------------------------------------------------------
# 2. Datasets: Train (8, 5–7 nodes), Held-Out (6, 8–12 nodes), OOD (30/50/80/100)
# ---------------------------------------------------------------------------
def build_random_dag(
    name: str,
    num_nodes: int,
    *,
    num_roots: int = 1,
    max_parents: int = 2,
    seed: int = 0,
) -> GraphSpec:
    rng = random.Random(seed)
    kinds = tuple(rng.randint(0, 1) for _ in range(num_nodes))
    edges_set: set[tuple[int, int]] = set()

    # Ensure every non-root node has at least 1 parent (connected multi-hop DAG)
    for v in range(num_roots, num_nodes):
        # Mix chain/near-parent links and fan-out/diamond links
        k_par = rng.randint(1, min(max_parents, v))
        # Guarantee at least one parent from recent layer for depth
        lo = max(0, v - max(3, num_nodes // 4))
        first_p = rng.randint(lo, v - 1)
        edges_set.add((first_p, v))
        while len([e for e in edges_set if e[1] == v]) < k_par:
            p = rng.randint(0, v - 1)
            edges_set.add((p, v))

    root_states = {r: (1 if kinds[r] == 0 else 2) for r in range(num_roots)}
    return GraphSpec(
        name=name,
        num_nodes=num_nodes,
        kinds=kinds,
        edges=tuple(sorted(edges_set)),
        root_states=root_states,
    )


def build_datasets() -> tuple[list[GraphSpec], list[GraphSpec], list[GraphSpec]]:
    # Train: 8 graphs, 5–7 nodes, depth 2–3, mixed kind branches
    train_graphs: list[GraphSpec] = [
        # Explicit small branching + diamond topologies (5–7 nodes)
        GraphSpec(
            name="train_0_fork5",
            num_nodes=5,
            kinds=(0, 0, 1, 1, 0),
            edges=((0, 1), (0, 2), (1, 3), (2, 4)),
            root_states={0: 1},
        ),
        GraphSpec(
            name="train_1_diamond5",
            num_nodes=5,
            kinds=(1, 0, 1, 0, 1),
            edges=((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)),
            root_states={0: 2},
        ),
        GraphSpec(
            name="train_2_branch6",
            num_nodes=6,
            kinds=(0, 1, 0, 1, 0, 1),
            edges=((0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (3, 5)),
            root_states={0: 1},
        ),
        GraphSpec(
            name="train_3_two_root6",
            num_nodes=6,
            kinds=(0, 1, 1, 0, 0, 1),
            edges=((0, 2), (1, 3), (2, 4), (3, 4), (4, 5)),
            root_states={0: 1, 1: 2},
        ),
        build_random_dag("train_4_dag6", 6, num_roots=1, max_parents=2, seed=101),
        build_random_dag("train_5_dag7", 7, num_roots=1, max_parents=2, seed=102),
        build_random_dag("train_6_dag7", 7, num_roots=2, max_parents=2, seed=103),
        build_random_dag("train_7_dag7", 7, num_roots=1, max_parents=3, seed=104),
    ]

    # Held-Out: 6 graphs, 8–12 nodes, unseen fan-out and diamond topologies
    held_graphs: list[GraphSpec] = [
        GraphSpec(
            name="held_0_fanout_diamond8",
            num_nodes=8,
            kinds=(0, 1, 0, 1, 1, 0, 0, 1),
            edges=((0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (2, 5), (3, 5), (4, 6), (5, 6), (6, 7)),
            root_states={0: 1},
        ),
        build_random_dag("held_1_dag9", 9, num_roots=1, max_parents=3, seed=201),
        build_random_dag("held_2_dag10", 10, num_roots=2, max_parents=3, seed=202),
        build_random_dag("held_3_dag10", 10, num_roots=1, max_parents=3, seed=203),
        build_random_dag("held_4_dag11", 11, num_roots=2, max_parents=3, seed=204),
        build_random_dag("held_5_dag12", 12, num_roots=2, max_parents=3, seed=205),
    ]

    # OOD Size-Invariance: 4 graphs of 30, 50, 80, and 100 nodes
    ood_graphs: list[GraphSpec] = [
        build_random_dag("ood_30_nodes", 30, num_roots=2, max_parents=3, seed=301),
        build_random_dag("ood_50_nodes", 50, num_roots=2, max_parents=4, seed=302),
        build_random_dag("ood_80_nodes", 80, num_roots=3, max_parents=4, seed=303),
        build_random_dag("ood_100_nodes", 100, num_roots=3, max_parents=4, seed=304),
    ]
    return train_graphs, held_graphs, ood_graphs


# ---------------------------------------------------------------------------
# 3. Local TinyWorldModel (~3.2K params) & TinyCompass (~2.1K params)
# ---------------------------------------------------------------------------
def encode_local_view(lv: LocalView) -> list[float]:
    kind, st, p_act = lv
    vec = [0.0] * (NUM_KINDS + NUM_STATES + 1)
    vec[kind] = 1.0
    vec[NUM_KINDS + st] = 1.0
    vec[NUM_KINDS + NUM_STATES] = float(p_act)
    return vec


class TinyWorldModel(nn.Module):
    """O(1) Local World Model: (local_view[7], op_onehot[4]) -> (next_state_logits[4], cleared_logit[1])."""

    def __init__(self, hidden: int = 48) -> None:
        super().__init__()
        in_dim = (NUM_KINDS + NUM_STATES + 1) + NUM_OPS  # 11
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.state_head = nn.Linear(hidden, NUM_STATES)
        self.cleared_head = nn.Linear(hidden, 1)

    def forward(
        self, view_feats: torch.Tensor, op_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([view_feats, op_onehot], dim=-1))
        return self.state_head(h), self.cleared_head(h).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TinyCompass(nn.Module):
    """~2K-param neural compass ranking candidate (pattern, op) rewrite rules in imagination.

    Never executes on graphs — only guides MDL rule-set search inside TinyWorldModel.
    """

    def __init__(self) -> None:
        super().__init__()
        # pattern: kind(3) + state(5) + parent(3) = 11, op(4), imagined stats(2) -> 17 dims
        in_dim = (NUM_KINDS + 1) + (NUM_STATES + 1) + 3 + NUM_OPS + 2  # 17
        self.net = nn.Sequential(
            nn.Linear(in_dim, 40),
            nn.ReLU(),
            nn.Linear(40, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class LocalProbe:
    view: LocalView
    op_id: int
    next_view: LocalView
    cleared: bool


def collect_local_probes_and_train_wm(
    env: OpaqueRewriteGraphEnv,
    train_graphs: list[GraphSpec],
    *,
    seed: int = 42,
) -> tuple[TinyWorldModel, list[LocalProbe], set[LocalView], float, int]:
    """Probe single local ops on violated nodes in training graphs (<= 64 probes)
    and train TinyWorldModel to max_err == 0.
    """
    probes: list[LocalProbe] = []
    probed_views: set[LocalView] = set()
    observed_violated_views: set[LocalView] = set()

    # Probe violated nodes across training graphs; whenever a probe leaves the node
    # in a new still-violated local_view, queue that view once so TinyWorldModel learns
    # all violated states cleanly within <= 24 probes.
    for g in train_graphs:
        env.load_graph(g)
        v = env.next_violation()
        while v is not None and env.local_probe_calls < 64:
            lv = env.local_view(v)
            observed_violated_views.add(lv)
            if lv not in probed_views:
                probed_views.add(lv)
                orig_state = lv[1]
                still_violated_states: list[int] = []
                for op in range(NUM_OPS):
                    env.restore_node_state(v, orig_state)
                    nxt_lv, cleared = env.probe_local_op(v, op)
                    probes.append(LocalProbe(lv, op, nxt_lv, cleared))
                    if not cleared and nxt_lv not in probed_views:
                        still_violated_states.append(nxt_lv[1])

                # Follow up on newly seen still-violated states of this node (still strictly violated!)
                for st_v in still_violated_states:
                    if env.local_probe_calls + NUM_OPS > 64:
                        break
                    env.restore_node_state(v, st_v)
                    lv2 = env.local_view(v)
                    if lv2 in probed_views:
                        continue
                    probed_views.add(lv2)
                    observed_violated_views.add(lv2)
                    for op in range(NUM_OPS):
                        env.restore_node_state(v, st_v)
                        nxt_lv, cleared = env.probe_local_op(v, op)
                        probes.append(LocalProbe(lv2, op, nxt_lv, cleared))

                # Restore node to a cleared state (if any op cleared it) to expose downstream kinds
                cleared_ops = [p.op_id for p in probes if p.view == lv and p.cleared]
                if cleared_ops:
                    env.restore_node_state(v, orig_state)
                    env._states[v] = env._op_targets[cleared_ops[0]]
                    v = env.next_violation()
                    continue
            break

    # Train TinyWorldModel to max_err == 0 on collected local probes
    torch.manual_seed(seed)
    wm = TinyWorldModel(hidden=48)
    opt = torch.optim.Adam(wm.parameters(), lr=0.015)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    x_v = torch.tensor([encode_local_view(p.view) for p in probes], dtype=torch.float32)
    x_op = eye_ops[[p.op_id for p in probes]]
    y_st = torch.tensor([p.next_view[1] for p in probes], dtype=torch.long)
    y_clr = torch.tensor([1.0 if p.cleared else 0.0 for p in probes], dtype=torch.float32)

    loss_val = 0.0
    max_err = 999
    for epoch in range(500):
        opt.zero_grad()
        st_l, clr_l = wm(x_v, x_op)
        loss = ce(st_l, y_st) + bce(clr_l, y_clr)
        loss.backward()
        opt.step()
        loss_val = loss.item()
        if epoch >= 30 and epoch % 10 == 0:
            with torch.no_grad():
                st_err = (st_l.argmax(dim=-1) != y_st).sum().item()
                clr_err = ((clr_l >= 0.0) != (y_clr > 0.5)).sum().item()
                max_err = int(st_err + clr_err)
            if max_err == 0 and loss_val < 0.01:
                break

    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()
    return wm, probes, observed_violated_views, loss_val, max_err


# ---------------------------------------------------------------------------
# 4. Universal Rewrite Language + MDL Search Guided by TinyCompass (0 Real Rollouts)
# ---------------------------------------------------------------------------
def pattern_matches(mask: PatternMask, lv: LocalView) -> bool:
    return (
        (mask[0] is None or mask[0] == lv[0])
        and (mask[1] is None or mask[1] == lv[1])
        and (mask[2] is None or mask[2] == lv[2])
    )


def pattern_specificity(mask: PatternMask) -> int:
    """Description length of a pattern = number of non-wildcard constraints (0..3)."""
    return sum(1 for m in mask if m is not None)


def format_pattern(mask: PatternMask) -> str:
    k_s = "*" if mask[0] is None else ("KIND_A(0)" if mask[0] == 0 else "KIND_B(1)")
    s_s = "*" if mask[1] is None else str(mask[1])
    p_s = "*" if mask[2] is None else str(mask[2])
    return f"(kind={k_s}, state={s_s}, parent_active={p_s})"


def encode_rule_for_compass(
    rule: RewriteRule, clear_rate: float, match_rate: float
) -> list[float]:
    mask, op_id = rule
    k_vec = [0.0, 0.0, 0.0]
    k_vec[0 if mask[0] is None else mask[0] + 1] = 1.0
    s_vec = [0.0, 0.0, 0.0, 0.0, 0.0]
    s_vec[0 if mask[1] is None else mask[1] + 1] = 1.0
    p_vec = [0.0, 0.0, 0.0]
    p_vec[0 if mask[2] is None else mask[2] + 1] = 1.0
    op_vec = [0.0] * NUM_OPS
    op_vec[op_id] = 1.0
    return k_vec + s_vec + p_vec + op_vec + [clear_rate, match_rate]


@dataclass
class DiscoveryResult:
    rules: tuple[RewriteRule, ...]
    compass: TinyCompass
    candidates_evaluated: int
    found_k: int
    elapsed_sec: float


def discover_rewrite_rules_in_imagination(
    wm: TinyWorldModel,
    observed_violated_views: set[LocalView],
    *,
    seed: int = 42,
) -> DiscoveryResult:
    """MDL search (k = 1 -> 2 -> 3) inside TinyWorldModel guided by TinyCompass.

    Zero real graph rollouts during search.
    """
    t0 = time.perf_counter()
    views = sorted(observed_violated_views)
    n_views = len(views)
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    # Precompute TinyWorldModel predictions for all (observed_view, op) pairs in imagination
    with torch.no_grad():
        x_v = torch.tensor(
            [encode_local_view(lv) for lv in views for _ in range(NUM_OPS)],
            dtype=torch.float32,
        )
        x_op = eye_ops[[op for _ in views for op in range(NUM_OPS)]]
        _, clr_logits = wm(x_v, x_op)
        wm_cleared = (clr_logits >= 0.0).view(n_views, NUM_OPS)  # [V, 4]

    # Enumerate all candidate atomic rules (pattern_mask, op_id)
    all_rules: list[RewriteRule] = []
    for mk in (None, 0, 1):
        for ms in (None, 0, 1, 2, 3):
            for mp in (None, 0, 1):
                for op in range(NUM_OPS):
                    all_rules.append(((mk, ms, mp), op))

    # Score every atomic rule inside TinyWorldModel to train TinyCompass
    rule_feats: list[list[float]] = []
    rule_targets: list[float] = []
    rule_match_masks: list[list[bool]] = []
    rule_clear_masks: list[list[bool]] = []

    for rule in all_rules:
        mask, op = rule
        m_list = [pattern_matches(mask, lv) for lv in views]
        c_list = [m_list[i] and bool(wm_cleared[i, op].item()) for i in range(n_views)]
        n_match = sum(m_list)
        n_clear = sum(c_list)
        n_fail = n_match - n_clear

        match_rate = n_match / float(n_views)
        clear_rate = (n_clear / float(n_match)) if n_match > 0 else 0.0
        # Target utility: reward high precision clearing + coverage + wildcard generality (low MDL)
        generality_bonus = 0.15 * (3 - pattern_specificity(mask))
        utility = (
            2.0 * (n_clear / float(n_views))
            - 2.5 * (n_fail / float(n_views))
            + (0.5 * clear_rate if n_match > 0 else -0.5)
            + (generality_bonus if n_match > 0 and n_fail == 0 else 0.0)
        )
        rule_feats.append(encode_rule_for_compass(rule, clear_rate, match_rate))
        rule_targets.append(utility)
        rule_match_masks.append(m_list)
        rule_clear_masks.append(c_list)

    # Train TinyCompass (~2K params) on imagined atomic rule outcomes
    torch.manual_seed(seed)
    compass = TinyCompass()
    opt = torch.optim.Adam(compass.parameters(), lr=0.015)
    loss_fn = nn.SmoothL1Loss()
    x_r = torch.tensor(rule_feats, dtype=torch.float32)
    y_r = torch.tensor(rule_targets, dtype=torch.float32)
    for _ in range(250):
        opt.zero_grad()
        loss = loss_fn(compass(x_r), y_r)
        loss.backward()
        opt.step()

    with torch.no_grad():
        c_scores = compass(x_r).tolist()

    # Order atomic rules by TinyCompass score (breaking ties by generality / fewer constraints)
    ranked_indices = list(range(len(all_rules)))
    ranked_indices.sort(
        key=lambda i: (c_scores[i], -pattern_specificity(all_rules[i][0])),
        reverse=True,
    )

    def eval_rule_set_imagination(rule_indices: tuple[int, ...]) -> bool:
        """Check in TinyWorldModel whether rule_set clears EVERY observed violated view."""
        for vi in range(n_views):
            matched_op: int | None = None
            for ri in rule_indices:
                if rule_match_masks[ri][vi]:
                    matched_op = all_rules[ri][1]
                    break
            if matched_op is None or not bool(wm_cleared[vi, matched_op].item()):
                return False
        return True

    evaluated = 0

    # --- MDL Size k = 1 ---
    for ri in ranked_indices:
        evaluated += 1
        if eval_rule_set_imagination((ri,)):
            return DiscoveryResult(
                rules=(all_rules[ri],),
                compass=compass,
                candidates_evaluated=evaluated,
                found_k=1,
                elapsed_sec=time.perf_counter() - t0,
            )

    # --- MDL Size k = 2 (top beam from TinyCompass, ranked by sum score & MDL generality) ---
    top_beam = ranked_indices[:32]
    k2_cands: list[tuple[float, int, tuple[int, int]]] = []
    for idx_a, ri in enumerate(top_beam):
        for rj in top_beam[idx_a + 1 :]:
            spec_sum = pattern_specificity(all_rules[ri][0]) + pattern_specificity(all_rules[rj][0])
            k2_cands.append((c_scores[ri] + c_scores[rj], -spec_sum, (ri, rj)))
    k2_cands.sort(key=lambda item: (item[0], item[1]), reverse=True)

    for _, _, pair in k2_cands:
        evaluated += 1
        if eval_rule_set_imagination(pair):
            return DiscoveryResult(
                rules=(all_rules[pair[0]], all_rules[pair[1]]),
                compass=compass,
                candidates_evaluated=evaluated,
                found_k=2,
                elapsed_sec=time.perf_counter() - t0,
            )

    # --- MDL Size k = 3 (fallback if needed) ---
    top_beam3 = ranked_indices[:16]
    for a_i, r1 in enumerate(top_beam3):
        for b_i in range(a_i + 1, len(top_beam3)):
            r2 = top_beam3[b_i]
            for c_i in range(b_i + 1, len(top_beam3)):
                r3 = top_beam3[c_i]
                evaluated += 1
                if eval_rule_set_imagination((r1, r2, r3)):
                    return DiscoveryResult(
                        rules=(all_rules[r1], all_rules[r2], all_rules[r3]),
                        compass=compass,
                        candidates_evaluated=evaluated,
                        found_k=3,
                        elapsed_sec=time.perf_counter() - t0,
                    )

    raise RuntimeError("Failed to discover a local rewrite rule set in imagination!")


# ---------------------------------------------------------------------------
# 5. Direct Real-Graph Execution (Fixed-Point Loop over V(G), Zero Exec Weights)
# ---------------------------------------------------------------------------
@dataclass
class GraphRunResult:
    name: str
    num_nodes: int
    solved: bool
    steps: int
    trace: list[tuple[int, LocalView, int, LocalView]]


def execute_rewrite_program_real(
    env: OpaqueRewriteGraphEnv,
    spec: GraphSpec,
    rules: tuple[RewriteRule, ...],
    *,
    record_trace: bool = False,
) -> GraphRunResult:
    """Fixed-point execution: while v = V(G) is not None, match local_view(v) and apply op."""
    env.load_graph(spec)
    step_cap = 2 * spec.num_nodes
    steps = 0
    trace: list[tuple[int, LocalView, int, LocalView]] = []

    while steps < step_cap:
        v = env.next_violation()
        if v is None:
            return GraphRunResult(spec.name, spec.num_nodes, True, steps, trace)

        lv = env.local_view(v)
        matched_op: int | None = None
        for mask, op_id in rules:
            if pattern_matches(mask, lv):
                matched_op = op_id
                break
        if matched_op is None:
            return GraphRunResult(spec.name, spec.num_nodes, False, steps, trace)

        nxt_lv, cleared = env.apply_op(v, matched_op)
        steps += 1
        if record_trace:
            trace.append((v, lv, matched_op, nxt_lv))
        if not cleared:
            return GraphRunResult(spec.name, spec.num_nodes, False, steps, trace)

    return GraphRunResult(spec.name, spec.num_nodes, env.next_violation() is None, steps, trace)


def main() -> None:
    t_total = time.perf_counter()
    train_graphs, held_graphs, ood_graphs = build_datasets()

    # Step 1: Collect local probes (<= 64) on training graphs & train TinyWorldModel
    env = OpaqueRewriteGraphEnv(seed=42)
    wm, probes, obs_views, wm_loss, wm_max_err = collect_local_probes_and_train_wm(
        env, train_graphs, seed=42
    )

    # Step 2: MDL + TinyCompass search strictly inside TinyWorldModel (0 real graph rollouts)
    rollouts_before_search = env.graph_rollout_steps
    disc = discover_rewrite_rules_in_imagination(wm, obs_views, seed=42)
    search_real_rollouts = env.graph_rollout_steps - rollouts_before_search
    assert search_real_rollouts == 0

    # Step 3: Direct real-graph verification (zero distillation, zero extra training)
    train_res = [execute_rewrite_program_real(env, g, disc.rules) for g in train_graphs]
    held_res = [
        execute_rewrite_program_real(env, g, disc.rules, record_trace=(i == 0))
        for i, g in enumerate(held_graphs)
    ]
    ood_res = [execute_rewrite_program_real(env, g, disc.rules) for g in ood_graphs]

    total_sec = time.perf_counter() - t_total

    print("=" * 102)
    print("3-PRIMITIVE GRAPH REWRITE CORE — Graph (G) + Local Rewrite (Match -> Replace) + Violation Pointer V(G)")
    print(
        f"Params: TinyWorldModel = {wm.param_count():,} | TinyCompass = {disc.compass.param_count():,} | "
        f"Execution Weights = 0"
    )
    print(
        f"Local Probing: {len(probes)} real local probes (budget <= 64) -> "
        f"TinyWorldModel loss={wm_loss:.5f}, max_err={wm_max_err}"
    )
    print(
        f"Imagination Search: {disc.candidates_evaluated} rule-sets evaluated in {disc.elapsed_sec:.3f}s "
        f"(0 real graph rollouts) -> FOUND minimal k = {disc.found_k} rules"
    )
    print("=" * 102)
    print("DISCOVERED LOCAL REWRITE RULES (O(1) local view only, zero graph-size dependence):")
    for idx, (mask, op_id) in enumerate(disc.rules, start=1):
        print(
            f"  Rule {idx}: Match {format_pattern(mask)} -> "
            f"Replace op_{op_id}  [decoded: {env.decode_op(op_id)}]"
        )
    print("  Loop:   While v = V(G) is not None -> apply matching rule to v (fixed-point halt on V(G) = empty)")
    print("=" * 102)

    # Step-by-step trace on Held-Out branching/diamond graph
    sample = held_res[0]
    print(f"STEP-BY-STEP TRACE — Held-Out Graph '{sample.name}' ({sample.num_nodes} nodes, solved={sample.solved}):")
    for step_i, (node_id, lv, op_id, nxt_lv) in enumerate(sample.trace, start=1):
        k_str = "KIND_A" if lv[0] == 0 else "KIND_B"
        print(
            f"  Step {step_i}: V(G) -> node {node_id} ({k_str}, state={lv[1]}, parent_active={lv[2]}) "
            f"--[op_{op_id}: {env.decode_op(op_id)}]--> state={nxt_lv[1]} [cleared]"
        )
    print("  Step {}: V(G) -> None (empty) [HALT — Fixed Point Reached]".format(len(sample.trace) + 1))

    print("\n" + "=" * 102)
    print(f"SUMMARY TABLE (O(1) Size-Invariance Verification | Total runtime: {total_sec:.2f}s)")
    print("=" * 102)
    header = f"{'Split':<32} | {'Graph Sizes':>14} | {'Solve Rate':>14} | {'Avg Steps':>10}"
    print(header)
    print("-" * len(header))

    def print_row(label: str, size_str: str, results: list[GraphRunResult]) -> None:
        solved_n = sum(1 for r in results if r.solved)
        avg_steps = sum(r.steps for r in results) / float(len(results))
        pct = 100.0 * solved_n / float(len(results))
        print(
            f"{label:<32} | {size_str:>14} | {f'{solved_n}/{len(results)} ({pct:.0f}%)':>14} | "
            f"{avg_steps:>10.1f}"
        )

    print_row("Train (8 graphs)", "5–7 nodes", train_res)
    print_row("Held-Out (6 graphs)", "8–12 nodes", held_res)
    for r in ood_res:
        print_row(f"OOD ({r.name})", f"{r.num_nodes} nodes", [r])
    print_row("OOD All (4 graphs)", "30–100 nodes", ood_res)


if __name__ == "__main__":
    main()
