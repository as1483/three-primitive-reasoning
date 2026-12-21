"""Active Observational State-Discovery Reasoning Core — ZERO Self-Play, ZERO Templates.

STRICT FIRST-PRINCIPLES ARCHITECTURE (PURE PYTHON, ZERO NEURAL GUESSER, ZERO PRE-SOLVED EXAMPLES):
  1. Active Minimal Probing (Probing):
     - Given ONLY a black-box Goal(sample_x, tension), actively probes small prefixes (len 0..3)
       and controlled 1-step extensions p -> p + [v].
  2. Contradiction-Driven State Discovery (Boundary + Persistence):
     - Tests whether the current observable state tuple S(p) deterministically predicts S(p + [v]).
     - Whenever a contradiction exists — two prefixes p1, p2 with S(p1) == S(p2) diverge on some
       continuation w: f(p1 + w) != f(p2 + w) — the core uses that distinguishing experiment w
       itself as a causal measuring instrument:
         * Absolute causal shift: h(p) = f(p + w) - f(w)
         * Relative causal shift: h(p) = f(p + w) - f(p)
       turning the hidden state 100% OBSERVABLE at every prefix p!
     - If distinguishable states keep growing past the scalar budget (e.g., LC 907), the core
       honestly diagnoses that fixed-scalar state is insufficient (non-scalar / sequence state).
  3. Local 1-Step Transition Deduction (Boundary Splitting):
     - With every state variable observable at every step t, each 1-step update
       s_k(t) = F_k(s(t-1), cur) is deduced directly from observed transitions using only raw
       atomic expressions ({0, 1, cur, s_i}, +, -) and contradiction-driven splits (atomic
       comparisons a cmp b or branch-value comparisons e1 > e2 / e1 < e2). Zero `max`/`min` ops.
  4. Scale-Escalating Falsification (Boundary):
     - Verifies the deduced recurrence on unseen lengths L -> 2L -> 4L -> 8L (up to len 48).
     - Any counterexample's prefixes are added back to the observation table and the loop resumes.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any, Callable


# ---------------------------------------------------------------------------
# 1. Unified Black-Box Goal Interface (0 pre-solved examples)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Goal:
    name: str
    sample_x: Callable[[int, random.Random], list[int]]
    tension: Callable[[list[int], int], float]


def query_goal_value(goal: Goal, x: list[int], cache: dict[tuple[int, ...], int]) -> int:
    """Recover exact target f(x) purely from black-box Goal.tension(x, out)."""
    tx = tuple(x)
    v = cache.get(tx)
    if v is not None:
        return v
    t0 = goal.tension(x, 0)
    if t0 == 0.0:
        val = 0
    else:
        tp = goal.tension(x, 1)
        tm = goal.tension(x, -1)
        val = int(round(t0)) if tp < tm else -int(round(t0))
        if goal.tension(x, val) != 0.0:
            # Fallback sign check if tension is non-linear
            val = -val if goal.tension(x, -val) == 0.0 else val
    cache[tx] = val
    return val


# ---------------------------------------------------------------------------
# 2. Pure 1-Step Expression & Boundary-Split Transition Language (Zero max/min)
# ---------------------------------------------------------------------------
# Expr:
#   ("const", c)       c in {0, 1}
#   ("cur",)           current input element
#   ("s", idx)         state variable s[idx]
#   ("add", e1, e2)    e1 + e2
#   ("sub", e1, e2)    e1 - e2
Expr = tuple[Any, ...]

# Cond:
#   ("cmp", sym, e1, e2)   sym in {">", "<", "=="}
Cond = tuple[str, str, Expr, Expr]

# Rule (Decision Tree over 1-step expressions):
#   ("leaf", expr)
#   ("if", cond, then_rule, else_rule)
Rule = tuple[Any, ...]


def eval_expr(e: Expr, s: tuple[int, ...], cur: int) -> int:
    k = e[0]
    if k == "const":
        return e[1]
    if k == "cur":
        return cur
    if k == "s":
        return s[e[1]]
    if k == "add":
        return eval_expr(e[1], s, cur) + eval_expr(e[2], s, cur)
    if k == "sub":
        return eval_expr(e[1], s, cur) - eval_expr(e[2], s, cur)
    raise ValueError(k)


def eval_cond(c: Cond, s: tuple[int, ...], cur: int) -> bool:
    _, sym, e1, e2 = c
    v1 = eval_expr(e1, s, cur)
    v2 = eval_expr(e2, s, cur)
    if sym == ">":
        return v1 > v2
    if sym == "<":
        return v1 < v2
    return v1 == v2


def eval_rule(r: Rule, s: tuple[int, ...], cur: int) -> int:
    if r[0] == "leaf":
        return eval_expr(r[1], s, cur)
    _, cond, tr, er = r
    return eval_rule(tr, s, cur) if eval_cond(cond, s, cur) else eval_rule(er, s, cur)


def fmt_expr(e: Expr) -> str:
    k = e[0]
    if k == "const":
        return str(e[1])
    if k == "cur":
        return "cur"
    if k == "s":
        return f"s{e[1]}"
    if k == "add":
        return f"({fmt_expr(e[1])} + {fmt_expr(e[2])})"
    return f"({fmt_expr(e[1])} - {fmt_expr(e[2])})"


def fmt_rule(r: Rule) -> str:
    if r[0] == "leaf":
        return fmt_expr(r[1])
    _, (_, sym, e1, e2), tr, er = r
    return f"({fmt_rule(tr)} if {fmt_expr(e1)} {sym} {fmt_expr(e2)} else {fmt_rule(er)})"


def build_atomic_exprs(k_state: int) -> list[Expr]:
    """Flat, symmetric 1-step atomic expressions over {0, 1, cur, s_0..s_{K-1}}."""
    atoms: list[Expr] = [("const", 0), ("const", 1), ("cur",)] + [("s", i) for i in range(k_state)]
    exprs: list[Expr] = list(atoms)
    # Binary + and - over atoms (excluding trivial const+const or x-x)
    var_atoms = [("cur",)] + [("s", i) for i in range(k_state)]
    for i, a in enumerate(var_atoms):
        for j, b in enumerate(var_atoms):
            if i <= j:
                exprs.append(("add", a, b))
            if i != j:
                exprs.append(("sub", a, b))
        exprs.append(("sub", ("const", 0), a))  # negation: 0 - a
        exprs.append(("add", a, ("const", 1)))  # increment: a + 1
    return exprs


def deduce_local_rule(
    transitions: list[tuple[tuple[int, ...], int, int]], k_state: int, *, max_depth: int = 2
) -> Rule | None:
    """Deduce a 1-step rule F(s, cur) -> target from exact observed transitions via Boundary splitting."""
    if not transitions:
        return ("leaf", ("const", 0))
    exprs = build_atomic_exprs(k_state)

    # Precompute expression values on all transitions for speed
    n = len(transitions)
    expr_vals: list[list[int]] = [[eval_expr(e, s, cur) for s, cur, _ in transitions] for e in exprs]
    targets = [t for _, _, t in transitions]

    # Candidate atomic comparisons over state atoms {0, cur, s_0..s_{K-1}}
    cmp_atoms: list[Expr] = [("const", 0), ("cur",)] + [("s", i) for i in range(k_state)]
    atom_conds: list[tuple[Cond, list[bool]]] = []
    for i, a in enumerate(cmp_atoms):
        for j, b in enumerate(cmp_atoms):
            if i == j:
                continue
            for sym in (">", "<", "=="):
                if sym == "==" and i > j:
                    continue
                c: Cond = ("cmp", sym, a, b)
                atom_conds.append((c, [eval_cond(c, s, cur) for s, cur, _ in transitions]))

    def _solve(idxs: list[int], depth: int) -> Rule | None:
        # 1. Check if any single atomic expression explains 100% of idxs
        best_e_idx = -1
        best_hits = -1
        for ei, vals in enumerate(expr_vals):
            hits = sum(1 for i in idxs if vals[i] == targets[i])
            if hits == len(idxs):
                return ("leaf", exprs[ei])
            if hits > best_hits:
                best_hits = hits
                best_e_idx = ei

        if depth <= 0 or best_hits <= 0:
            return None

        # 2. Boundary Contradiction Split: find two expressions (e1, e2) that jointly cover idxs
        #    (or one top expression + recursive split on the residual)
        # First rank top expressions by coverage on idxs
        cov_list: list[tuple[int, int]] = []
        for ei, vals in enumerate(expr_vals):
            h = sum(1 for i in idxs if vals[i] == targets[i])
            if h > 0:
                cov_list.append((h, ei))
        cov_list.sort(reverse=True)
        top_es = [ei for _, ei in cov_list[:10]]

        # 2a. Clean 2-branch split: check if a pair (e1, e2) is cleanly separated by
        #     either branch-value comparison (e1 > e2 / e1 < e2) OR an atomic comparison (a cmp b)!
        for idx1_pos, e1 in enumerate(top_es):
            v1 = expr_vals[e1]
            for e2 in top_es[idx1_pos + 1 :]:
                v2 = expr_vals[e2]
                # Must jointly cover 100% of idxs
                if not all(v1[i] == targets[i] or v2[i] == targets[i] for i in idxs):
                    continue
                # Check branch-value boundary: e1 > e2 or e1 < e2
                for sym in (">", "<"):
                    ok = True
                    for i in idxs:
                        pick = v1[i] if ((v1[i] > v2[i]) if sym == ">" else (v1[i] < v2[i])) else v2[i]
                        if pick != targets[i]:
                            ok = False
                            break
                    if ok:
                        return ("if", ("cmp", sym, exprs[e1], exprs[e2]), ("leaf", exprs[e1]), ("leaf", exprs[e2]))
                # Check atomic state boundary: a cmp b
                for cond, c_vals in atom_conds:
                    ok = True
                    for i in idxs:
                        pick = v1[i] if c_vals[i] else v2[i]
                        if pick != targets[i]:
                            ok = False
                            break
                    if ok:
                        return ("if", cond, ("leaf", exprs[e1]), ("leaf", exprs[e2]))

        # 2b. General recursive Boundary split: split idxs by an atomic condition that strictly
        #     separates at least one pure leaf branch, then recurse on the remaining side.
        for cond, c_vals in atom_conds:
            t_idxs = [i for i in idxs if c_vals[i]]
            f_idxs = [i for i in idxs if not c_vals[i]]
            if not t_idxs or not f_idxs:
                continue
            # Require one side to be cleanly explained by a single expression (MDL bias)
            t_leaf = next((ei for ei in top_es if all(expr_vals[ei][i] == targets[i] for i in t_idxs)), -1)
            f_leaf = next((ei for ei in top_es if all(expr_vals[ei][i] == targets[i] for i in f_idxs)), -1)
            if t_leaf != -1:
                r_else = _solve(f_idxs, depth - 1)
                if r_else is not None:
                    return ("if", cond, ("leaf", exprs[t_leaf]), r_else)
            if f_leaf != -1:
                r_then = _solve(t_idxs, depth - 1)
                if r_then is not None:
                    return ("if", cond, r_then, ("leaf", exprs[f_leaf]))

        return None

    return _solve(list(range(n)), max_depth)


# ---------------------------------------------------------------------------
# 3. Observational State-Discovery Core (Boundary + Persistence + Probing)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CausalProbe:
    mode: str        # "gauge" (f(p+w) - slope*w[0]), "abs" (f(p+w) - f(w)), or "rel" (f(p+w) - f(p))
    suffix: tuple[int, ...]
    slope: int = 0   # measured asymptotic slope for "gauge" probes


@dataclass
class StateMachineSolution:
    init_state: tuple[int, ...]
    rules: list[Rule]
    probes: list[CausalProbe]


def run_machine(sol: StateMachineSolution, seq: list[int]) -> int:
    s = sol.init_state
    for cur in seq:
        s = tuple(eval_rule(r, s, cur) for r in sol.rules)
    return s[0]


def emit_machine_py(fn_name: str, sol: StateMachineSolution) -> str:
    k = len(sol.init_state)
    lines = [f"def {fn_name}(seq):"]
    inits = ", ".join(f"s{i}" for i in range(k))
    vals = ", ".join(str(v) for v in sol.init_state)
    lines.append(f"    {inits} = {vals}")
    lines.append("    for cur in seq:")
    if k == 1:
        lines.append(f"        s0 = {fmt_rule(sol.rules[0])}")
    else:
        rhs = ", ".join(fmt_rule(r) for r in sol.rules)
        lines.append(f"        {inits} = {rhs}")
    lines.append("    return s0")
    return "\n".join(lines)


@dataclass
class CoreResult:
    solved: bool
    status: str  # "SOLVED", "NON_SCALAR_STATE", "UNSOLVED"
    n_states: int
    oracle_queries: int
    falsify_rounds: int
    ood_pass: int
    ood_tot: int
    elapsed_sec: float
    code: str
    discovered_probes: list[str]


def solve_observational(
    goal: Goal,
    ood_xs: list[list[int]],
    *,
    max_states: int = 3,
    max_falsify_rounds: int = 12,
    seed: int = 42,
) -> CoreResult:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    q_cache: dict[tuple[int, ...], int] = {}

    def f(x: list[int] | tuple[int, ...]) -> int:
        return query_goal_value(goal, list(x), q_cache)

    # 1. Discover domain representative values purely by sampling goal.sample_x (0 prior knowledge)
    sample_pool: list[int] = []
    for _ in range(12):
        sample_pool.extend(goal.sample_x(4, rng))
    lo_d, hi_d = min(sample_pool), max(sample_pool)
    ext_vals: list[int] = sorted({v for v in [lo_d, lo_d // 2, 0, 1, max(1, hi_d // 2), hi_d] if lo_d <= v <= hi_d})
    if len(ext_vals) < 3:
        ext_vals = sorted(set(sample_pool))[:5]
    # Large probe value (strictly larger than small prefix magnitudes, derived from domain)
    v_big = max(40, abs(hi_d) * 6)

    # Active prefixes: start with empty + len 1..3 controlled probes
    prefixes: list[tuple[int, ...]] = [()]
    prefix_set: set[tuple[int, ...]] = {()}

    def _add_prefix(p: tuple[int, ...]) -> None:
        if p not in prefix_set:
            prefix_set.add(p)
            prefixes.append(p)

    for v in ext_vals[:4]:
        _add_prefix((v,))
    for _ in range(18):
        ln = rng.choice([2, 3])
        seq = tuple(goal.sample_x(ln, rng))
        for k in range(1, len(seq) + 1):
            _add_prefix(seq[:k])

    probes: list[CausalProbe] = []

    def _eval_probe(p: tuple[int, ...], pr: CausalProbe) -> int:
        pw = p + pr.suffix
        if pr.mode == "gauge":
            return f(pw) - pr.slope * pr.suffix[0]
        if pr.mode == "abs":
            return f(pw) - f(pr.suffix)
        return f(pw) - f(p)

    def _state_vec(p: tuple[int, ...], cur_probes: list[CausalProbe]) -> tuple[int, ...]:
        vals = [f(p)]
        for pr in cur_probes:
            vals.append(_eval_probe(p, pr))
        return tuple(vals)

    def _is_gauge_invariant(pr: CausalProbe) -> tuple[bool, int]:
        """Check if probe measurement is invariant to doubling v_big on non-empty prefixes.
        Returns (is_invariant, empty_sentinel_dir) where empty_sentinel_dir is -1/0/+1."""
        if pr.mode != "gauge" or len(pr.suffix) != 1 or pr.suffix[0] != v_big:
            return (pr.suffix != (v_big,)), 0
        pr2 = CausalProbe("gauge", (2 * v_big,), pr.slope)
        non_empty = [p for p in prefixes if p][:6]
        for p in non_empty:
            if _eval_probe(p, pr) != _eval_probe(p, pr2):
                return False, 0
        e1 = _eval_probe((), pr)
        e2 = _eval_probe((), pr2)
        if e2 < e1:
            return True, -1
        if e2 > e1:
            return True, 1
        return True, 0

    def _find_contradiction(
        cur_probes: list[CausalProbe],
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, int] | None:
        """Check if S(p) uniquely determines S(p + [v]) across all observed (p, v).
        Returns (p1, p2, v_div, diverging_coord) or None."""
        trans_map: dict[tuple[tuple[int, ...], int], tuple[tuple[int, ...], tuple[int, ...]]] = {}
        for p in prefixes:
            sp = _state_vec(p, cur_probes)
            for v in ext_vals:
                sp_next = _state_vec(p + (v,), cur_probes)
                key = (sp, v)
                prev = trans_map.get(key)
                if prev is not None and prev[0] != sp_next:
                    div_coord = next(ci for ci in range(len(sp_next)) if prev[0][ci] != sp_next[ci])
                    return prev[1], p, v, div_coord
                if prev is None:
                    trans_map[key] = (sp_next, p)
        return None

    def _count_contradictions(cur_probes: list[CausalProbe]) -> int:
        trans_map: dict[tuple[tuple[int, ...], int], tuple[int, ...]] = {}
        bad = 0
        for p in prefixes:
            sp = _state_vec(p, cur_probes)
            for v in ext_vals:
                sp_next = _state_vec(p + (v,), cur_probes)
                key = (sp, v)
                prev = trans_map.get(key)
                if prev is not None and prev != sp_next:
                    bad += 1
                elif prev is None:
                    trans_map[key] = sp_next
        return bad

    falsify_rounds = 0
    sol: StateMachineSolution | None = None

    while falsify_rounds < max_falsify_rounds:
        # Phase A: Contradiction-Driven State Discovery (Recruit Causal Probes until S(p) is deterministic)
        while True:
            contra = _find_contradiction(probes)
            if contra is None:
                break
            if len(probes) + 1 >= max_states:
                # Diagnose non-scalar / unbounded hidden state!
                elapsed = time.perf_counter() - t0
                return CoreResult(
                    False,
                    "NON_SCALAR_STATE",
                    len(probes) + 1,
                    len(q_cache),
                    falsify_rounds,
                    0,
                    len(ood_xs),
                    elapsed,
                    "",
                    [f"{pr.mode}{pr.suffix}" for pr in probes],
                )
            p1, p2, v_div, div_coord = contra
            # Exact causal distinguishing suffix: (v_div,) if f diverged, else (v_div,) + probes[div_coord-1].suffix
            exact_suf = (v_div,) if div_coord == 0 else (v_div,) + probes[div_coord - 1].suffix

            # Measure asymptotic slope of (v_big,) on a non-empty prefix for gauge-invariant probing
            p_ref = next((p for p in prefixes if p), (ext_vals[0],))
            delta_big = f(p_ref + (2 * v_big,)) - f(p_ref + (v_big,))
            slope_big = delta_big // v_big if (delta_big % v_big == 0) else 0

            # Candidate distinguishing experiments derived from the contradiction & domain scale
            cand_probes: list[CausalProbe] = [
                CausalProbe("gauge", (v_big,), slope_big),
                CausalProbe("rel", (1,)),
                CausalProbe("abs", (1,)),
                CausalProbe("abs", exact_suf),
                CausalProbe("rel", exact_suf),
                CausalProbe("abs", (v_big,)),
                CausalProbe("rel", (v_big,)),
            ]
            # Keep only probes that actually separate p1 and p2 AND minimize remaining contradictions!
            best_pr: CausalProbe | None = None
            best_score: tuple[int, int, int, int] = (10**9, 10**9, 10**9, 10**9)
            for cpr in cand_probes:
                if cpr in probes:
                    continue
                s1 = _state_vec(p1, probes + [cpr])
                s2 = _state_vec(p2, probes + [cpr])
                if s1 == s2:
                    continue
                n_bad = _count_contradictions(probes + [cpr])
                is_inv, _ = _is_gauge_invariant(cpr)
                vals_h = [_eval_probe(p, cpr) for p in prefixes if p]
                max_mag = max((abs(v) for v in vals_h), default=0)
                # Priority: (1) fewest remaining contradictions, (2) gauge-invariant first,
                # (3) shorter suffix, (4) smaller intrinsic value magnitude (e.g. {0,1} flag beats {0,40})
                sc = (n_bad, 0 if is_inv else 1, len(cpr.suffix), max_mag)
                if sc < best_score:
                    best_score = sc
                    best_pr = cpr
            if best_pr is None:
                elapsed = time.perf_counter() - t0
                return CoreResult(
                    False, "UNSOLVED", len(probes) + 1, len(q_cache), falsify_rounds, 0, len(ood_xs), elapsed, "",
                    [f"{pr.mode}{pr.suffix}" for pr in probes],
                )
            probes.append(best_pr)

        # Phase B: Local 1-Step Transition Deduction (every state variable is now observable!)
        k_state = 1 + len(probes)
        raw_init = list(_state_vec((), probes))
        # Replace any asymptotic empty-prefix sentinel (scales with v_big) with +/-10**9 for OOD execution
        exec_init = list(raw_init)
        for pi, pr in enumerate(probes):
            is_inv, sent_dir = _is_gauge_invariant(pr)
            if is_inv and sent_dir != 0:
                exec_init[1 + pi] = sent_dir * (10**9)

        # Collect unique 1-step transitions (s(p), v) -> s(p + [v])
        obs_by_var: list[list[tuple[tuple[int, ...], int, int]]] = [[] for _ in range(k_state)]
        seen_tr: set[tuple[tuple[int, ...], int]] = set()
        for p in prefixes:
            sp = _state_vec(p, probes)
            for v in ext_vals:
                if (sp, v) in seen_tr:
                    continue
                seen_tr.add((sp, v))
                sp_next = _state_vec(p + (v,), probes)
                for ki in range(k_state):
                    obs_by_var[ki].append((sp, v, sp_next[ki]))

        rules: list[Rule] = []
        all_ok = True
        for ki in range(k_state):
            r_k = deduce_local_rule(obs_by_var[ki], k_state, max_depth=2)
            if r_k is None:
                all_ok = False
                break
            rules.append(r_k)

        if not all_ok:
            elapsed = time.perf_counter() - t0
            return CoreResult(
                False, "UNSOLVED", k_state, len(q_cache), falsify_rounds, 0, len(ood_xs), elapsed, "",
                [f"{pr.mode}{pr.suffix}" for pr in probes],
            )

        cand_sol = StateMachineSolution(tuple(exec_init), rules, list(probes))

        # Phase C: Scale-Escalating Falsification (L -> 2L -> 4L -> 8L up to len 48)
        counter_x: list[int] | None = None
        for d in range(4):
            scale = min(48, 3 * (2**d))
            for _ in range(14):
                x_test = goal.sample_x(scale, rng)
                if goal.tension(x_test, run_machine(cand_sol, x_test)) > 0.0:
                    counter_x = x_test
                    break
            if counter_x is not None:
                break

        if counter_x is None:
            sol = cand_sol
            break

        # Falsified! Add prefixes of counterexample and resume reasoning!
        falsify_rounds += 1
        # Add prefixes up to length 6 from the counterexample (plus the exact failing prefix!)
        for k in range(1, min(len(counter_x), 8) + 1):
            sub_p = tuple(counter_x[:k])
            _add_prefix(sub_p)
            if goal.tension(list(sub_p), run_machine(cand_sol, list(sub_p))) > 0.0:
                if counter_x[k - 1] not in ext_vals:
                    ext_vals.append(counter_x[k - 1])
                break

    elapsed = time.perf_counter() - t0
    if sol is None:
        return CoreResult(
            False, "UNSOLVED", 1 + len(probes), len(q_cache), falsify_rounds, 0, len(ood_xs), elapsed, "",
            [f"{pr.mode}{pr.suffix}" for pr in probes],
        )

    ood_ok = sum(1 for x in ood_xs if goal.tension(x, run_machine(sol, x)) == 0.0)
    return CoreResult(
        True,
        "SOLVED",
        len(sol.init_state),
        len(q_cache),
        falsify_rounds,
        ood_ok,
        len(ood_xs),
        elapsed,
        emit_machine_py(f"solve_{goal.name}", sol),
        [f"{pr.mode}{pr.suffix}" for pr in sol.probes],
    )


# ---------------------------------------------------------------------------
# 4. Real Algorithmic Benchmark Suite (pure_goal, 0 examples, 0 self-play)
# ---------------------------------------------------------------------------
def build_benchmarks() -> list[tuple[str, Goal, list[list[int]]]]:
    rng = random.Random(2026)

    def _kadane(a: list[int]) -> int:
        best = cur = 0
        for v in a:
            cur = max(0, cur + v)
            best = max(best, cur)
        return best

    def _rob(a: list[int]) -> int:
        p2 = p1 = 0
        for v in a:
            p2, p1 = p1, max(p1, p2 + v)
        return p1

    def _sum_after_neg(a: list[int]) -> int:
        seen = False
        tot = 0
        for v in a:
            if seen:
                tot += v
            elif v < 0:
                seen = True
        return tot

    def _lc121_stock(a: list[int]) -> int:
        if not a:
            return 0
        mn = a[0]
        best = 0
        for v in a:
            if v < mn:
                mn = v
            if v - mn > best:
                best = v - mn
        return best

    def _lc1911_alt(a: list[int]) -> int:
        even = odd = 0
        for v in a:
            even, odd = max(even, odd + v), max(odd, even - v)
        return even

    def _lc907_mins(a: list[int]) -> int:
        tot = 0
        for i in range(len(a)):
            mn = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                tot += mn
        return tot

    ood_pos = [[rng.randint(1, 30) for _ in range(rng.randint(10, 40))] for _ in range(25)]
    ood_mix = [[rng.randint(-20, 20) for _ in range(rng.randint(10, 40))] for _ in range(25)]

    return [
        ("sum_all", Goal("sum_all", lambda s, r: [r.randint(-8, 10) for _ in range(s)], lambda x, o: float(abs(o - sum(x)))), ood_mix),
        ("kadane_max_subarray", Goal("kadane", lambda s, r: [r.randint(-6, 8) for _ in range(s)], lambda x, o: float(abs(o - _kadane(x)))), ood_mix),
        ("house_robber", Goal("house_robber", lambda s, r: [r.randint(1, 10) for _ in range(s)], lambda x, o: float(abs(o - _rob(x)))), ood_pos),
        ("sum_after_negative", Goal("sum_after_neg", lambda s, r: [r.randint(-5, 8) for _ in range(s)], lambda x, o: float(abs(o - _sum_after_neg(x)))), ood_mix),
        ("LC 121 (Buy/Sell Stock)", Goal("lc121_stock", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc121_stock(x)))), ood_pos),
        ("LC 1911 (Max Alt Subseq)", Goal("lc1911_alt", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc1911_alt(x)))), [[4, 2, 5, 3], [5, 6, 7, 8], [6, 2, 1, 2, 4, 5]] + ood_pos),
        ("LC 907 (Subarray Mins)", Goal("lc907_mins", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc907_mins(x)))), [[3, 1, 2, 4], [11, 81, 94, 43, 3]] + ood_pos),
    ]


def main() -> None:
    print("=" * 108)
    print("ACTIVE OBSERVATIONAL STATE-DISCOVERY CORE — ZERO SELF-PLAY, ZERO NEURAL WEIGHTS, ZERO EXAMPLES")
    print("=" * 108)
    print(f"{'Task':<25} | {'Status':<16} | {'States':>6} | {'Queries':>7} | {'Falsify':>7} | {'OOD':>7} | {'Time':>7} | Probes")
    print("-" * 108)
    solved_n = 0
    tasks = build_benchmarks()
    codes: list[tuple[str, str]] = []
    for name, goal, ood_xs in tasks:
        res = solve_observational(goal, ood_xs, max_states=3, seed=42)
        if res.solved and res.ood_pass == res.ood_tot:
            solved_n += 1
        pr_str = ", ".join(res.discovered_probes) if res.discovered_probes else "-"
        print(
            f"{name:<25} | {res.status:<16} | {res.n_states:6d} | {res.oracle_queries:7d} | "
            f"{res.falsify_rounds:7d} | {res.ood_pass:2d}/{res.ood_tot:<4d} | {res.elapsed_sec:6.3f}s | {pr_str}",
            flush=True,
        )
        if res.solved:
            codes.append((name, res.code))
    print("=" * 108)
    print(f"TOTAL SOLVED (100% OOD): {solved_n}/{len(tasks)}")
    for name, code in codes:
        print(f"\n--- {name} ---")
        print(code)


if __name__ == "__main__":
    main()
