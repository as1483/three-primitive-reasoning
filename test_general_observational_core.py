"""General Observational State-Discovery & Decomposition Core — ZERO Self-Play, ZERO Templates.

STRICT FIRST-PRINCIPLES ARCHITECTURE (PURE PYTHON, ZERO NEURAL WEIGHTS, ZERO PRE-SOLVED EXAMPLES):
  1. Universal Causal Probing (Probing + Persistence):
     - Given ONLY a black-box Goal(sample_x, tension), actively probes small prefixes (len 0..3)
       and controlled extensions p -> p + [v].
     - Recruits hidden state variables ONLY on determinism contradictions S(p1)==S(p2) with
       S(p1+[v]) != S(p2+[v]), choosing from 3 universal measurement instruments:
         (a) Gauge-Invariant Additive Probes: abs_gauge / rel_gauge at +v_big and -v_big
             (automatically measures asymptotic slope and detects +/-INF empty-prefix sentinels)
         (b) Scale-Invariant Multiplicative Ratio Probes: f(p+[w]) // w when f(p+[2w]) == 2*f(p+[w])
         (c) Multi-Step Horizon-Distance Probes: min k >= 0 s.t. f(p + [u]*k) == target_val (else -1)
             plus exact Myhill-Nerode distinguishing suffix (v_div,) + probes[div_coord-1].suffix.
  2. Sequential & Differential 1-Step Transition Deduction (Boundary Splitting):
     - Deduces auxiliary states first, then makes their updated values (s_j') available to downstream
       states (e.g., s0' = s0 + (s1' + s2')), plus differential updates s_k' = s_k + delta(...).
     - Uses ONLY raw atomic expressions ({0, 1, cur, s_i}, +, -, *) and boundary splits (>, <, ==).
       ZERO max/min primitives.
  3. Recursive Structural Decomposition (Inductive Boundary):
     - When no fixed scalar state machine explains f(seq), tests inductive decomposition:
         * Additive Suffix Induction:  g(seq) = f(seq) - f(seq[1:])  =>  f(seq) = f([]) + sum_i g(seq[i:])
         * Additive Prefix Induction:  g(seq) = f(seq) - f(seq[:-1]) =>  f(seq) = f([]) + sum_i g(seq[:i+1])
       and recursively invokes the EXACT SAME observational core on g!
  4. Scale-Escalating Falsification (Boundary):
     - Verifies every candidate on unseen lengths L -> 2L -> 4L -> 8L up to len 48, feeding
       counterexamples back into the observation table.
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
#   ("mul", e1, e2)    e1 * e2
Expr = tuple[Any, ...]
Cond = tuple[str, str, Expr, Expr]
Rule = tuple[Any, ...]


def eval_expr(e: Expr, vals: tuple[int, ...], cur: int) -> int:
    k = e[0]
    if k == "const":
        return e[1]
    if k == "cur":
        return cur
    if k == "s":
        return vals[e[1]]
    if k == "add":
        return eval_expr(e[1], vals, cur) + eval_expr(e[2], vals, cur)
    if k == "sub":
        return eval_expr(e[1], vals, cur) - eval_expr(e[2], vals, cur)
    if k == "mul":
        return eval_expr(e[1], vals, cur) * eval_expr(e[2], vals, cur)
    raise ValueError(k)


def eval_cond(c: Cond, vals: tuple[int, ...], cur: int) -> bool:
    _, sym, e1, e2 = c
    v1 = eval_expr(e1, vals, cur)
    v2 = eval_expr(e2, vals, cur)
    if sym == ">":
        return v1 > v2
    if sym == "<":
        return v1 < v2
    return v1 == v2


def eval_rule(r: Rule, vals: tuple[int, ...], cur: int) -> int:
    if r[0] == "leaf":
        return eval_expr(r[1], vals, cur)
    if r[0] == "delta":
        # s_idx + eval_rule(sub_rule)
        return vals[r[1]] + eval_rule(r[2], vals, cur)
    _, cond, tr, er = r
    return eval_rule(tr, vals, cur) if eval_cond(cond, vals, cur) else eval_rule(er, vals, cur)


def fmt_expr(e: Expr, var_names: list[str]) -> str:
    k = e[0]
    if k == "const":
        return str(e[1])
    if k == "cur":
        return "cur"
    if k == "s":
        return var_names[e[1]]
    if k == "add":
        return f"({fmt_expr(e[1], var_names)} + {fmt_expr(e[2], var_names)})"
    if k == "sub":
        return f"({fmt_expr(e[1], var_names)} - {fmt_expr(e[2], var_names)})"
    return f"({fmt_expr(e[1], var_names)} * {fmt_expr(e[2], var_names)})"


def fmt_rule(r: Rule, var_names: list[str]) -> str:
    if r[0] == "leaf":
        return fmt_expr(r[1], var_names)
    if r[0] == "delta":
        return f"({var_names[r[1]]} + {fmt_rule(r[2], var_names)})"
    _, (_, sym, e1, e2), tr, er = r
    return f"({fmt_rule(tr, var_names)} if {fmt_expr(e1, var_names)} {sym} {fmt_expr(e2, var_names)} else {fmt_rule(er, var_names)})"


def build_atomic_exprs(n_vars: int, *, include_mul: bool = False) -> list[Expr]:
    """Flat, symmetric 1-step atomic expressions over {0, 1, cur, v_0..v_{N-1}}."""
    atoms: list[Expr] = [("const", 0), ("const", 1), ("cur",)] + [("s", i) for i in range(n_vars)]
    exprs: list[Expr] = list(atoms)
    var_atoms: list[Expr] = [("cur",)] + [("s", i) for i in range(n_vars)]
    for i, a in enumerate(var_atoms):
        for j, b in enumerate(var_atoms):
            if i <= j:
                exprs.append(("add", a, b))
            if i != j:
                exprs.append(("sub", a, b))
        exprs.append(("sub", ("const", 0), a))  # 0 - a
        exprs.append(("add", a, ("const", 1)))  # a + 1
        exprs.append(("sub", a, ("const", 1)))  # a - 1
    if include_mul:
        for i, a in enumerate(var_atoms):
            for j, b in enumerate(var_atoms):
                if i <= j:
                    exprs.append(("mul", a, b))
    return exprs


def deduce_local_rule(
    transitions: list[tuple[tuple[int, ...], int, int]],
    n_vars: int,
    *,
    max_depth: int = 2,
    include_mul: bool = False,
) -> Rule | None:
    """Deduce a 1-step rule F(vals, cur) -> target via Boundary splitting."""
    if not transitions:
        return ("leaf", ("const", 0))
    exprs = build_atomic_exprs(n_vars, include_mul=include_mul)
    n = len(transitions)
    expr_vals: list[list[int]] = [[eval_expr(e, vs, cur) for vs, cur, _ in transitions] for e in exprs]
    targets = [t for _, _, t in transitions]

    cmp_atoms: list[Expr] = [("const", 0), ("const", 1), ("cur",)] + [("s", i) for i in range(n_vars)]
    atom_conds: list[tuple[Cond, list[bool]]] = []
    for i, a in enumerate(cmp_atoms):
        for j, b in enumerate(cmp_atoms):
            if i == j:
                continue
            for sym in (">", "<", "=="):
                if sym == "==" and i > j:
                    continue
                c: Cond = ("cmp", sym, a, b)
                atom_conds.append((c, [eval_cond(c, vs, cur) for vs, cur, _ in transitions]))

    def _solve(idxs: list[int], depth: int) -> Rule | None:
        best_hits = -1
        for ei, vals in enumerate(expr_vals):
            hits = sum(1 for i in idxs if vals[i] == targets[i])
            if hits == len(idxs):
                return ("leaf", exprs[ei])
            if hits > best_hits:
                best_hits = hits

        if depth <= 0 or best_hits <= 0:
            return None

        cov_list: list[tuple[int, int]] = []
        for ei, vals in enumerate(expr_vals):
            h = sum(1 for i in idxs if vals[i] == targets[i])
            if h > 0:
                cov_list.append((h, ei))
        cov_list.sort(reverse=True)
        top_es = [ei for _, ei in cov_list[:12]]

        # 2a. Clean 2-branch split (branch-value > / < OR atomic state comparison)
        for pos1, e1 in enumerate(top_es):
            v1 = expr_vals[e1]
            for e2 in top_es[pos1 + 1 :]:
                v2 = expr_vals[e2]
                if not all(v1[i] == targets[i] or v2[i] == targets[i] for i in idxs):
                    continue
                for sym in (">", "<"):
                    ok = True
                    for i in idxs:
                        pick = v1[i] if ((v1[i] > v2[i]) if sym == ">" else (v1[i] < v2[i])) else v2[i]
                        if pick != targets[i]:
                            ok = False
                            break
                    if ok:
                        return ("if", ("cmp", sym, exprs[e1], exprs[e2]), ("leaf", exprs[e1]), ("leaf", exprs[e2]))
                for cond, c_vals in atom_conds:
                    ok = True
                    for i in idxs:
                        pick = v1[i] if c_vals[i] else v2[i]
                        if pick != targets[i]:
                            ok = False
                            break
                    if ok:
                        return ("if", cond, ("leaf", exprs[e1]), ("leaf", exprs[e2]))

        # 2b. Clean 3-way extremal split (e.g. max(e1, e2, e3) / min(e1, e2, e3) for LC 152)
        if depth >= 2:
            top3 = top_es[:8]
            for i1 in range(len(top3)):
                e1, v1 = top3[i1], expr_vals[top3[i1]]
                for i2 in range(i1 + 1, len(top3)):
                    e2, v2 = top3[i2], expr_vals[top3[i2]]
                    for i3 in range(i2 + 1, len(top3)):
                        e3, v3 = top3[i3], expr_vals[top3[i3]]
                        if not all(v1[i] == targets[i] or v2[i] == targets[i] or v3[i] == targets[i] for i in idxs):
                            continue
                        for sym in (">", "<"):
                            ok = True
                            for i in idxs:
                                m12 = v1[i] if ((v1[i] > v2[i]) if sym == ">" else (v1[i] < v2[i])) else v2[i]
                                m123 = m12 if ((m12 > v3[i]) if sym == ">" else (m12 < v3[i])) else v3[i]
                                if m123 != targets[i]:
                                    ok = False
                                    break
                            if ok:
                                # Pure nested if/else (zero max/min primitive!)
                                r12 = ("if", ("cmp", sym, exprs[e1], exprs[e2]), ("leaf", exprs[e1]), ("leaf", exprs[e2]))
                                # if e1 > e2: (e1 if e1 > e3 else e3) else: (e2 if e2 > e3 else e3)
                                r_then = ("if", ("cmp", sym, exprs[e1], exprs[e3]), ("leaf", exprs[e1]), ("leaf", exprs[e3]))
                                r_else = ("if", ("cmp", sym, exprs[e2], exprs[e3]), ("leaf", exprs[e2]), ("leaf", exprs[e3]))
                                return ("if", ("cmp", sym, exprs[e1], exprs[e2]), r_then, r_else)

        # 2c. General recursive atomic Boundary split
        for cond, c_vals in atom_conds:
            t_idxs = [i for i in idxs if c_vals[i]]
            f_idxs = [i for i in idxs if not c_vals[i]]
            if not t_idxs or not f_idxs:
                continue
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
# 3. Causal Probes & State Machine Execution / Codegen
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CausalProbe:
    # mode:
    #   "abs_gauge": f(p + [w]) - slope * w
    #   "rel_gauge": f(p + [w]) - f(p) - slope * w
    #   "ratio":     f(p + [w]) // w
    #   "horizon":   min k in 0..8 s.t. f(p + [u]*k) == target (else -1)
    #   "abs":       f(p + suffix) - f(suffix)
    #   "rel":       f(p + suffix) - f(p)
    mode: str
    suffix: tuple[int, ...]
    param: int = 0  # slope for gauge, target_val for horizon


@dataclass
class StateMachineSolution:
    init_state: tuple[int, ...]
    # Execution order: list of (state_idx, rule, use_next_mask)
    # where rule's variable vector is (old_s[0..K-1], new_s[already_computed...])
    steps: list[tuple[int, Rule, tuple[int, ...]]]
    probes: list[CausalProbe]
    decomp_mode: str = "direct"  # "direct", "suffix_sum", "prefix_sum"
    empty_val: int = 0


def run_single_pass(sol: StateMachineSolution, seq: list[int]) -> int:
    k = len(sol.init_state)
    s = list(sol.init_state)
    for cur in seq:
        s_new = list(s)
        for st_idx, rule, extra_next_idxs in sol.steps:
            env = tuple(s) + tuple(s_new[j] for j in extra_next_idxs)
            s_new[st_idx] = eval_rule(rule, env, cur)
        s = s_new
    return s[0]


def run_solution(sol: StateMachineSolution, seq: list[int]) -> int:
    if sol.decomp_mode == "direct":
        return run_single_pass(sol, seq)
    if sol.decomp_mode == "suffix_sum":
        tot = sol.empty_val
        for i in range(len(seq)):
            tot += run_single_pass(sol, seq[i:])
        return tot
    if sol.decomp_mode == "prefix_sum":
        tot = sol.empty_val
        for i in range(1, len(seq) + 1):
            tot += run_single_pass(sol, seq[:i])
        return tot
    raise ValueError(sol.decomp_mode)


def emit_solution_py(fn_name: str, sol: StateMachineSolution) -> str:
    k = len(sol.init_state)
    inits = ", ".join(f"s{i}" for i in range(k))
    vals = ", ".join(str(v) for v in sol.init_state)

    def _emit_loop(indent: str, seq_var: str) -> list[str]:
        ls = [f"{indent}{inits} = {vals}", f"{indent}for cur in {seq_var}:"]
        # Check if all steps depend only on old s (pure simultaneous)
        if all(len(ex) == 0 for _, _, ex in sol.steps):
            ordered = {idx: rule for idx, rule, _ in sol.steps}
            vnames = [f"s{i}" for i in range(k)]
            if k == 1:
                ls.append(f"{indent}    s0 = {fmt_rule(ordered[0], vnames)}")
            else:
                rhs = ", ".join(fmt_rule(ordered[i], vnames) for i in range(k))
                ls.append(f"{indent}    {inits} = {rhs}")
        else:
            for st_idx, rule, extra_next_idxs in sol.steps:
                vnames = [f"s{i}" for i in range(k)] + [f"ns{j}" for j in extra_next_idxs]
                ls.append(f"{indent}    ns{st_idx} = {fmt_rule(rule, vnames)}")
            ls.append(f"{indent}    {inits} = " + ", ".join(f"ns{i}" for i in range(k)))
        return ls

    lines = [f"def {fn_name}(seq):"]
    if sol.decomp_mode == "direct":
        lines.extend(_emit_loop("    ", "seq"))
        lines.append("    return s0")
    elif sol.decomp_mode == "suffix_sum":
        lines.append(f"    total = {sol.empty_val}")
        lines.append("    for i in range(len(seq)):")
        lines.extend(_emit_loop("        ", "seq[i:]"))
        lines.append("        total += s0")
        lines.append("    return total")
    else:
        lines.append(f"    total = {sol.empty_val}")
        lines.append("    for i in range(1, len(seq) + 1):")
        lines.extend(_emit_loop("        ", "seq[:i]"))
        lines.append("        total += s0")
        lines.append("    return total")
    return "\n".join(lines)


@dataclass
class CoreResult:
    solved: bool
    status: str  # "SOLVED", "DECOMPOSED_SOLVED", "UNSOLVED"
    decomp: str
    n_states: int
    oracle_queries: int
    falsify_rounds: int
    ood_pass: int
    ood_tot: int
    elapsed_sec: float
    code: str
    discovered_probes: list[str]


# ---------------------------------------------------------------------------
# 4. General Observational State-Discovery Core
# ---------------------------------------------------------------------------
def _solve_scalar_core(
    goal: Goal,
    *,
    max_states: int = 3,
    max_falsify_rounds: int = 10,
    seed: int = 42,
    q_cache: dict[tuple[int, ...], int] | None = None,
    verify_goal: Goal | None = None,
    decomp_mode: str = "direct",
    empty_val: int = 0,
) -> tuple[StateMachineSolution | None, int, int, list[str]]:
    rng = random.Random(seed)
    if q_cache is None:
        q_cache = {}

    def f(x: list[int] | tuple[int, ...]) -> int:
        return query_goal_value(goal, list(x), q_cache)

    # 1. Discover domain representative values purely from goal.sample_x
    sample_pool: list[int] = []
    for _ in range(14):
        sample_pool.extend(goal.sample_x(4, rng))
    lo_d, hi_d = min(sample_pool), max(sample_pool)
    uniq_d = sorted(set(sample_pool))
    if len(uniq_d) <= 4:
        ext_vals = list(uniq_d)
    else:
        ext_vals = sorted({v for v in [lo_d, lo_d // 2, 0, 1, max(1, hi_d // 2), hi_d] if lo_d <= v <= hi_d})
        if len(ext_vals) < 3:
            ext_vals = uniq_d[:5]
    v_big = max(40, max(abs(lo_d), abs(hi_d)) * 6)

    # Active prefixes: empty + controlled len 1..3 probes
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
        if pr.mode == "abs_gauge":
            return f(p + pr.suffix) - pr.param * pr.suffix[0]
        if pr.mode == "rel_gauge":
            return f(p + pr.suffix) - f(p) - pr.param * pr.suffix[0]
        if pr.mode == "sens":
            w = pr.suffix[0]
            return (f(p + (2 * w,)) - f(p + (w,))) // w
        if pr.mode == "horizon_eq":
            u = pr.suffix[0]
            tgt = pr.param
            for k in range(9):
                if f(p + (u,) * k) == tgt:
                    return k
            return -1
        if pr.mode == "horizon_chg":
            u = pr.suffix[0]
            base = f(p)
            for k in range(1, 9):
                if f(p + (u,) * k) != base:
                    return k
            return -1
        if pr.mode == "abs":
            return f(p + pr.suffix) - f(pr.suffix)
        return f(p + pr.suffix) - f(p)

    def _state_vec(p: tuple[int, ...], cur_probes: list[CausalProbe]) -> tuple[int, ...]:
        return tuple([f(p)] + [_eval_probe(p, pr) for pr in cur_probes])

    def _check_invariance(pr: CausalProbe) -> tuple[bool, int]:
        """Verify measurement invariance when doubling probe scale (v_big -> 2*v_big).
        Returns (is_invariant, empty_sentinel_dir in {-1, 0, +1})."""
        if pr.mode in ("abs_gauge", "rel_gauge") and len(pr.suffix) == 1 and abs(pr.suffix[0]) == v_big:
            w = pr.suffix[0]
            pr2 = CausalProbe(pr.mode, (2 * w,), pr.param)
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
        if pr.mode == "sens" and len(pr.suffix) == 1 and abs(pr.suffix[0]) == v_big:
            w = pr.suffix[0]
            non_empty = [p for p in prefixes if p][:6]
            vals: set[int] = set()
            for p in non_empty:
                d1 = f(p + (2 * w,)) - f(p + (w,))
                d2 = f(p + (4 * w,)) - f(p + (2 * w,))
                if d1 % w != 0 or d2 % (2 * w) != 0 or (d1 // w) != (d2 // (2 * w)):
                    return False, 0
                vals.add(d1 // w)
            return len(vals) > 1, 0
        if pr.mode in ("horizon_eq", "horizon_chg"):
            return True, 0
        return (len(pr.suffix) == 0 or abs(pr.suffix[0]) != v_big), 0

    def _find_contradiction(
        cur_probes: list[CausalProbe],
    ) -> tuple[tuple[int, ...], tuple[int, ...], int, int] | None:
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

    def _generate_candidate_probes(
        p1: tuple[int, ...], p2: tuple[int, ...], v_div: int, div_coord: int
    ) -> list[CausalProbe]:
        exact_suf = (v_div,) if div_coord == 0 else (v_div,) + probes[div_coord - 1].suffix
        p_ref = next((p for p in prefixes if p), (ext_vals[0],))
        cands: list[CausalProbe] = []

        # Law 1 (Offset) & Law 2 (Sensitivity ∂f/∂w) at +v_big and -v_big
        for w in (v_big, -v_big):
            d_abs = f(p_ref + (2 * w,)) - f(p_ref + (w,))
            slope = d_abs // w if (d_abs % w == 0) else 0
            cands.append(CausalProbe("abs_gauge", (w,), slope))
            cands.append(CausalProbe("rel_gauge", (w,), slope))
            cands.append(CausalProbe("sens", (w,), 0))

        # Law 3 (Boundary Distance): steps to change f(p) or reach discrete target
        for u in sorted({lo_d, hi_d}):
            cands.append(CausalProbe("horizon_chg", (u,), 0))
        out_vals = sorted({f(p) for p in prefixes})
        if len(out_vals) <= 3:
            for tgt in out_vals:
                if tgt == 0 and len(out_vals) > 1:
                    continue
                for u in sorted({lo_d, hi_d}):
                    cands.append(CausalProbe("horizon_eq", (u,), tgt))

        # Exact Myhill-Nerode distinguishing suffix & unit difference fallback
        cands.extend([
            CausalProbe("rel", (1,)),
            CausalProbe("abs", (1,)),
            CausalProbe("abs", exact_suf),
            CausalProbe("rel", exact_suf),
        ])
        return cands

    falsify_rounds = 0
    while falsify_rounds < max_falsify_rounds:
        # Phase A: Contradiction-Driven State Discovery
        while True:
            contra = _find_contradiction(probes)
            if contra is None:
                break
            if len(probes) + 1 >= max_states:
                return None, len(q_cache), falsify_rounds, [f"{pr.mode}{pr.suffix}" for pr in probes]
            p1, p2, v_div, div_coord = contra
            cands = _generate_candidate_probes(p1, p2, v_div, div_coord)

            best_pr: CausalProbe | None = None
            best_score: tuple[int, int, int, int, int] = (10**9, 10**9, 10**9, 10**9, 10**9)
            for cpr in cands:
                if cpr in probes:
                    continue
                s1 = _state_vec(p1, probes + [cpr])
                s2 = _state_vec(p2, probes + [cpr])
                if s1 == s2:
                    continue
                n_bad = _count_contradictions(probes + [cpr])
                is_inv, _ = _check_invariance(cpr)
                vals_h = [_eval_probe(p, cpr) for p in prefixes if p]
                max_mag = max((abs(v) for v in vals_h), default=0)
                mode_rank = {
                    "abs_gauge": 0,
                    "rel_gauge": 0,
                    "sens": 1,
                    "horizon_eq": 2,
                    "horizon_chg": 2,
                    "rel": 3,
                    "abs": 4,
                }.get(cpr.mode, 5)
                sc = (n_bad, 0 if is_inv else 1, mode_rank, len(cpr.suffix), max_mag)
                if sc < best_score:
                    best_score = sc
                    best_pr = cpr
            if best_pr is None:
                return None, len(q_cache), falsify_rounds, [f"{pr.mode}{pr.suffix}" for pr in probes]
            probes.append(best_pr)

        # Phase B: Sequential & Differential 1-Step Transition Deduction
        k_state = 1 + len(probes)
        raw_init = list(_state_vec((), probes))
        exec_init = list(raw_init)
        has_sens = any(pr.mode == "sens" for pr in probes)
        for pi, pr in enumerate(probes):
            is_inv, sent_dir = _check_invariance(pr)
            if is_inv and sent_dir != 0:
                exec_init[1 + pi] = sent_dir * (10**9)

        # Collect unique 1-step transitions (s_prev, cur, s_next)
        transitions_all: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
        seen_tr: set[tuple[tuple[int, ...], int]] = set()
        for p in prefixes:
            sp = _state_vec(p, probes)
            for v in ext_vals:
                if (sp, v) in seen_tr:
                    continue
                seen_tr.add((sp, v))
                sp_next = _state_vec(p + (v,), probes)
                transitions_all.append((sp, v, sp_next))

        def _deduce_all(include_mul: bool, max_d: int = 2) -> list[tuple[int, Rule, tuple[int, ...]]] | None:
            # First try pure simultaneous deduction
            sim_steps: list[tuple[int, Rule, tuple[int, ...]]] = []
            sim_ok = True
            for ki in range(k_state):
                obs_k = [(sp, cur, spn[ki]) for sp, cur, spn in transitions_all]
                rk = deduce_local_rule(obs_k, k_state, max_depth=max_d, include_mul=include_mul)
                if rk is None:
                    obs_d = [(sp, cur, spn[ki] - sp[ki]) for sp, cur, spn in transitions_all]
                    rd = deduce_local_rule(obs_d, k_state, max_depth=max_d, include_mul=include_mul)
                    if rd is not None:
                        rk = ("delta", ki, rd)
                if rk is None:
                    sim_ok = False
                    break
                sim_steps.append((ki, rk, ()))
            if sim_ok:
                return sim_steps

            # Second: sequential topological deduction
            solved_order: list[int] = []
            steps_seq: list[tuple[int, Rule, tuple[int, ...]]] = []
            remaining = list(range(1, k_state)) + [0]
            while remaining:
                progressed = False
                for ki in list(remaining):
                    extra_idxs = tuple(solved_order)
                    n_v = k_state + len(extra_idxs)
                    obs_k = [
                        (sp + tuple(spn[j] for j in extra_idxs), cur, spn[ki])
                        for sp, cur, spn in transitions_all
                    ]
                    rk = deduce_local_rule(obs_k, n_v, max_depth=max_d, include_mul=include_mul)
                    if rk is None:
                        obs_d = [
                            (sp + tuple(spn[j] for j in extra_idxs), cur, spn[ki] - sp[ki])
                            for sp, cur, spn in transitions_all
                        ]
                        rd = deduce_local_rule(obs_d, n_v, max_depth=max_d, include_mul=include_mul)
                        if rd is not None:
                            rk = ("delta", ki, rd)
                    if rk is not None:
                        steps_seq.append((ki, rk, extra_idxs))
                        solved_order.append(ki)
                        remaining.remove(ki)
                        progressed = True
                        break
                if not progressed:
                    return None
            return steps_seq

        steps = _deduce_all(include_mul=has_sens, max_d=2)
        if steps is None:
            steps = _deduce_all(include_mul=has_sens, max_d=3)
        if steps is None and not has_sens:
            steps = _deduce_all(include_mul=True, max_d=2)

        if steps is None:
            # Phase B Deduction Contradiction: recruit next unused scale-invariant probe
            if len(probes) + 1 < max_states:
                existing_cols = {
                    tuple(_state_vec(p, probes)[ci] for p in prefixes)
                    for ci in range(k_state)
                }
                cands = _generate_candidate_probes((), (), ext_vals[0], 0)
                best_extra: CausalProbe | None = None
                best_ex_sc: tuple[int, int, int, int] = (10**9, 10**9, 10**9, 10**9)
                existing_sufs = {pr.suffix for pr in probes}
                for cpr in cands:
                    if cpr in probes or cpr.suffix in existing_sufs or cpr.mode not in ("abs_gauge", "rel_gauge", "sens", "horizon_eq", "horizon_chg"):
                        continue
                    is_inv, _ = _check_invariance(cpr)
                    if not is_inv:
                        continue
                    col = tuple(_eval_probe(p, cpr) for p in prefixes)
                    if col in existing_cols or len(set(col)) <= 1:
                        continue
                    n_bad = _count_contradictions(probes + [cpr])
                    m_rank = {"abs_gauge": 0, "rel_gauge": 0, "sens": 1, "horizon_eq": 2, "horizon_chg": 2}[cpr.mode]
                    ne_mag = max((abs(v) for p, v in zip(prefixes, col) if p), default=0)
                    sc_ex = (n_bad, m_rank, len(cpr.suffix), ne_mag)
                    if sc_ex < best_ex_sc:
                        best_ex_sc = sc_ex
                        best_extra = cpr
                if best_extra is not None:
                    probes.append(best_extra)
                    continue
            return None, len(q_cache), falsify_rounds, [f"{pr.mode}{pr.suffix}" for pr in probes]

        cand_sol = StateMachineSolution(tuple(exec_init), steps, list(probes), decomp_mode, empty_val)

        # Phase C: Scale-Escalating Falsification (L -> 2L -> 4L -> 8L up to len 48)
        v_goal = verify_goal if verify_goal is not None else goal
        counter_x: list[int] | None = None
        for d in range(4):
            scale = min(48, 3 * (2**d))
            n_trials = 12 if decomp_mode == "direct" else 8
            for _ in range(n_trials):
                x_test = v_goal.sample_x(scale, rng)
                if v_goal.tension(x_test, run_solution(cand_sol, x_test)) > 0.0:
                    counter_x = x_test
                    break
            if counter_x is not None:
                break

        if counter_x is None:
            return cand_sol, len(q_cache), falsify_rounds, [f"{pr.mode}{pr.suffix}" for pr in probes]

        # Falsified! Add prefixes of the failing sub-input to the observation table and resume!
        falsify_rounds += 1
        sub_target = counter_x
        if decomp_mode == "suffix_sum":
            # Find the first suffix where single-pass g disagrees with goal
            for i in range(len(counter_x)):
                suf = counter_x[i:]
                if goal.tension(suf, run_single_pass(cand_sol, suf)) > 0.0:
                    sub_target = suf
                    break
        elif decomp_mode == "prefix_sum":
            for i in range(1, len(counter_x) + 1):
                pref = counter_x[:i]
                if goal.tension(pref, run_single_pass(cand_sol, pref)) > 0.0:
                    sub_target = pref
                    break

        for k in range(1, min(len(sub_target), 8) + 1):
            sub_p = tuple(sub_target[:k])
            _add_prefix(sub_p)
            if goal.tension(list(sub_p), run_single_pass(cand_sol, list(sub_p))) > 0.0:
                if sub_target[k - 1] not in ext_vals:
                    ext_vals.append(sub_target[k - 1])
                break

    return None, len(q_cache), falsify_rounds, [f"{pr.mode}{pr.suffix}" for pr in probes]


def solve_general(
    goal: Goal,
    ood_xs: list[list[int]],
    *,
    max_states: int = 3,
    seed: int = 42,
) -> CoreResult:
    """Unified General Observational Core: Direct 1-pass discovery -> Recursive Inductive Decomposition."""
    t0 = time.perf_counter()
    parent_cache: dict[tuple[int, ...], int] = {}

    def f_parent(x: list[int]) -> int:
        return query_goal_value(goal, x, parent_cache)

    # 1. Try direct 1-pass observational state discovery
    sol, _, f_rounds, pr_strs = _solve_scalar_core(
        goal, max_states=max_states, seed=seed, q_cache=parent_cache, decomp_mode="direct"
    )
    if sol is not None:
        ood_ok = sum(1 for x in ood_xs if goal.tension(x, run_solution(sol, x)) == 0.0)
        return CoreResult(
            True, "SOLVED", "direct", len(sol.init_state), len(parent_cache), f_rounds,
            ood_ok, len(ood_xs), time.perf_counter() - t0, emit_solution_py(f"solve_{goal.name}", sol), pr_strs,
        )

    # 2. Recursive Inductive Decomposition (when direct scalar state fails!)
    empty_val = f_parent([])
    for decomp_mode in ("suffix_sum", "prefix_sum"):
        def _make_child_goal(mode: str) -> Goal:
            def _child_val(x: list[int]) -> int:
                if not x:
                    return 0
                if mode == "suffix_sum":
                    return f_parent(x) - f_parent(x[1:])
                return f_parent(x) - f_parent(x[:-1])

            return Goal(
                name=f"{goal.name}_{mode}",
                sample_x=goal.sample_x,
                tension=lambda x, out, _cv=_child_val: float(abs(out - _cv(x))),
            )

        child_goal = _make_child_goal(decomp_mode)
        sol_d, _, f_rounds_d, pr_strs_d = _solve_scalar_core(
            child_goal,
            max_states=max_states,
            seed=seed,
            verify_goal=goal,
            decomp_mode=decomp_mode,
            empty_val=empty_val,
        )
        if sol_d is not None:
            ood_ok = sum(1 for x in ood_xs if goal.tension(x, run_solution(sol_d, x)) == 0.0)
            return CoreResult(
                True, "DECOMPOSED", decomp_mode, len(sol_d.init_state), len(parent_cache), f_rounds_d,
                ood_ok, len(ood_xs), time.perf_counter() - t0, emit_solution_py(f"solve_{goal.name}", sol_d), pr_strs_d,
            )

    return CoreResult(
        False, "UNSOLVED", "none", max_states, len(parent_cache), f_rounds,
        0, len(ood_xs), time.perf_counter() - t0, "", pr_strs,
    )


# ---------------------------------------------------------------------------
# 5. 10-Task General Algorithmic Benchmark (pure_goal, 0 examples, 0 self-play)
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

    def _brackets(a: list[int]) -> int:
        d = 0
        for v in a:
            d += v
            if d < 0:
                return 0
        return 1 if d == 0 else 0

    def _lc152_prod(a: list[int]) -> int:
        if not a:
            return 0
        mx = mn = best = a[0]
        for v in a[1:]:
            c1, c2 = mx * v, mn * v
            mx = max(v, c1, c2)
            mn = min(v, c1, c2)
            if mx > best:
                best = mx
        return best

    def _lc907_mins(a: list[int]) -> int:
        tot = 0
        for i in range(len(a)):
            mn = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                tot += mn
        return tot

    def _lc2104_ranges(a: list[int]) -> int:
        tot = 0
        for i in range(len(a)):
            mn = mx = a[i]
            for j in range(i, len(a)):
                if a[j] < mn:
                    mn = a[j]
                if a[j] > mx:
                    mx = a[j]
                tot += mx - mn
        return tot

    def _max_pos_after_neg(a: list[int]) -> int:
        seen = False
        st = best = 0
        for v in a:
            if seen:
                if v > 0:
                    st += 1
                    if st > best:
                        best = st
                else:
                    st = 0
            elif v < 0:
                seen = True
        return best

    ood_pos = [[rng.randint(1, 30) for _ in range(rng.randint(10, 35))] for _ in range(25)]
    ood_mix = [[rng.randint(-20, 20) for _ in range(rng.randint(10, 35))] for _ in range(25)]
    ood_prod = [[rng.choice([-3, -2, -1, 1, 2, 3]) for _ in range(rng.randint(6, 14))] for _ in range(25)]
    # Generate balanced + unbalanced OOD bracket sequences up to len 40
    ood_brk: list[list[int]] = [[-1, 1], [1, -1, -1, 1], [1, 1, -1, -1]]
    for _ in range(22):
        n = rng.randint(4, 20) * 2
        if rng.random() < 0.5:
            # Generate valid balanced sequence
            seq: list[int] = []
            d = 0
            for rem in range(n, 0, -1):
                if d == 0:
                    seq.append(1)
                    d += 1
                elif d == rem:
                    seq.append(-1)
                    d -= 1
                elif rng.random() < 0.5:
                    seq.append(1)
                    d += 1
                else:
                    seq.append(-1)
                    d -= 1
            ood_brk.append(seq)
        else:
            ood_brk.append([rng.choice([-1, 1]) for _ in range(n)])

    def _lc485_consec(a: list[int]) -> int:
        best = st = 0
        for v in a:
            if v > 0:
                st += 1
                if st > best:
                    best = st
            else:
                st = 0
        return best

    def _lc122_stock2(a: list[int]) -> int:
        if not a:
            return 0
        prof = 0
        for i in range(1, len(a)):
            if a[i] > a[i - 1]:
                prof += a[i] - a[i - 1]
        return prof

    def _lc309_cooldown(a: list[int]) -> int:
        if not a:
            return 0
        held, sold, rest = -10**9, 0, 0
        for v in a:
            held, sold, rest = max(held, rest - v), held + v, max(rest, sold)
        return max(sold, rest)

    return [
        ("sum_all", Goal("sum_all", lambda s, r: [r.randint(-8, 10) for _ in range(s)], lambda x, o: float(abs(o - sum(x)))), ood_mix),
        ("kadane_max_subarray", Goal("kadane", lambda s, r: [r.randint(-6, 8) for _ in range(s)], lambda x, o: float(abs(o - _kadane(x)))), ood_mix),
        ("house_robber", Goal("house_robber", lambda s, r: [r.randint(1, 10) for _ in range(s)], lambda x, o: float(abs(o - _rob(x)))), ood_pos),
        ("sum_after_negative", Goal("sum_after_neg", lambda s, r: [r.randint(-5, 8) for _ in range(s)], lambda x, o: float(abs(o - _sum_after_neg(x)))), ood_mix),
        ("LC 121 (Buy/Sell Stock)", Goal("lc121_stock", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc121_stock(x)))), ood_pos),
        ("LC 122 (Stock II, Unseen)", Goal("lc122_stock2", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc122_stock2(x)))), [[7, 1, 5, 3, 6, 4], [1, 2, 3, 4, 5], [7, 6, 4, 3, 1]] + ood_pos),
        ("LC 309 (Cooldown, Unseen)", Goal("lc309_cool", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc309_cooldown(x)))), [[1, 2, 3, 0, 2], [1]] + ood_pos),
        ("LC 1911 (Max Alt Subseq)", Goal("lc1911_alt", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc1911_alt(x)))), [[4, 2, 5, 3], [5, 6, 7, 8], [6, 2, 1, 2, 4, 5]] + ood_pos),
        ("balanced_brackets", Goal("brackets", lambda s, r: [r.choice([-1, 1]) for _ in range(s)], lambda x, o: float(abs(o - _brackets(x)))), ood_brk),
        ("LC 485 (Max Consec Pos)", Goal("lc485_consec", lambda s, r: [r.randint(-3, 5) for _ in range(s)], lambda x, o: float(abs(o - _lc485_consec(x)))), ood_mix),
        ("max_pos_after_neg (3-st)", Goal("max_pos_after_neg", lambda s, r: [r.randint(-4, 5) for _ in range(s)], lambda x, o: float(abs(o - _max_pos_after_neg(x)))), ood_mix),
        ("LC 152 (Max Prod Subarr)", Goal("lc152_prod", lambda s, r: [r.choice([-3, -2, -1, 1, 2, 3]) for _ in range(s)], lambda x, o: float(abs(o - _lc152_prod(x)))), [[2, 3, -2, 4], [-2, 0, -1]] + ood_prod),
        ("LC 907 (Subarray Mins)", Goal("lc907_mins", lambda s, r: [r.randint(1, 12) for _ in range(s)], lambda x, o: float(abs(o - _lc907_mins(x)))), [[3, 1, 2, 4], [11, 81, 94, 43, 3]] + ood_pos),
        ("LC 2104 (Subarray Ranges)", Goal("lc2104_ranges", lambda s, r: [r.randint(-6, 8) for _ in range(s)], lambda x, o: float(abs(o - _lc2104_ranges(x)))), [[1, 2, 3], [1, 3, 3], [4, -2, -3, 4, 1]] + ood_mix),
    ]


def main() -> None:
    print("=" * 120)
    print("GENERAL OBSERVATIONAL & DECOMPOSITION CORE — ZERO SELF-PLAY, ZERO NEURAL WEIGHTS, ZERO EXAMPLES")
    print("=" * 120)
    print(f"{'Task':<26} | {'Status':<10} | {'Decomp':<10} | {'St':>2} | {'Queries':>7} | {'Fals':>4} | {'OOD':>7} | {'Time':>7} | Probes")
    print("-" * 120)
    solved_n = 0
    tasks = build_benchmarks()
    codes: list[tuple[str, str]] = []
    for name, goal, ood_xs in tasks:
        res = solve_general(goal, ood_xs, max_states=3, seed=42)
        if res.solved and res.ood_pass == res.ood_tot:
            solved_n += 1
        pr_str = ", ".join(res.discovered_probes) if res.discovered_probes else "-"
        print(
            f"{name:<26} | {res.status:<10} | {res.decomp:<10} | {res.n_states:2d} | {res.oracle_queries:7d} | "
            f"{res.falsify_rounds:4d} | {res.ood_pass:2d}/{res.ood_tot:<4d} | {res.elapsed_sec:6.3f}s | {pr_str}",
            flush=True,
        )
        if res.solved:
            codes.append((name, res.code))
    print("=" * 120)
    print(f"TOTAL SOLVED (100% OOD): {solved_n}/{len(tasks)}")
    for name, code in codes:
        print(f"\n--- {name} ---")
        print(code)


if __name__ == "__main__":
    main()
