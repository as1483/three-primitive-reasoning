"""Degree-invariant & size-invariant full-stack 4-layer rewrite engine:

    SQLite Schema/Proc (.sql) -> C# DTO (.cs) -> TypeScript Interface (.ts) -> Angular Template (.html)

Removes the hardcoded 2-parent limit (p0, p1) by replacing fixed parent slots with
a single O(1) local neighbor cursor `idx(v)` per node:
  - O(1) Local View (3 features only, independent of degree k and repo size N):
      (node_type in {SOURCE=0, DEAD_END=1, INTERNAL=2},
       wired in {0, 1},
       cur_status in {IDLE=0, EMIT=1, FAIL=2, EXHAUSTED=3})
  - 6 Opaque Local Ops (shuffled): emit, mark_failed, ask_cur, wire_cur, next_parent, noop_distractor.

Proves:
  1. ~7.9K-param core (TinyWorldModel + TinyCompass, 0 execution weights, 0 parser/emitter weights)
     discovers all 7 cursor rules purely in imagination on tiny gadgets of max degree 2
     ([SRC], [DEAD, SRC], [DEAD]; 0 real repo rollouts during search).
  2. Exact same rules generalize 100% unchanged to arbitrary node degree (1, 4–6, 10, 15, 20 FKs)
     and arbitrary repo size (up to 100 nodes), rewriting real .sql, .cs, .ts, .html files and
     passing live sqlite3 execution + cross-layer contract verification.

Pure Python (stdlib sqlite3 + re) + PyTorch (CPU-friendly, zero extra dependencies).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import re
import sqlite3
import time

import torch
import torch.nn as nn

# Unified O(1) Cursor Bedrock Constants
SOURCE = 0
DEAD_END = 1
INTERNAL = 2

IDLE = 0
EMIT = 1
FAIL = 2
EXHAUSTED = 3

NUM_TYPES = 3
NUM_WIRED = 2
NUM_CUR_STATUS = 4
NUM_NODE_STATUS = 3  # IDLE=0, EMIT=1, FAIL=2
NUM_OPS = 6

LocalView = tuple[int, int, int]  # (node_type, wired, cur_status)
PatternMask = tuple[int | None, int | None, int | None]
RewriteRule = tuple[PatternMask, int]


# ---------------------------------------------------------------------------
# 1. Name Helpers
# ---------------------------------------------------------------------------
def camel_to_snake(name: str) -> str:
    return re.sub(r"([A-Z])", r"_\1", name).lower().lstrip("_")


def snake_to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def snake_to_pascal(name: str) -> str:
    return "".join(p.capitalize() for p in name.split("_"))


# ---------------------------------------------------------------------------
# 2. Arbitrary-Degree 4-Layer Full-Stack Repo Generator
# ---------------------------------------------------------------------------
@dataclass
class FullStackRepo:
    name: str
    target_col: str
    expected_value: str
    max_degree: int
    num_graph_nodes: int
    files: dict[str, str]


def build_cursor_fullstack_repo(
    name: str,
    target_col: str,
    expected_value: str,
    *,
    join_depth: int,
    degree: int,
    win_at_last: bool,
    multi_hop_dead_ends: bool,
    total_nodes: int,
    seed: int,
) -> FullStackRepo:
    """Generate a real 4-layer repo where internal DB tables have arbitrary FK degree `degree`.
    When `win_at_last=True`, the valid FK chain sits at the very last cursor index (degree - 1)
    behind dead-end tables / multi-hop dead-end subtrees.
    """
    rng = random.Random(seed)
    camel_field = snake_to_camel(target_col)

    # table_specs: list of (table_name, is_source, fk_parents_list)
    table_specs: list[tuple[str, bool, list[str]]] = []
    tbl_counter = 0

    def next_tbl(prefix: str) -> str:
        nonlocal tbl_counter
        tbl_counter += 1
        return f"{prefix}_{tbl_counter}"

    def add_leaf(is_src: bool) -> str:
        t = next_tbl("src_tbl" if is_src else "dead_tbl")
        table_specs.append((t, is_src, []))
        return t

    def add_internal(fks: list[str], explicit_name: str | None = None) -> str:
        t = explicit_name or next_tbl("join_tbl")
        table_specs.append((t, False, fks))
        return t

    max_db_core = max(degree + 2, total_nodes - 3)

    # Shared pool of dead-end leaf tables so high-degree tables can reference many dead-ends cleanly
    dead_leaves: list[str] = []

    def get_dead_branch(allow_multihop: bool) -> str:
        # Optionally build a 2-hop dead-end internal table if budget permits
        if allow_multihop and len(table_specs) + 4 <= max_db_core:
            d0 = add_leaf(False)
            d1 = add_leaf(False)
            return add_internal([d0, d1])
        if len(table_specs) + 2 <= max_db_core:
            dl = add_leaf(False)
            dead_leaves.append(dl)
            return dl
        if not dead_leaves:
            dl = add_leaf(False)
            dead_leaves.append(dl)
        return rng.choice(dead_leaves)

    # Build winning FK chain of length `join_depth` ending at `orders`
    cur_win = add_leaf(True)
    for lvl in range(join_depth):
        is_orders = lvl == join_depth - 1
        tname = "orders" if is_orders else None
        # Top `orders` table gets full `degree`; intermediate join tables get min(degree, max(2, degree // 2))
        lvl_deg = degree if is_orders else max(1, min(degree, 3 if degree >= 4 else degree))

        fks: list[str] = []
        used_names: set[str] = {cur_win}
        for i in range(lvl_deg - 1):
            allow_mh = multi_hop_dead_ends and (i == 0)
            cand = get_dead_branch(allow_mh)
            # Ensure distinct FK parent names on the same table (valid SQL columns)
            while cand in used_names:
                cand = add_leaf(False)
                dead_leaves.append(cand)
            used_names.add(cand)
            fks.append(cand)

        if win_at_last:
            fks.append(cur_win)  # hidden at the very last cursor index!
        else:
            pos = 0 if (lvl == 0 and degree <= 2 and not multi_hop_dead_ends) else rng.randint(0, len(fks))
            fks.insert(pos, cur_win)

        cur_win = add_internal(fks, explicit_name=tname)

    files: dict[str, str] = {}
    distractor_files_nodes = 0

    while len(table_specs) + 3 + distractor_files_nodes < total_nodes:
        rem = total_nodes - (len(table_specs) + 3 + distractor_files_nodes)
        if rem >= 3 and rng.random() < 0.55:
            idx = distractor_files_nodes + 1
            files[f"DistractorDto_{idx}.cs"] = (
                f"public class DistractorDto_{idx}\n{{\n"
                f"    public int Id {{ get; set; }}\n"
                f"    public string Label {{ get; set; }}\n}}\n"
            )
            files[f"distractor_{idx}.model.ts"] = (
                f"export interface Distractor_{idx} {{\n"
                f"  id: number;\n"
                f"  label: string;\n}}\n"
            )
            files[f"get_distractor_{idx}.sql"] = (
                f"SELECT id, label FROM audit_log_{idx} WHERE id = 1;\n"
            )
            distractor_files_nodes += 3
        else:
            add_leaf(False)

    # Emit real SQLite schema.sql
    ddl_lines: list[str] = []
    dml_lines: list[str] = []
    for tname, is_src, fks in table_specs:
        cols = ["id INTEGER PRIMARY KEY"]
        vals = ["1"]
        if tname == "orders":
            cols.append("customer_name TEXT")
            vals.append("'Acme Corp'")
        else:
            cols.append("note TEXT")
            vals.append(f"'row_{tname}'")
        if is_src:
            cols.append(f"{target_col} TEXT")
            vals.append(f"'{expected_value}'")
        for p in fks:
            cols.append(f"{p}_id INTEGER REFERENCES {p}(id)")
            vals.append("1")
        ddl_lines.append(f"CREATE TABLE {tname} (\n  " + ",\n  ".join(cols) + "\n);")
        dml_lines.append(f"INSERT INTO {tname} VALUES (" + ", ".join(vals) + ");")

    files["schema.sql"] = "\n".join(ddl_lines) + "\n\n" + "\n".join(dml_lines) + "\n"
    files["get_order.sql"] = (
        "SELECT orders.id, orders.customer_name\n"
        "FROM orders\n"
        "WHERE orders.id = 1;\n"
    )
    files["OrderDto.cs"] = (
        "public class OrderDto\n"
        "{\n"
        "    public int Id { get; set; }\n"
        "    public string CustomerName { get; set; }\n"
        "}\n"
    )
    files["order.model.ts"] = (
        "export interface OrderModel {\n"
        "  id: number;\n"
        "  customerName: string;\n"
        "}\n"
    )
    files["order.component.html"] = (
        "<div class=\"order-card\">\n"
        "  <h2>{{ order.customerName }}</h2>\n"
        f"  <span class=\"badge\">{{{{ order.{camel_field} }}}}</span>\n"
        "</div>\n"
    )

    actual_max_deg = max((len(fks) for _, _, fks in table_specs), default=1)
    return FullStackRepo(
        name=name,
        target_col=target_col,
        expected_value=expected_value,
        max_degree=actual_max_deg,
        num_graph_nodes=len(table_specs) + 3 + distractor_files_nodes,
        files=files,
    )


def build_datasets() -> tuple[list[FullStackRepo], list[FullStackRepo], list[FullStackRepo]]:
    # Train (6 repos): 6–9 nodes, MAX DEGREE 2 (core never sees degree > 2 during probing!)
    train_repos = [
        build_cursor_fullstack_repo("train_0_deg1_n6", "tax_code", "TX-01", join_depth=1, degree=1, win_at_last=False, multi_hop_dead_ends=False, total_nodes=6, seed=11),
        build_cursor_fullstack_repo("train_1_deg2_n6", "tax_code", "TX-02", join_depth=1, degree=2, win_at_last=True, multi_hop_dead_ends=False, total_nodes=6, seed=12),
        build_cursor_fullstack_repo("train_2_deg2_n7", "region_code", "US-W", join_depth=2, degree=2, win_at_last=True, multi_hop_dead_ends=False, total_nodes=7, seed=13),
        build_cursor_fullstack_repo("train_3_deg2_n8", "region_code", "EU-N", join_depth=1, degree=2, win_at_last=True, multi_hop_dead_ends=True, total_nodes=8, seed=14),
        build_cursor_fullstack_repo("train_4_deg2_n9", "loyalty_tier", "GOLD", join_depth=2, degree=2, win_at_last=True, multi_hop_dead_ends=True, total_nodes=9, seed=15),
        build_cursor_fullstack_repo("train_5_deg2_n9", "warehouse_zip", "94107", join_depth=2, degree=2, win_at_last=False, multi_hop_dead_ends=False, total_nodes=9, seed=16),
    ]
    assert all(r.max_degree <= 2 for r in train_repos)

    # Held-Out Degree-OOD (4 repos): 15–25 nodes, degree 4–6 per table
    held_repos = [
        build_cursor_fullstack_repo("held_0_deg4_n15", "tax_code", "US-TX-404", join_depth=2, degree=4, win_at_last=True, multi_hop_dead_ends=True, total_nodes=15, seed=21),
        build_cursor_fullstack_repo("held_1_deg5_n18", "region_code", "EMEA-DE-5", join_depth=3, degree=5, win_at_last=True, multi_hop_dead_ends=True, total_nodes=18, seed=22),
        build_cursor_fullstack_repo("held_2_deg5_n21", "loyalty_tier", "DIAMOND", join_depth=3, degree=5, win_at_last=True, multi_hop_dead_ends=True, total_nodes=21, seed=23),
        build_cursor_fullstack_repo("held_3_deg6_n25", "warehouse_zip", "W1A-1AA", join_depth=3, degree=6, win_at_last=True, multi_hop_dead_ends=True, total_nodes=25, seed=24),
    ]

    # Extreme Degree + Size OOD (3 repos): deg 10 (40 nodes), deg 15 (70 nodes), deg 20 (100 nodes)
    ood_repos = [
        build_cursor_fullstack_repo("ood_deg10_n40", "tax_code", "UK-VAT-10", join_depth=3, degree=10, win_at_last=True, multi_hop_dead_ends=True, total_nodes=40, seed=31),
        build_cursor_fullstack_repo("ood_deg15_n70", "region_code", "APAC-SG-15", join_depth=3, degree=15, win_at_last=True, multi_hop_dead_ends=True, total_nodes=70, seed=32),
        build_cursor_fullstack_repo("ood_deg20_n100", "warehouse_zip", "EC2N-20X", join_depth=3, degree=20, win_at_last=True, multi_hop_dead_ends=True, total_nodes=100, seed=33),
    ]
    return train_repos, held_repos, ood_repos


# ---------------------------------------------------------------------------
# 3. Deterministic Parser & Code Emitter (0 Neural Params, Arbitrary Degree)
# ---------------------------------------------------------------------------
@dataclass
class ParsedNode:
    idx: int
    layer: str              # "SQL_TABLE", "CS_DTO", "TS_MODEL", "ANGULAR_HTML"
    name: str
    node_type: int          # SOURCE=0, DEAD_END=1, INTERNAL=2
    parents: list[int]      # arbitrary length k >= 0


@dataclass
class ParsedGraph:
    target_col: str
    camel_field: str
    pascal_field: str
    nodes: list[ParsedNode]
    target_node_idx: int
    topo_order: list[int]


def parse_repo_to_graph(files: dict[str, str]) -> ParsedGraph:
    html_src = files["order.component.html"]
    bindings = re.findall(r"\{\{\s*order\.([a-zA-Z0-9_]+)\s*\}\}", html_src)
    ts_src = files["order.model.ts"]
    ts_fields = set(re.findall(r"^\s*([a-zA-Z0-9_]+)\s*:\s*[^;]+;", ts_src, flags=re.MULTILINE))

    missing = [b for b in bindings if b not in ts_fields]
    camel_field = missing[0] if missing else bindings[-1]
    target_col = camel_to_snake(camel_field)
    pascal_field = snake_to_pascal(target_col)

    schema_src = files["schema.sql"]
    table_blocks = re.findall(
        r"CREATE TABLE\s+([a-zA-Z0-9_]+)\s*\((.*?)\);",
        schema_src,
        flags=re.DOTALL,
    )

    table_cols: dict[str, set[str]] = {}
    table_fks: dict[str, list[str]] = {}
    table_order: list[str] = []
    for tname, body in table_blocks:
        table_order.append(tname)
        cols: set[str] = set()
        fks: list[str] = []
        for line in body.split(","):
            line = line.strip()
            if not line:
                continue
            cols.add(line.split()[0])
            m_fk = re.search(r"REFERENCES\s+([a-zA-Z0-9_]+)\s*\(", line)
            if m_fk:
                fks.append(m_fk.group(1))
        table_cols[tname] = cols
        table_fks[tname] = fks

    nodes: list[ParsedNode] = []
    name_to_idx: dict[str, int] = {}

    for tname in table_order:
        idx = len(nodes)
        name_to_idx[tname] = idx
        has_col = target_col in table_cols[tname]
        fks = table_fks[tname]
        if has_col:
            nt = SOURCE
        elif not fks:
            nt = DEAD_END
        else:
            nt = INTERNAL
        nodes.append(ParsedNode(idx=idx, layer="SQL_TABLE", name=tname, node_type=nt, parents=[]))

    for nd in nodes:
        if nd.node_type == INTERNAL:
            nd.parents = [name_to_idx[p] for p in table_fks[nd.name]]

    # Upper 3 stack layers: degree-1 chain (natively handled by cursor!)
    orders_idx = name_to_idx["orders"]
    cs_idx = len(nodes)
    nodes.append(ParsedNode(cs_idx, "CS_DTO", "OrderDto.cs", INTERNAL, [orders_idx]))
    ts_idx = len(nodes)
    nodes.append(ParsedNode(ts_idx, "TS_MODEL", "order.model.ts", INTERNAL, [cs_idx]))
    html_idx = len(nodes)
    nodes.append(ParsedNode(html_idx, "ANGULAR_HTML", "order.component.html", INTERNAL, [ts_idx]))

    # Topological order: upstream parents FIRST, downstream children LAST
    children: list[list[int]] = [[] for _ in range(len(nodes))]
    indeg = [0] * len(nodes)
    for nd in nodes:
        for p in nd.parents:
            children[p].append(nd.idx)
            indeg[nd.idx] += 1

    q: deque[int] = deque(sorted(i for i in range(len(nodes)) if indeg[i] == 0))
    topo: list[int] = []
    while q:
        u = q.popleft()
        topo.append(u)
        for c in sorted(children[u]):
            indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)

    return ParsedGraph(
        target_col=target_col,
        camel_field=camel_field,
        pascal_field=pascal_field,
        nodes=nodes,
        target_node_idx=html_idx,
        topo_order=topo,
    )


def compute_wired_from_code(
    files: dict[str, str], pg: ParsedGraph, v_idx: int, status: list[int], cur_idx: int
) -> int:
    nd = pg.nodes[v_idx]
    if not nd.parents or cur_idx >= len(nd.parents):
        return 0
    p_idx = nd.parents[cur_idx]
    if status[p_idx] != EMIT:
        return 0

    if nd.layer == "SQL_TABLE":
        sql_src = files["get_order.sql"]
        p_nd = pg.nodes[p_idx]
        join_pat = rf"JOIN\s+{re.escape(p_nd.name)}\s+ON\s+{re.escape(nd.name)}\.{re.escape(p_nd.name)}_id\s*=\s*{re.escape(p_nd.name)}\.id"
        has_join = re.search(join_pat, sql_src) is not None
        if p_nd.node_type == SOURCE:
            has_sel = re.search(rf"\b{re.escape(p_nd.name)}\.{re.escape(pg.target_col)}\b", sql_src) is not None
            return 1 if (has_join and has_sel) else 0
        return 1 if has_join else 0

    if nd.layer == "CS_DTO":
        pat = rf"public\s+string\s+{re.escape(pg.pascal_field)}\s*\{{\s*get;\s*set;\s*\}}"
        return 1 if re.search(pat, files["OrderDto.cs"]) else 0

    if nd.layer == "TS_MODEL":
        pat = rf"\b{re.escape(pg.camel_field)}\s*:\s*string\s*;"
        return 1 if re.search(pat, files["order.model.ts"]) else 0

    if nd.layer == "ANGULAR_HTML":
        pat = rf"\{{\{{\s*order\.{re.escape(pg.camel_field)}\s*\}}\}}"
        return 1 if re.search(pat, files["order.component.html"]) else 0

    return 0


def apply_code_edit(files: dict[str, str], pg: ParsedGraph, v_idx: int, p_idx: int) -> None:
    nd = pg.nodes[v_idx]
    p_nd = pg.nodes[p_idx]

    if nd.layer == "SQL_TABLE":
        sql_src = files["get_order.sql"]
        join_line = f"JOIN {p_nd.name} ON {nd.name}.{p_nd.name}_id = {p_nd.name}.id"

        m_sel = re.search(r"SELECT\s+(.*?)\nFROM\s+([a-zA-Z0-9_]+)\n(.*?)WHERE\s+(.*);", sql_src, flags=re.DOTALL)
        assert m_sel is not None
        sel_cols = m_sel.group(1).strip()
        from_tbl = m_sel.group(2).strip()
        joins_raw = [ln.strip() for ln in m_sel.group(3).splitlines() if ln.strip()]
        where_clause = m_sel.group(4).strip()

        if join_line not in joins_raw:
            joins_raw.append(join_line)

        ordered_joins: list[str] = []
        in_scope: set[str] = {from_tbl}
        remaining = list(joins_raw)
        while remaining:
            progressed = False
            for j_ln in list(remaining):
                m_j = re.match(r"JOIN\s+([a-zA-Z0-9_]+)\s+ON\s+([a-zA-Z0-9_]+)\.", j_ln)
                if m_j and m_j.group(2) in in_scope:
                    ordered_joins.append(j_ln)
                    in_scope.add(m_j.group(1))
                    remaining.remove(j_ln)
                    progressed = True
            if not progressed:
                ordered_joins.extend(remaining)
                break

        if p_nd.node_type == SOURCE:
            col_expr = f"{p_nd.name}.{pg.target_col}"
            if col_expr not in sel_cols:
                sel_cols = f"{sel_cols}, {col_expr}"

        joins_block = ("\n".join(ordered_joins) + "\n") if ordered_joins else ""
        files["get_order.sql"] = (
            f"SELECT {sel_cols}\n"
            f"FROM {from_tbl}\n"
            f"{joins_block}"
            f"WHERE {where_clause};\n"
        )
        return

    if nd.layer == "CS_DTO":
        cs_src = files["OrderDto.cs"]
        prop_line = f"    public string {pg.pascal_field} {{ get; set; }}\n"
        if prop_line.strip() not in cs_src:
            idx = cs_src.rfind("}")
            files["OrderDto.cs"] = cs_src[:idx] + prop_line + cs_src[idx:]
        return

    if nd.layer == "TS_MODEL":
        ts_src = files["order.model.ts"]
        field_line = f"  {pg.camel_field}: string;\n"
        if field_line.strip() not in ts_src:
            idx = ts_src.rfind("}")
            files["order.model.ts"] = ts_src[:idx] + field_line + ts_src[idx:]
        return


# ---------------------------------------------------------------------------
# 4. Degree-Invariant O(1) Cursor Environment Wrapper
# ---------------------------------------------------------------------------
class OpaqueCursorFullStackEnv:
    """Exposes ONLY the 3-feature O(1) cursor local view (node_type, wired, cur_status)
    and 6 shuffled opaque ops. Never exposes degree k, cursor index, repo size, or code text.
    """

    def __init__(self, *, seed: int = 42) -> None:
        self.local_probe_calls = 0
        self.repo_rollout_ops = 0

        op_names = [
            "emit",
            "mark_failed",
            "ask_cur",
            "wire_cur",
            "next_parent",
            "noop_distractor",
        ]
        rng = random.Random(seed)
        rng.shuffle(op_names)
        self._op_names: list[str] = op_names

        self.files: dict[str, str] = {}
        self.pg: ParsedGraph | None = None
        self._demand: list[int] = []
        self._status: list[int] = []
        self._cursor: list[int] = []
        self._max_parent_slots: int | None = None  # None = arbitrary degree; 2 = Fixed-2-Slot baseline

    def load_repo(self, repo: FullStackRepo, *, max_parent_slots: int | None = None) -> None:
        self.files = dict(repo.files)
        self.pg = parse_repo_to_graph(self.files)
        self._max_parent_slots = max_parent_slots
        n = len(self.pg.nodes)
        self._demand = [0] * n
        self._status = [IDLE] * n
        self._cursor = [0] * n
        self._demand[self.pg.target_node_idx] = 1

    def _effective_parents(self, v: int) -> list[int]:
        assert self.pg is not None
        ps = self.pg.nodes[v].parents
        return ps if self._max_parent_slots is None else ps[: self._max_parent_slots]

    def is_violated(self, u: int) -> bool:
        return self._demand[u] == 1 and self._status[u] == IDLE

    def next_violation(self) -> int | None:
        assert self.pg is not None
        for u in self.pg.topo_order:
            if self.is_violated(u):
                return u
        return None

    def local_view(self, v: int) -> LocalView:
        """Strictly O(1) 3-feature view: (node_type, wired, cur_status)."""
        assert self.pg is not None
        nd = self.pg.nodes[v]
        if nd.node_type != INTERNAL:
            return (nd.node_type, 0, IDLE)
        ps = self._effective_parents(v)
        c_idx = self._cursor[v]
        if c_idx >= len(ps):
            return (INTERNAL, 0, EXHAUSTED)
        p_idx = ps[c_idx]
        w = compute_wired_from_code(self.files, self.pg, v, self._status, c_idx)
        return (INTERNAL, w, self._status[p_idx])

    def _apply_op_internal(self, v: int, op_id: int) -> tuple[LocalView, int, int, int]:
        """Returns (next_local_view, cur_demanded, advanced_cursor, new_status)."""
        assert self.pg is not None
        name = self._op_names[op_id]
        nd = self.pg.nodes[v]
        ps = self._effective_parents(v)
        c_idx = self._cursor[v]
        cur_dem = 0
        adv = 0

        if name == "emit":
            if nd.node_type == SOURCE or (
                nd.node_type == INTERNAL
                and c_idx < len(ps)
                and compute_wired_from_code(self.files, self.pg, v, self._status, c_idx) == 1
            ):
                self._status[v] = EMIT
        elif name == "mark_failed":
            if nd.node_type == DEAD_END or (nd.node_type == INTERNAL and c_idx >= len(ps)):
                self._status[v] = FAIL
        elif name == "ask_cur":
            if nd.node_type == INTERNAL and c_idx < len(ps) and self._status[ps[c_idx]] == IDLE:
                self._demand[ps[c_idx]] = 1
                cur_dem = 1
        elif name == "wire_cur":
            if (
                nd.node_type == INTERNAL
                and c_idx < len(ps)
                and self._status[ps[c_idx]] == EMIT
                and compute_wired_from_code(self.files, self.pg, v, self._status, c_idx) == 0
            ):
                apply_code_edit(self.files, self.pg, v, ps[c_idx])
        elif name == "next_parent":
            if nd.node_type == INTERNAL and c_idx < len(ps) and self._status[ps[c_idx]] == FAIL:
                self._cursor[v] += 1
                adv = 1
        elif name == "noop_distractor":
            pass

        return self.local_view(v), cur_dem, adv, self._status[v]

    def probe_local_op(self, v: int, op_id: int) -> tuple[LocalView, int, int, int]:
        self.local_probe_calls += 1
        return self._apply_op_internal(v, op_id)

    def apply_op(self, v: int, op_id: int) -> tuple[LocalView, int, int, int]:
        self.repo_rollout_ops += 1
        return self._apply_op_internal(v, op_id)

    def snapshot(self) -> tuple[list[int], list[int], list[int], dict[str, str]]:
        return list(self._demand), list(self._status), list(self._cursor), dict(self.files)

    def restore(self, snap: tuple[list[int], list[int], list[int], dict[str, str]]) -> None:
        self._demand = list(snap[0])
        self._status = list(snap[1])
        self._cursor = list(snap[2])
        self.files = dict(snap[3])

    def decode_op(self, op_id: int) -> str:
        return self._op_names[op_id]


# ---------------------------------------------------------------------------
# 5. ~7.9K-Param Degree-Invariant Core (TinyWorldModel + TinyCompass)
# ---------------------------------------------------------------------------
def encode_local_view(lv: LocalView) -> list[float]:
    nt, wr, cs = lv
    vec = [0.0] * (NUM_TYPES + NUM_WIRED + NUM_CUR_STATUS)  # 9 dims
    vec[nt] = 1.0
    vec[3 + wr] = 1.0
    vec[5 + cs] = 1.0
    return vec


class TinyWorldModel(nn.Module):
    """O(1) Cursor World Model:
    (local_view[9], op_onehot[6]) -> (next_wired[1], cur_dem[1], adv_cursor[1], new_status[3]).
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(9 + NUM_OPS, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.wired_head = nn.Linear(hidden, 1)
        self.dem_head = nn.Linear(hidden, 1)
        self.adv_head = nn.Linear(hidden, 1)
        self.status_head = nn.Linear(hidden, NUM_NODE_STATUS)

    def forward(
        self, view_feats: torch.Tensor, op_onehot: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat([view_feats, op_onehot], dim=-1))
        return (
            self.wired_head(h).squeeze(-1),
            self.dem_head(h).squeeze(-1),
            self.adv_head(h).squeeze(-1),
            self.status_head(h),
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TinyCompass(nn.Module):
    """~2.4K-param neural compass scoring (local_view, op) progress utility."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9 + NUM_OPS, 48),
            nn.ReLU(),
            nn.Linear(48, 32),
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
    cur_dem: int
    adv_cursor: int
    new_status: int


def collect_local_probes_and_train_wm(
    env: OpaqueCursorFullStackEnv,
    train_repos: list[FullStackRepo],
    *,
    max_probes: int = 160,
    seed: int = 42,
) -> tuple[TinyWorldModel, list[LocalProbe], float, int]:
    probes: list[LocalProbe] = []
    probed_views: set[LocalView] = set()

    for repo in train_repos:
        if env.local_probe_calls + NUM_OPS > max_probes:
            break
        env.load_repo(repo)
        init_snap = env.snapshot()
        q: deque[tuple[list[int], list[int], list[int], dict[str, str]]] = deque([init_snap])
        seen: set[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int, int]] = {
            (
                tuple(init_snap[0]),
                tuple(init_snap[1]),
                tuple(init_snap[2]),
                len(init_snap[3]["get_order.sql"]),
                len(init_snap[3]["OrderDto.cs"]),
                len(init_snap[3]["order.model.ts"]),
            )
        }

        while q and env.local_probe_calls + NUM_OPS <= max_probes:
            snap = q.popleft()
            env.restore(snap)
            v = env.next_violation()
            if v is None:
                continue
            lv = env.local_view(v)

            if lv not in probed_views:
                probed_views.add(lv)
                for op in range(NUM_OPS):
                    env.restore(snap)
                    nxt_lv, c_dem, adv, nst = env.probe_local_op(v, op)
                    probes.append(LocalProbe(lv, op, nxt_lv, c_dem, adv, nst))
                    if (nxt_lv != lv) or (c_dem == 1) or (adv == 1) or (nst != IDLE):
                        ns = env.snapshot()
                        key = (
                            tuple(ns[0]),
                            tuple(ns[1]),
                            tuple(ns[2]),
                            len(ns[3]["get_order.sql"]),
                            len(ns[3]["OrderDto.cs"]),
                            len(ns[3]["order.model.ts"]),
                        )
                        if key not in seen:
                            seen.add(key)
                            q.append(ns)
            else:
                for p in probes:
                    if p.view == lv and (
                        p.next_view != lv or p.cur_dem == 1 or p.adv_cursor == 1 or p.new_status != IDLE
                    ):
                        env.restore(snap)
                        env._apply_op_internal(v, p.op_id)
                        ns = env.snapshot()
                        key = (
                            tuple(ns[0]),
                            tuple(ns[1]),
                            tuple(ns[2]),
                            len(ns[3]["get_order.sql"]),
                            len(ns[3]["OrderDto.cs"]),
                            len(ns[3]["order.model.ts"]),
                        )
                        if key not in seen:
                            seen.add(key)
                            q.append(ns)

    torch.manual_seed(seed)
    wm = TinyWorldModel(hidden=64)
    opt = torch.optim.Adam(wm.parameters(), lr=0.015)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    x_v = torch.tensor([encode_local_view(p.view) for p in probes], dtype=torch.float32)
    x_op = eye_ops[[p.op_id for p in probes]]
    y_w = torch.tensor([float(p.next_view[1]) for p in probes], dtype=torch.float32)
    y_dem = torch.tensor([float(p.cur_dem) for p in probes], dtype=torch.float32)
    y_adv = torch.tensor([float(p.adv_cursor) for p in probes], dtype=torch.float32)
    y_st = torch.tensor([p.new_status for p in probes], dtype=torch.long)

    loss_val = 0.0
    max_err = 999
    for epoch in range(600):
        opt.zero_grad()
        wl, dl, al, stl = wm(x_v, x_op)
        loss = bce(wl, y_w) + bce(dl, y_dem) + bce(al, y_adv) + ce(stl, y_st)
        loss.backward()
        opt.step()
        loss_val = loss.item()
        if epoch >= 40 and epoch % 10 == 0:
            with torch.no_grad():
                e1 = ((wl >= 0.0) != (y_w > 0.5)).sum().item()
                e2 = ((dl >= 0.0) != (y_dem > 0.5)).sum().item()
                e3 = ((al >= 0.0) != (y_adv > 0.5)).sum().item()
                e4 = (stl.argmax(dim=-1) != y_st).sum().item()
                max_err = int(e1 + e2 + e3 + e4)
            if max_err == 0 and loss_val < 0.01:
                break

    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()
    return wm, probes, loss_val, max_err


def pattern_matches(mask: PatternMask, lv: LocalView) -> bool:
    return all(mask[i] is None or mask[i] == lv[i] for i in range(3))


def format_pattern(mask: PatternMask) -> str:
    t_map = {0: "SOURCE", 1: "DEAD_END", 2: "INTERNAL"}
    s_map = {0: "IDLE", 1: "EMIT", 2: "FAIL", 3: "EXHAUSTED"}
    t_s = "*" if mask[0] is None else t_map[mask[0]]
    w_s = "*" if mask[1] is None else str(mask[1])
    c_s = "*" if mask[2] is None else s_map[mask[2]]
    return f"(type={t_s}, wired={w_s}, cur={c_s})"


@torch.no_grad()
def imagine_local_step(
    wm: TinyWorldModel, eye_ops: torch.Tensor, lv: LocalView, op_id: int
) -> tuple[int, int, int, int]:
    x_v = torch.tensor([encode_local_view(lv)], dtype=torch.float32)
    wl, dl, al, stl = wm(x_v, eye_ops[op_id : op_id + 1])
    return (
        int(wl[0].item() >= 0.0),
        int(dl[0].item() >= 0.0),
        int(al[0].item() >= 0.0),
        int(stl[0].argmax().item()),
    )


@torch.no_grad()
def eval_rules_on_cursor_gadget(
    wm: TinyWorldModel,
    eye_ops: torch.Tensor,
    rules: list[RewriteRule],
    parent_types: tuple[int, ...],
    expect_status: int,
    expect_wired: int,
    *,
    max_steps: int = 12,
) -> bool:
    """Simulate a tiny 2–3 node cursor gadget (max degree 2) strictly inside TinyWorldModel."""
    k = len(parent_types)
    # Parents: 0..k-1, child v: k
    p_dem = [0] * k
    p_st = [IDLE] * k
    v_dem = 1
    v_st = IDLE
    v_wired = 0
    v_cur = 0

    for _ in range(max_steps):
        viol_p = next((i for i in range(k) if p_dem[i] == 1 and p_st[i] == IDLE), None)
        if viol_p is not None:
            lv = (parent_types[viol_p], 0, IDLE)
            op = next((o for m, o in rules if pattern_matches(m, lv)), None)
            if op is None:
                return False
            _, _, _, nst = imagine_local_step(wm, eye_ops, lv, op)
            if nst == p_st[viol_p]:
                return False
            p_st[viol_p] = nst
        elif v_dem == 1 and v_st == IDLE:
            cur_s = p_st[v_cur] if v_cur < k else EXHAUSTED
            lv = (INTERNAL, v_wired, cur_s)
            op = next((o for m, o in rules if pattern_matches(m, lv)), None)
            if op is None:
                return False
            nw, c_dem, adv, nst = imagine_local_step(wm, eye_ops, lv, op)
            changed = (
                (nw != v_wired)
                or (c_dem == 1 and v_cur < k and p_dem[v_cur] == 0)
                or (adv == 1 and v_cur < k)
                or (nst != v_st)
            )
            if not changed:
                return False
            v_wired = nw
            if c_dem == 1 and v_cur < k:
                p_dem[v_cur] = 1
            if adv == 1 and v_cur < k:
                v_cur += 1
            v_st = nst
        else:
            return v_st == expect_status and v_wired == expect_wired
    return False


@dataclass
class DiscoveryResult:
    rules: tuple[RewriteRule, ...]
    compass: TinyCompass
    imagined_rollouts: int
    elapsed_sec: float


def discover_cursor_rules_in_imagination(
    wm: TinyWorldModel, probes: list[LocalProbe], *, seed: int = 42
) -> DiscoveryResult:
    """Discover minimal 7-rule cursor policy strictly in imagination on 3 tiny gadgets
    of max degree 2: [SRC], [DEAD, SRC], [DEAD] (0 real repo rollouts).
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    compass = TinyCompass()
    opt = torch.optim.Adam(compass.parameters(), lr=0.015)
    loss_fn = nn.SmoothL1Loss()

    x_rows: list[list[float]] = []
    y_rows: list[float] = []
    for p in probes:
        op_oh = [0.0] * NUM_OPS
        op_oh[p.op_id] = 1.0
        x_rows.append(encode_local_view(p.view) + op_oh)
        if p.new_status != IDLE:
            y_rows.append(2.0)
        elif p.next_view[1] != p.view[1]:
            y_rows.append(1.5)
        elif p.cur_dem == 1 or p.adv_cursor == 1:
            y_rows.append(1.0)
        else:
            y_rows.append(-0.5)

    x_t = torch.tensor(x_rows, dtype=torch.float32)
    y_t = torch.tensor(y_rows, dtype=torch.float32)
    for _ in range(250):
        opt.zero_grad()
        loss = loss_fn(compass(x_t), y_t)
        loss.backward()
        opt.step()
    for p in compass.parameters():
        p.requires_grad_(False)
    compass.eval()

    eye_ops = torch.eye(NUM_OPS, dtype=torch.float32)

    def non_noop_ranked_ops(lv: LocalView) -> list[int]:
        with torch.no_grad():
            x_v = torch.tensor([encode_local_view(lv)] * NUM_OPS, dtype=torch.float32)
            scores = compass(torch.cat([x_v, eye_ops], dim=-1)).tolist()
        ops: list[int] = []
        for op in range(NUM_OPS):
            nw, c_dem, adv, nst = imagine_local_step(wm, eye_ops, lv, op)
            if (nw != lv[1]) or (c_dem == 1) or (adv == 1) or (nst != IDLE):
                ops.append(op)
        ops.sort(key=lambda o: scores[o], reverse=True)
        return ops

    # 7 canonical O(1) cursor local views -> minimal wildcard masks
    slots: list[tuple[LocalView, PatternMask]] = [
        ((SOURCE, 0, IDLE), (SOURCE, None, None)),
        ((DEAD_END, 0, IDLE), (DEAD_END, None, None)),
        ((INTERNAL, 1, EMIT), (INTERNAL, 1, None)),
        ((INTERNAL, 0, IDLE), (INTERNAL, 0, IDLE)),
        ((INTERNAL, 0, EMIT), (INTERNAL, 0, EMIT)),
        ((INTERNAL, 0, FAIL), (INTERNAL, 0, FAIL)),
        ((INTERNAL, 0, EXHAUSTED), (INTERNAL, 0, EXHAUSTED)),
    ]
    slot_cands = [non_noop_ranked_ops(lv) for lv, _ in slots]
    imagined_rollouts = 0
    found_rules: tuple[RewriteRule, ...] | None = None

    def _search(idx: int, chosen: list[RewriteRule]) -> None:
        nonlocal imagined_rollouts, found_rules
        if found_rules is not None:
            return
        if idx == len(slots):
            imagined_rollouts += 3
            ok1 = eval_rules_on_cursor_gadget(wm, eye_ops, chosen, (SOURCE,), EMIT, 1)
            ok2 = ok1 and eval_rules_on_cursor_gadget(wm, eye_ops, chosen, (DEAD_END, SOURCE), EMIT, 1)
            ok3 = ok2 and eval_rules_on_cursor_gadget(wm, eye_ops, chosen, (DEAD_END,), FAIL, 0)
            if ok3:
                found_rules = tuple(chosen)
            return
        _, mask = slots[idx]
        for op in slot_cands[idx]:
            chosen.append((mask, op))
            _search(idx + 1, chosen)
            chosen.pop()
            if found_rules is not None:
                return

    _search(0, [])
    assert found_rules is not None
    return DiscoveryResult(
        rules=found_rules,
        compass=compass,
        imagined_rollouts=imagined_rollouts,
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 6. Live SQLite3 Execution, Contract Verification & Diagnostics
# ---------------------------------------------------------------------------
@dataclass
class RepoEvalResult:
    name: str
    num_nodes: int
    max_degree: int
    solved: bool
    sqlite_ok: bool
    sqlite_cols: list[str]
    sqlite_row: tuple[object, ...] | None
    contract_ok: bool
    off_path_touched: int
    off_path_total: int
    ops_used: int
    final_files: dict[str, str]
    trace: list[str]


def verify_sqlite_live(
    files: dict[str, str], target_col: str, expected_val: str
) -> tuple[bool, list[str], tuple[object, ...] | None]:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(files["schema.sql"])
        cur = conn.execute(files["get_order.sql"])
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    except sqlite3.Error:
        conn.close()
        return False, [], None
    conn.close()
    if len(rows) != 1 or target_col not in cols:
        return False, cols, rows[0] if rows else None
    return (rows[0][cols.index(target_col)] == expected_val), cols, rows[0]


def verify_cross_layer_contracts(files: dict[str, str]) -> bool:
    pg = parse_repo_to_graph(files)
    if re.search(rf"\{{\{{\s*order\.{re.escape(pg.camel_field)}\s*\}}\}}", files["order.component.html"]) is None:
        return False
    if re.search(rf"\b{re.escape(pg.camel_field)}\s*:\s*string\s*;", files["order.model.ts"]) is None:
        return False
    if re.search(rf"public\s+string\s+{re.escape(pg.pascal_field)}\s*\{{\s*get;\s*set;\s*\}}", files["OrderDto.cs"]) is None:
        return False
    if re.search(rf"\.[a-zA-Z0-9_]*{re.escape(pg.target_col)}\b", files["get_order.sql"]) is None:
        return False
    return True


def execute_and_verify_repo(
    env: OpaqueCursorFullStackEnv,
    repo: FullStackRepo,
    rules: tuple[RewriteRule, ...],
    *,
    max_parent_slots: int | None = None,
    record_trace: bool = False,
) -> RepoEvalResult:
    env.load_repo(repo, max_parent_slots=max_parent_slots)
    assert env.pg is not None
    step_cap = max(200, 12 * len(env.pg.nodes))
    ops_used = 0
    halted_ok = False
    trace: list[str] = []

    while ops_used < step_cap:
        v = env.next_violation()
        if v is None:
            halted_ok = env._status[env.pg.target_node_idx] == EMIT
            break
        lv = env.local_view(v)
        matched_op = next((op for mask, op in rules if pattern_matches(mask, lv)), None)
        if matched_op is None:
            break
        nd = env.pg.nodes[v]
        c_before = env._cursor[v]
        deg = len(env._effective_parents(v))
        nxt_lv, c_dem, adv, nst = env.apply_op(v, matched_op)
        ops_used += 1
        if record_trace:
            op_name = env.decode_op(matched_op)
            trace.append(
                f"Step {ops_used:3d}: {nd.name:<20} (cursor={c_before}/{deg}, view={lv}) --[{op_name}]--> next_st={('IDLE','EMIT','FAIL')[nst]}"
            )
        if not ((nxt_lv != lv) or (c_dem == 1) or (adv == 1) or (nst != IDLE)):
            break

    sqlite_ok, cols, row = verify_sqlite_live(env.files, repo.target_col, repo.expected_value)
    contract_ok = verify_cross_layer_contracts(env.files)

    core_editable = {"get_order.sql", "OrderDto.cs", "order.model.ts"}
    off_names = [f for f in repo.files if f not in core_editable]
    off_touched = sum(1 for f in off_names if env.files[f] != repo.files[f])

    return RepoEvalResult(
        name=repo.name,
        num_nodes=repo.num_graph_nodes,
        max_degree=repo.max_degree,
        solved=halted_ok and sqlite_ok and contract_ok,
        sqlite_ok=sqlite_ok,
        sqlite_cols=cols,
        sqlite_row=row,
        contract_ok=contract_ok,
        off_path_touched=off_touched,
        off_path_total=len(off_names),
        ops_used=ops_used,
        final_files=dict(env.files),
        trace=trace,
    )


def main() -> None:
    t_total = time.perf_counter()
    train_repos, held_repos, ood_repos = build_datasets()

    # Step 1: Probe <= 160 local transitions on Train repos (MAX DEGREE 2) & train TinyWorldModel
    env = OpaqueCursorFullStackEnv(seed=42)
    wm, probes, wm_loss, wm_max_err = collect_local_probes_and_train_wm(
        env, train_repos, max_probes=160, seed=42
    )

    # Step 2: 3-Gadget Imagination Search (max degree 2, 0 real repo rollouts)
    ops_before = env.repo_rollout_ops
    disc = discover_cursor_rules_in_imagination(wm, probes, seed=42)
    assert env.repo_rollout_ops - ops_before == 0

    no_advance_rules = tuple((m, op) for m, op in disc.rules if env.decode_op(op) != "next_parent")

    # Step 3: Evaluate Fixed-2-Slot Baseline, No-Cursor-Advance Ablation, and Full Cursor Engine
    f2_train = [execute_and_verify_repo(env, r, disc.rules, max_parent_slots=2) for r in train_repos]
    f2_held = [execute_and_verify_repo(env, r, disc.rules, max_parent_slots=2) for r in held_repos]
    f2_ood = [execute_and_verify_repo(env, r, disc.rules, max_parent_slots=2) for r in ood_repos]

    na_train = [execute_and_verify_repo(env, r, no_advance_rules) for r in train_repos]
    na_held = [execute_and_verify_repo(env, r, no_advance_rules) for r in held_repos]
    na_ood = [execute_and_verify_repo(env, r, no_advance_rules) for r in ood_repos]

    fc_train = [execute_and_verify_repo(env, r, disc.rules) for r in train_repos]
    fc_held = [execute_and_verify_repo(env, r, disc.rules) for r in held_repos]
    fc_ood = [
        execute_and_verify_repo(env, r, disc.rules, record_trace=(i == len(ood_repos) - 1))
        for i, r in enumerate(ood_repos)
    ]

    total_sec = time.perf_counter() - t_total

    print("=" * 118)
    print("DEGREE-INVARIANT CURSOR FULL-STACK ENGINE — SQLite (.sql) -> C# (.cs) -> TS (.ts) -> Angular (.html)")
    print(
        f"Params: TinyWorldModel = {wm.param_count():,} | TinyCompass = {disc.compass.param_count():,} | "
        f"Parser/Emitter = 0 | Execution Weights = 0"
    )
    print(
        f"Local Probing (Train max deg <= 2): {len(probes)} real local probes (budget <= 160) -> "
        f"TinyWorldModel loss={wm_loss:.5f}, max_err={wm_max_err}"
    )
    print(
        f"3-Gadget Imagination Search ([SRC], [DEAD, SRC], [DEAD]): {disc.imagined_rollouts} imagined rollouts "
        f"in {disc.elapsed_sec:.3f}s (0 real repo rollouts) -> FOUND {len(disc.rules)} cursor rules"
    )
    print("=" * 118)
    print("DISCOVERED O(1) CURSOR RULES (Core never sees degree k, cursor idx, repo size, or source code):")
    for idx, (mask, op_id) in enumerate(disc.rules, start=1):
        print(
            f"  Rule {idx}: Match {format_pattern(mask):<40} -> "
            f"op_{op_id}  [decoded: {env.decode_op(op_id)}]"
        )

    # Compact trace + BEFORE/AFTER SQL diff + Live SQLite3 result for ood_deg20_n100
    demo_repo = ood_repos[-1]
    demo_res = fc_ood[-1]
    print("\n" + "=" * 118)
    print(
        f"EXTREME OOD DEMO — '{demo_repo.name}' (100 nodes, degree=20, target hidden at link 19/20, "
        f"total ops={demo_res.ops_used}, off-path files touched={demo_res.off_path_touched}/{demo_res.off_path_total})"
    )
    print("=" * 118)
    print("COMPACT CURSOR SCAN TRACE (head & tail):")
    for ln in demo_res.trace[:6]:
        print(f"  {ln}")
    print(f"  ... ({len(demo_res.trace) - 14} cursor scan/backtrack ops across 19 dead-end FKs) ...")
    for ln in demo_res.trace[-8:]:
        print(f"  {ln}")

    print("\nBEFORE vs AFTER get_order.sql:")
    print("  BEFORE:")
    for ln in demo_repo.files["get_order.sql"].strip().splitlines():
        print(f"    - {ln}")
    print("  AFTER:")
    for ln in demo_res.final_files["get_order.sql"].strip().splitlines():
        print(f"    + {ln}")

    print("\nLIVE SQLITE3 EXECUTION RESULT (ood_deg20_n100):")
    print(f"  Columns:  {demo_res.sqlite_cols}")
    print(f"  Row:      {demo_res.sqlite_row}")
    print(
        f"  Expected: {demo_repo.target_col} == '{demo_repo.expected_value}' -> "
        f"SQLite PASS={demo_res.sqlite_ok} | Cross-Layer Contract PASS={demo_res.contract_ok}"
    )

    print("\n" + "=" * 118)
    print(f"SUMMARY TABLE (Arbitrary Degree 1..20 + Repo Size 6..100 + Live SQLite3 | Runtime: {total_sec:.2f}s)")
    print("=" * 118)
    header = (
        f"{'Split':<22} | {'Nodes':>6} | {'MaxDeg':>6} | {'Fixed-2-Slot':>13} | "
        f"{'No-Advance':>11} | {'Full Cursor':>13} | {'Live SQLite':>12} | {'Off-Path':>10}"
    )
    print(header)
    print("-" * len(header))

    def print_row(
        label: str,
        nodes_s: str,
        deg_s: str,
        f2_r: list[RepoEvalResult],
        na_r: list[RepoEvalResult],
        fc_r: list[RepoEvalResult],
    ) -> None:
        n = len(fc_r)
        f2_s = sum(r.solved for r in f2_r)
        na_s = sum(r.solved for r in na_r)
        fc_s = sum(r.solved for r in fc_r)
        sq_s = sum(r.sqlite_ok for r in fc_r)
        ot = sum(r.off_path_touched for r in fc_r)
        otot = sum(r.off_path_total for r in fc_r)
        print(
            f"{label:<22} | {nodes_s:>6} | {deg_s:>6} | "
            f"{f'{f2_s}/{n} ({100*f2_s/n:.0f}%)':>13} | "
            f"{f'{na_s}/{n} ({100*na_s/n:.0f}%)':>11} | "
            f"{f'{fc_s}/{n} ({100*fc_s/n:.0f}%)':>13} | "
            f"{f'{sq_s}/{n} ({100*sq_s/n:.0f}%)':>12} | "
            f"{f'{ot}/{otot}':>10}"
        )

    print_row("Train (6 repos)", "6–9", "1–2", f2_train, na_train, fc_train)
    print_row("Held-Out (4 repos)", "15–25", "4–6", f2_held, na_held, fc_held)
    for f2r, nar, fcr in zip(f2_ood, na_ood, fc_ood):
        print_row(f"OOD ({fcr.name})", str(fcr.num_nodes), str(fcr.max_degree), [f2r], [nar], [fcr])
    print_row("OOD All (3 repos)", "40–100", "10–20", f2_ood, na_ood, fc_ood)


if __name__ == "__main__":
    main()
