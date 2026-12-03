"""Audit templates over the graph: one chain per route, end to end.

``orm_api_db_front`` walks each endpoint both ways:

* down — handler → helpers (call / reads edges, a few hops) → the ORM
  models those functions touch, with read or write;
* up — the frontend fetchers linked by ``calls_http`` → the
  components / hooks that call them.

Then it names the breaks: a fetch with no route, a route no client
calls, a mutating route that never reaches a model, a GET that writes,
a model no route reaches.

ORM models are recognised from AST facts plus the class source:
SQLAlchemy (``DeclarativeBase`` / ``__tablename__``), Django
(``models.Model``), SQLModel (``table=True``), Mongo documents,
TypeORM / JPA / sequelize decorators (``@Entity``, ``@Table``,
``@Document``, ``@Schema``) and EF Core ``DbSet<T>``. Which models a
function touches is read from its edges and its source text, so no
scanner change is needed.
"""
from __future__ import annotations

import ast
import re
import textwrap
from collections import deque
from typing import Any, Dict, List, Optional, Set

from evariste.graph.annotations import is_test_file
from evariste.graph.model import Graph, Node, base_names

TEMPLATES = ("orm_api_db_front",)

_ROOT_BASES = re.compile(
    r"\b(declarativebase|declarative_base|db\.model|models\.model|"
    r"document|dynamicdocument|peewee\.model|ormar\.model|"
    r"tortoise\.models\.model)\b")
_ABSTRACT_ROOTS = re.compile(r"\b(declarativebase|declarative_base)\b")
_ORM_DECORATORS = re.compile(r"^@?(entity|table|document|schema)\b", re.I)
_TABLE_MARK = re.compile(r"__tablename__|__table__\s*=|table\s*=\s*True")
_TABLENAME = re.compile(r"__tablename__\s*=\s*[\"'](\w+)")
_DBSET = re.compile(r"DbSet<\s*(\w+)\s*>")

_WRITE_VERB = (r"(add|add_all|commit|save|insert\w*|update\w*|delete\w*|remove|create\w*|"
               r"upsert|bulk_\w+|merge|persist|flush|destroy)")
_SQL_WRITE = r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM)\b"
_WRITE_OPS = re.compile(rf"\.{_WRITE_VERB}\s*\(|{_SQL_WRITE}", re.I)
_WRITE_METHOD = re.compile(rf"^{_WRITE_VERB}$", re.I)
_SQL_WRITE_RE = re.compile(_SQL_WRITE, re.I)
# Values and annotations that make a local a plain collection, whose
# ``.add`` / ``.update`` / ``.remove`` is not a database write.
_COLLECTION_NODES = (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)
_COLLECTION_NAMES = frozenset({"dict", "list", "set", "defaultdict", "OrderedDict",
                               "Counter", "deque", "Dict", "List", "Set", "DefaultDict",
                               "MutableMapping", "MutableSet"})
_MUTATING = {"POST", "PUT", "PATCH", "DELETE"}

_MAX_DEPTH = 4
_MAX_VISIT = 200


def _source_of(graph: Graph, node: Node) -> str:
    if not node.file or not node.line:
        return ""
    text = graph.sources.get(node.file)
    if text is None:
        try:
            with open(node.file, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            return ""
    lines = text.splitlines()
    end = node.end_line or min(len(lines), node.line + 80)
    return "\n".join(lines[node.line - 1:end])


def orm_models(graph: Graph) -> Dict[str, Node]:
    """``id → class node`` for every persisted model in the graph."""
    classes = [n for n in graph.nodes.values() if n.kind == "class"]
    models: Dict[str, Node] = {}
    # Declarative bases: subclasses of these are tables.
    roots: Set[str] = {
        n.label for n in graph.nodes.values()
        if n.kind == "global" and "declarative_base(" in _source_of(graph, n)
    }
    for n in classes:
        bases = (n.signature or "").lower()
        if _ROOT_BASES.search(bases):
            if _ABSTRACT_ROOTS.search(bases) and not _TABLE_MARK.search(_source_of(graph, n)):
                roots.add(n.label)
            else:
                models[n.id] = n
        elif "table=true" in bases.replace(" ", ""):
            # SQLModel tables often inherit a shared schema base.
            models[n.id] = n
        elif any(_ORM_DECORATORS.match(d or "") for d in (n.decorators or [])):
            models[n.id] = n
        elif "dbcontext" in bases:
            sets = set(_DBSET.findall(_source_of(graph, n)))
            models.update({m.id: m for m in classes if m.label in sets})
    changed = True
    while changed:
        changed = False
        names = roots | {m.label for m in models.values()}
        for n in classes:
            if n.id in models or n.label in roots:
                continue
            if {b.rsplit(".", 1)[-1] for b in base_names(n.signature)} & names:
                models[n.id] = n
                changed = True
    # Tables only raw SQL defines (``CREATE TABLE`` strings): the scanner
    # links the functions whose SQL reads or writes them.
    mapped = {t.lower() for m in models.values() for t in _TABLENAME.findall(_source_of(graph, m))}
    for n in graph.nodes.values():
        if n.annotation == "sql_table" and n.label.lower() not in mapped:
            models[n.id] = n
    return models


def _out(graph: Graph) -> Dict[str, List[Any]]:
    idx: Dict[str, List[Any]] = {}
    for e in graph.edges:
        idx.setdefault(e.source, []).append(e)
    return idx


def _in(graph: Graph) -> Dict[str, List[Any]]:
    idx: Dict[str, List[Any]] = {}
    for e in graph.edges:
        idx.setdefault(e.target, []).append(e)
    return idx


def _reach(graph: Graph, start: str, out: Dict[str, List[Any]]) -> List[Node]:
    seen = {start}
    order: List[Node] = []
    q = deque([(start, 0)])
    while q and len(order) < _MAX_VISIT:
        nid, depth = q.popleft()
        node = graph.nodes.get(nid)
        if node is None:
            continue
        order.append(node)
        if depth >= _MAX_DEPTH:
            continue
        for e in out.get(nid, ()):
            if e.kind in ("call", "reads") and e.target not in seen:
                tgt = graph.nodes.get(e.target)
                if tgt is not None and tgt.kind in ("function", "endpoint", "class", "global"):
                    seen.add(e.target)
                    q.append((e.target, depth + 1))
    return order


def _is_collection(value: Optional[ast.AST]) -> bool:
    if isinstance(value, _COLLECTION_NODES):
        return True
    if isinstance(value, ast.Call):
        value = value.func
    if isinstance(value, ast.Subscript):
        value = value.value
    name = value.attr if isinstance(value, ast.Attribute) else getattr(value, "id", None)
    return name in _COLLECTION_NAMES


def _receiver_root(node: ast.AST) -> Optional[str]:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _python_facts(src: str) -> Optional[tuple]:
    """``(names used in code, writes?)`` for a Python function, or ``None``
    when the text is not Python. Docstrings and comments name nothing, and
    mutating a local dict / list / set is not a write."""
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:
        return None
    names: Set[str] = set()
    collections: Set[str] = set()
    calls: List[ast.Call] = []
    sql_write = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.Call):
            calls.append(n)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            sql_write = sql_write or bool(_SQL_WRITE_RE.search(n.value))
        if isinstance(n, ast.Assign) and _is_collection(n.value):
            collections.update(t.id for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and (
                _is_collection(n.annotation) or _is_collection(n.value)):
            collections.add(n.target.id)
        elif isinstance(n, ast.arg) and n.annotation is not None and _is_collection(n.annotation):
            collections.add(n.arg)
    writes = sql_write or any(
        isinstance(c.func, ast.Attribute) and _WRITE_METHOD.match(c.func.attr)
        and _receiver_root(c.func.value) not in collections
        for c in calls)
    return names, writes


def _touches(graph: Graph, fn: Node, models: Dict[str, Node],
             out: Dict[str, List[Any]]) -> Dict[str, str]:
    """``model id → "read" | "write"`` for one function."""
    if fn.kind not in ("function", "endpoint"):
        return {}
    linked = [e for e in out.get(fn.id, ()) if e.target in models]
    hit: Set[str] = {e.target for e in linked}
    src = _source_of(graph, fn)
    is_py = bool(src and (fn.file or "").endswith(".py"))
    facts: Optional[tuple] = None
    if src:
        # Cheap substring check before running ast.parse on every function.
        class_models = [(mid, m) for mid, m in models.items() if m.kind == "class" and m.label in src]
        if class_models and is_py:
            facts = _python_facts(src)
        for mid, m in class_models:
            named = (m.label in facts[0]) if facts else bool(
                re.search(rf"\b{re.escape(m.label)}\b", src))
            if named:
                hit.add(mid)
    if not hit:
        return {}
    if is_py and facts is None and _WRITE_OPS.search(src):
        facts = _python_facts(src)
    writes = any(e.kind == "writes" for e in linked) or (
        facts[1] if facts else bool(_WRITE_OPS.search(src)))
    return {mid: "write" if writes else "read" for mid in hit}


def _in_scope(node: Node, scope: Optional[str]) -> bool:
    if not scope:
        return True
    return node.id.startswith(scope) or (node.route or "").split(" ", 1)[-1].startswith(scope)


def orm_api_db_front(graph: Graph, scope: Optional[str] = None,
                     limit: int = 40) -> Dict[str, Any]:
    from evariste.analysis.mesh import _dangling_http_calls

    models = orm_models(graph)
    out, inc = _out(graph), _in(graph)
    endpoints = sorted(
        (n for n in graph.nodes.values()
         if n.kind == "endpoint" and n.route and _in_scope(n, scope)),
        key=lambda n: (n.route or "", n.id))

    chains: List[Dict[str, Any]] = []
    breaks: List[Dict[str, Any]] = []
    reached: Dict[str, Set[str]] = {}
    for ep in endpoints:
        method = (ep.route or "").split(" ", 1)[0].upper()
        touched: Dict[str, str] = {}
        path: List[str] = []
        for fn in _reach(graph, ep.id, out):
            t = _touches(graph, fn, models, out)
            for mid, op in t.items():
                if touched.get(mid) != "write":
                    touched[mid] = op
            if t and fn.id != ep.id:
                path.append(fn.id)
        callers = {e.source for e in inc.get(ep.id, ()) if e.kind == "calls_http"}
        tests = sorted(c for c in callers if is_test_file(getattr(graph.nodes.get(c), "file", None)))
        fetchers = sorted(callers.difference(tests))
        ui: Set[str] = set()
        for f in fetchers:
            for e in inc.get(f, ()):
                if e.kind == "call":
                    ui.add(e.source)
                    caller = graph.nodes.get(e.source)
                    if caller is not None and caller.label.startswith("use"):
                        ui.update(x.source for x in inc.get(caller.id, ()) if x.kind == "call")
        for mid in touched:
            reached.setdefault(mid, set()).add(ep.route or ep.id)

        row_breaks: List[str] = []
        if not fetchers:
            row_breaks.append("no_frontend_caller")
        if method in _MUTATING and not touched:
            row_breaks.append("mutation_reaches_no_model")
        if method == "GET" and "write" in touched.values():
            row_breaks.append("get_writes")
        for b in row_breaks:
            breaks.append({"kind": b, "where": ep.route, "node": ep.id})
        chains.append({
            "route": ep.route,
            "handler": ep.id,
            "db_path": path[:6],
            "models": {models[m].label: op for m, op in sorted(touched.items())},
            "fetchers": fetchers,
            "tests": tests[:8],
            "ui": sorted(ui)[:8],
            "breaks": row_breaks,
        })

    for d in _dangling_http_calls(graph):
        node = graph.nodes.get(d["from"])
        if node is not None and _in_scope(node, scope):
            breaks.append({"kind": "fetch_without_route",
                           "where": f"{d['method']} {d['url']}",
                           "node": d["from"], "line": d["line"]})
    if not scope:
        for mid, m in sorted(models.items()):
            if mid not in reached:
                breaks.append({"kind": "model_unreached",
                               "where": m.label, "node": mid})

    counts: Dict[str, int] = {}
    for b in breaks:
        counts[b["kind"]] = counts.get(b["kind"], 0) + 1
    chains.sort(key=lambda c: (not c["breaks"], c["route"] or ""))
    return {
        "template": "orm_api_db_front",
        "scope": scope,
        "summary": {
            "routes": len(endpoints),
            "models": len(models),
            "routes_with_front": sum(1 for c in chains if c["fetchers"]),
            "routes_with_db": sum(1 for c in chains if c["models"]),
            "breaks": counts,
        },
        "chains": chains[:limit],
        "truncated": max(0, len(chains) - limit),
        "breaks": breaks[: limit * 2],
        "next": _next_steps(counts, bool(models)),
    }


def _next_steps(counts: Dict[str, int], has_models: bool) -> List[str]:
    steps: List[str] = []
    if counts.get("fetch_without_route"):
        steps.append("fetch_without_route: open each fetch; fix the URL/method or "
                     "add the route, then `contracts scope=<router>` to confirm.")
    if counts.get("get_writes"):
        steps.append("get_writes: a GET that writes is unsafe to cache/retry; "
                     "move the write behind POST/PUT.")
    if counts.get("mutation_reaches_no_model"):
        steps.append("mutation_reaches_no_model: `trace` the handler — the write may "
                     "go through a raw client the graph cannot see; `flag` it if so.")
    if counts.get("no_frontend_caller"):
        steps.append("no_frontend_caller: public API, webhook or dead route? "
                     "`inspect` it; `dust` confirms dead code.")
    if counts.get("model_unreached"):
        steps.append("model_unreached: no route reaches it — background job, "
                     "migration-only, or dead.")
    if not has_models:
        steps.append("No ORM model recognised. If this stack uses one, `flag` "
                     "kind=missing_node with the ORM name.")
    return steps


def run(graph: Graph, template: str, scope: Optional[str] = None,
        limit: int = 40) -> Dict[str, Any]:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; one of {', '.join(TEMPLATES)}")
    return orm_api_db_front(graph, scope=scope, limit=limit)

