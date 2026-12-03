"""Scan passes for what the call graph alone does not show.

* SQL tables: a ``CREATE TABLE`` string becomes a ``global`` node
  (``annotation="sql_table"``); every function whose string literals
  read or write it gets a ``reads`` / ``writes`` edge with the line.
* pytest: a test that names a fixture as a parameter gets a ``call``
  edge to that fixture.
* Test HTTP calls: ``client.get("/user/...")`` inside a test file is
  recorded on ``Node.http_calls`` (marked ``test``), so the front→back
  linker ties the test to the route it hits.
* Styles: Tailwind theme tokens and CSS classes become ``global``
  nodes (``annotation="style_token"`` / ``"css_class"``) with their
  value in ``signature``.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from evariste.graph.annotations import is_test_file
from evariste.graph.model import Edge, Graph, Node

_CREATE_TABLE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`]?(\w+)", re.I)
_SQL_USE = re.compile(
    r"\b(DELETE\s+FROM|INSERT\s+(?:OR\s+\w+\s+)?INTO|UPDATE|FROM|JOIN)\s+[\"`]?(\w+)", re.I)
_SQL_HINT = re.compile(r"\b(TABLE|FROM|INTO|UPDATE|JOIN)\b", re.I)
_HTTP_VERBS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
_BODY_KW = frozenset({"json", "data", "content", "files"})


# ─── Visitor hooks (called from static._Visitor) ────────────────────

def note_string(graph: Graph, owner: str, text: str, line: int) -> None:
    """Keep string literals that look like SQL for :func:`link_sql_tables`."""
    if len(text) < 10 or not _SQL_HINT.search(text):
        return
    graph.__dict__.setdefault("_sql_strings", []).append((owner, text, line))


def _url_of(arg: ast.AST) -> Optional[str]:
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    if isinstance(arg, ast.JoinedStr):
        out = []
        for part in arg.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                out.append(part.value)
            else:
                out.append("{}")
        return "".join(out)
    return None


def test_http_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """``client.post("/x", json=...)`` → ``{"method", "url", "line", ...}``."""
    func = call.func
    if not isinstance(func, ast.Attribute) or not call.args:
        return None
    verb = func.attr.lower()
    args = list(call.args)
    if verb == "request" and len(args) >= 2:
        m = _url_of(args[0])
        verb = (m or "").lower()
        args = args[1:]
    if verb not in _HTTP_VERBS:
        return None
    url = _url_of(args[0])
    if not url or not url.startswith("/"):
        return None
    return {
        "method": verb.upper(),
        "url": url,
        "line": call.lineno,
        "has_body": any(k.arg in _BODY_KW for k in call.keywords),
        "test": True,
    }


_HTTP_CLIENTS = ("httpx", "requests", "aiohttp", "client", "http", "session")


def _receiver_root(expr: ast.AST) -> str:
    """``httpx.Client(...).post`` → ``httpx``; ``self.client.get`` → ``client``."""
    while True:
        if isinstance(expr, ast.Call):
            expr = expr.func
        elif isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                return expr.attr.lower()
            expr = expr.value
        elif isinstance(expr, ast.Name):
            return expr.id.lower()
        else:
            return ""


def runtime_http_call(call: ast.Call,
                      local: Optional[Dict[int, ast.AST]] = None) -> Optional[Dict[str, Any]]:
    """``httpx.post(f"{base}/v1/x", ...)`` in app code → an ``http_calls``
    entry, so a Python client of a route shows up as its caller.

    Stricter than :func:`test_http_call`: the receiver must look like an
    HTTP client (``session.get(Model, id)`` is SQLAlchemy), and the URL
    must be a literal or f-string carrying a path. A leading base URL
    placeholder (``{base}/v1/x``) is dropped; a full URL keeps its path.
    ``local`` maps an argument position to the string a local variable
    was assigned in the same function.
    """
    func = call.func
    if not isinstance(func, ast.Attribute) or not call.args:
        return None
    root = _receiver_root(func.value)
    if not any(c in root for c in _HTTP_CLIENTS):
        return None
    url_at = 1 if func.attr.lower() == "request" and len(call.args) >= 2 else 0
    url = _url_of((local or {}).get(url_at, call.args[url_at]))
    if not url:
        return None
    if "://" in url:
        rest = url.split("://", 1)[1]
        url = rest[rest.find("/"):] if "/" in rest else ""
    while url.startswith("{}"):
        url = url[2:]
    if not url.startswith("/") or url == "/":
        return None
    args = list(call.args)
    args[url_at] = ast.Constant(value=url)
    probe = ast.Call(func=func, args=args, keywords=call.keywords)
    probe.lineno = call.lineno
    hc = test_http_call(probe)
    if hc is not None:
        hc["test"] = False
        # May target a third-party API: links when a route matches, but
        # is never reported as a dangling fetch.
        hc["outbound"] = True
    return hc


# ─── Post-scan passes (run before the repo prefix is applied) ───────

def link_sql_tables(graph: Graph) -> int:
    strings: List[Tuple[str, str, int]] = graph.__dict__.pop("_sql_strings", [])
    if not strings:
        return 0
    tables: Dict[str, str] = {}
    for owner, text, line in strings:
        src = graph.nodes.get(owner)
        if src is None or is_test_file(src.file):
            continue
        for name in _CREATE_TABLE.findall(text):
            key = name.lower()
            if key in tables:
                continue
            module = owner
            node = graph.nodes.get(owner)
            while node is not None and node.kind != "module" and node.parent:
                module = node.parent
                node = graph.nodes.get(module)
            tid = f"{module}.{key}"
            if tid in graph.nodes and graph.nodes[tid].annotation != "sql_table":
                continue
            graph.add_node(Node(
                id=tid, label=key, kind="global", parent=module,
                file=src.file if src else None, line=line,
                annotation="sql_table", signature=f"CREATE TABLE {key}",
            ))
            tables[key] = tid
    if not tables:
        return 0
    linked = 0
    for owner, text, line in strings:
        node = graph.nodes.get(owner)
        if node is None or node.kind not in ("function", "endpoint"):
            continue
        for verb, name in _SQL_USE.findall(text):
            tid = tables.get(name.lower())
            if tid is None:
                continue
            v = verb.upper()
            kind = "writes" if v.startswith(("INSERT", "UPDATE", "DELETE")) else "reads"
            graph.add_edge(Edge(source=owner, target=tid, kind=kind, call_lines=[line]))
            linked += 1
    return linked


def link_fixtures(graph: Graph) -> int:
    fixtures: Dict[str, List[Node]] = {}
    for n in graph.nodes.values():
        if n.kind == "function" and is_test_file(n.file) and any(
                "fixture" in d for d in (n.decorators or [])):
            fixtures.setdefault(n.label, []).append(n)
    if not fixtures:
        return 0
    linked = 0
    for n in list(graph.nodes.values()):
        if n.kind != "function" or not n.params or not is_test_file(n.file):
            continue
        for pname in n.params:
            options = fixtures.get(pname)
            if not options:
                continue
            same = [f for f in options if f.parent == n.parent]
            local = [f for f in options if f.file and n.file
                     and os.path.dirname(f.file) == os.path.dirname(n.file)]
            pick = (same or local or options)[0]
            if pick.id == n.id:
                continue
            graph.add_edge(Edge(source=n.id, target=pick.id, kind="call",
                                call_lines=[n.line] if n.line else []))
            linked += 1
    return linked


def tests_reaching(graph: Graph, node_id: str, *, depth: int = 3,
                   limit: int = 15) -> List[Dict[str, Any]]:
    """Tests that call this symbol, or hit its route, within ``depth`` hops."""
    rev: Dict[str, List[Tuple[str, str]]] = {}
    for e in graph.edges:
        if e.kind in ("call", "calls_http"):
            rev.setdefault(e.target, []).append((e.source, e.kind))
    seen = {node_id}
    frontier = [node_id]
    found: List[Dict[str, Any]] = []
    for hop in range(1, depth + 1):
        nxt = []
        for cur in frontier:
            for src, kind in rev.get(cur, ()):
                if src in seen:
                    continue
                seen.add(src)
                n = graph.nodes.get(src)
                if n is None:
                    continue
                if is_test_file(n.file):
                    if n.label.startswith("test"):
                        from evariste.graph.paths import rel_path
                        found.append({"id": n.id, "hops": hop, "via": kind,
                                      "file": rel_path(n.file, graph), "line": n.line})
                    continue
                nxt.append(src)
        frontier = nxt
    found.sort(key=lambda t: (t["hops"], t["id"]))
    return found[:limit]


# ─── Styles ─────────────────────────────────────────────────────────

_KEY_OPEN = re.compile(r"^\s*['\"]?([\w-]+)['\"]?\s*:\s*\{\s*$")
_KEY_VALUE = re.compile(r"^\s*['\"]?([\w-]+)['\"]?\s*:\s*(['\"][^'\"]*['\"]|\[[^\]]*\]|[\d.]+)\s*,?\s*(//.*)?$")
_CSS_RULE = re.compile(r"^\s*\.([A-Za-z][\w-]*)\s*(?:[:{,]|$)")
_STYLE_DIR_SKIP = frozenset({"node_modules", "dist", "build", ".git", ".venv", "venv", "__pycache__", ".next"})


def _theme_tokens(text: str) -> Iterable[Tuple[str, str, int]]:
    stack: List[str] = []
    for i, line in enumerate(text.splitlines(), 1):
        m = _KEY_OPEN.match(line)
        if m:
            stack.append(m.group(1))
            continue
        m = _KEY_VALUE.match(line)
        if m and stack and ("theme" in stack or "extend" in stack):
            path = [s for s in stack if s not in ("theme", "extend")] + [m.group(1)]
            yield ".".join(path), m.group(2).strip("'\""), i
        closes = line.count("}") - line.count("{")
        for _ in range(max(0, closes)):
            if stack:
                stack.pop()


def _css_classes(text: str) -> Iterable[Tuple[str, str, int]]:
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        m = _CSS_RULE.match(line)
        if not m:
            continue
        body = []
        for nxt in lines[i - 1:i + 8]:
            body.append(nxt.strip())
            if "}" in nxt:
                break
        yield m.group(1), " ".join(body)[:200], i


def index_styles(graph: Graph, root: Path, qname) -> int:
    """Tailwind theme tokens and CSS classes under ``root``."""
    added = 0
    base = root if root.is_dir() else root.parent
    walk_root = base
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(walk_root):
        dirnames[:] = [d for d in dirnames if d not in _STYLE_DIR_SKIP and not d.startswith(".")]
        for fn in filenames:
            if fn.endswith(".css") or fn.startswith("tailwind.config."):
                files.append(Path(dirpath) / fn)
    for file in files:
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        module = qname(file, base) + ("_css" if file.suffix == ".css" else "")
        if module not in graph.nodes:
            graph.add_node(Node(id=module, label=file.name, kind="module", file=str(file), line=1))
        rows = (_css_classes(text) if file.suffix == ".css" else _theme_tokens(text))
        kind = "css_class" if file.suffix == ".css" else "style_token"
        seen = set()
        for name, value, line in rows:
            nid = f"{module}.{name}"
            if nid in seen:
                continue
            seen.add(nid)
            graph.add_node(Node(id=nid, label=name, kind="global", parent=module,
                                file=str(file), line=line, annotation=kind,
                                signature=value))
            graph.add_edge(Edge(source=module, target=nid, kind="contains"))
            added += 1
    return added
