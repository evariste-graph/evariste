"""Pure data layer for the static call graph.

This module holds the three dataclasses :class:`Node`, :class:`Edge`,
:class:`Graph` plus the ``{repo}::`` multi-repo helpers and the
per-request contextvar swap.  Nothing here parses source, walks ASTs,
or imports any language-specific visitor — it's deliberately a *leaf*:

* language visitors (:mod:`evariste.scanner.languages.typescript`,
  :mod:`evariste.scanner.languages.java`) depend on it, not the other way round,
* the orchestrator :mod:`evariste.scanner.engine` depends on it for the data
  types and on the visitors for dispatch,
* downstream tools (:mod:`evariste.mcp`, :mod:`evariste.analysis.audit`, the
  server package) depend on :mod:`evariste.scanner.engine` for the public
  ``scan`` entry point and transitively get these dataclasses.

Why split this out
------------------
Before this split the self-scan reported a "cycle" between
``static`` and ``static_ts`` / ``static_java``.  The cycle was a
metric artefact — ``static_ts._h_enum_declaration`` calling
``static.Node(...)`` is a *data constructor* call, not a logic
callback.  Having the visitors import ``Node``/``Edge``/``Graph`` from
this leaf module makes the metric honest: the call graph is now a DAG
with this module at the bottom and the orchestrator / visitors as
siblings on top.

Backwards compatibility
-----------------------
Everything exported here is also re-exported from
:mod:`evariste.scanner.engine`, so every ``from evariste.scanner.engine import Graph``
in the codebase (and in tests, snapshots, downstream users) keeps
working.
"""
from __future__ import annotations

import contextvars as _contextvars
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = [
    "Node", "Edge", "Graph", "GRAPH",
    "REPO_ID_SEP", "strip_repo",
    "current_graph", "set_active_graph", "reset_active_graph",
]


# --------------------------------------------------------------------------- #
# Dataclasses                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class Node:
    """A single vertex of the static graph.

    ``id`` is a fully-qualified, project-relative name like
    ``my_pkg.api.users.create_user``. That string doubles as Cytoscape's
    node id on the frontend, so it must be stable across scans.

    ``fields`` (optional) carries Pydantic-model field declarations
    when we detect a class inheriting from ``BaseModel``. Each entry is
    ``{"name": ..., "annotation": ..., "default": ...}``. Surfacing
    this in the node lets the inspector show the model's shape right
    alongside any function whose parameter is annotated with it.
    """

    id: str
    label: str
    kind: str                         # "module" | "class" | "function" | "endpoint" | "global"
    file: Optional[str] = None
    line: Optional[int] = None
    end_line: Optional[int] = None    # for source extraction (``ast.end_lineno``)
    parent: Optional[str] = None      # compound-node parent (module / class)
    route: Optional[str] = None       # e.g. "GET /users" for endpoints
    fields: Optional[List[dict]] = None
    annotation: Optional[str] = None
    signature: Optional[str] = None
    docstring: Optional[str] = None
    # Semantic role labels (multi-label). See :mod:`evariste.scanner.engine`
    # for the full list of recognised archetypes.
    pattern: Optional[List[str]] = None
    decorators: Optional[List[str]] = None
    # Per-parameter value-domain summary, populated for functions only.
    # Keys: ``annotation`` (type hint as written), ``default`` (literal
    # repr), ``observed`` (sorted list of distinct literal reprs seen
    # at call sites). See :func:`evariste.scanner.engine._merge_observations`.
    params: Optional[Dict[str, dict]] = None
    # Reachability flags (petit poucet).
    dispatched_from_main: bool = False
    exported_via_all: bool = False
    referenced_at_module_level: bool = False
    # Multi-repo workspace tag. ``None`` for single-repo scans.
    # When set, the id is prefixed ``{repo}::{qname}``.
    repo: Optional[str] = None
    # Outbound HTTP calls captured by the TS/JS visitor; see
    # :mod:`evariste.scanner.languages.typescript` for the entry schema.
    http_calls: Optional[List[dict]] = None
    # Logging call sites inside this function's body, in file order.
    # Each entry is ``{"line": int, "level": str, "in_except": bool}``
    # where ``level`` is one of ``debug|info|warning|error|critical|
    # exception|print`` (``print`` covers ``print()``/``pprint()``
    # since those still land somewhere, just not on a logger).
    # ``None`` for non-function nodes and for languages whose visitor
    # hasn't been extended yet (TS/Java emit None today — the
    # :mod:`evariste.analysis.log_coverage` detector treats None as "unknown"
    # and skips, which is the right default for mixed-language scans).
    log_calls: Optional[List[dict]] = None
    # ``except:`` blocks inside this function's body.  Each entry is
    # ``{"line", "end_line", "has_log"}``.  Used by the log-coverage
    # detector to flag swallowed exceptions (``except`` without a log
    # or ``raise`` inside the handler), which is the single highest-
    # signal gap in triageable error reporting.
    except_blocks: Optional[List[dict]] = None
    # Exact AST address captured at scan time across all languages
    # (Python AST + tree-sitter TS/JS/Java/C#/Dart) so Knowledge Graph
    # nodes resolve to Code Graph nodes and O(1) AST byte spans.
    start_byte: Optional[int] = None
    end_byte: Optional[int] = None
    ast_kind: Optional[str] = None
    ast_path: Optional[str] = None
    # Deduplicated string / UI text literals extracted inside this symbol's
    # AST body during scan so ``recall._text_hits`` does not re-read files.
    literals: Optional[List[str]] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Edge:
    source: str
    target: str
    kind: str = "call"                # "call" | "contains" | "reads" | "writes"
    # Lines in ``source``'s file where this call/reference appears.
    call_lines: List[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Graph:
    """In-memory graph. ``nodes`` is keyed by id to make merges idempotent
    (re-scanning the same project should not duplicate vertices)."""

    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)
    # File text captured at scan time, keyed by the absolute path
    # stored on ``Node.file``. The clone is deleted after the scan;
    # excerpt reads this copy when the path is gone (bridge / Fly).
    sources: Dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    # Package version that built this graph. ``brief`` compares it
    # with the running server so an old gateway can't pretend it
    # understands a newer snapshot.
    built_with: Optional[str] = None
    # Things the scan could not do well enough to trust silently (a scan
    # root below the import root, …). Shipped with the snapshot; ``brief``
    # shows them.
    warnings: List[str] = field(default_factory=list, compare=False)
    # Index by (source, target, kind) so merge() can combine call-site
    # lists rather than silently dropping the second edge.
    _edges_by_key: Dict[tuple, Edge] = field(default_factory=dict)
    # Transient call-site arg observations, accumulated by ``_Visitor``
    # and folded into ``Node.params`` by
    # :func:`evariste.scanner.engine._merge_observations` at the end of each
    # :func:`evariste.scanner.engine.scan`.  Layout:
    #   { callee_id: { param_name: [literal_repr, ...] } }
    _observations: Dict[str, Dict[str, List[str]]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # FastAPI dependency aliases (``AdminUser = Annotated[User,
    # Depends(get_admin)]``) → provider ids, and every annotation name a
    # function's parameters use as ``(function, name, line)``. Folded into
    # call edges by :func:`evariste.scanner.resolution.link_di_aliases`.
    _di_aliases: Dict[str, List[str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    _di_uses: List[tuple] = field(
        default_factory=list, repr=False, compare=False,
    )
    # ``class id → {field: class ref}`` from ``self.users = UserRepository(…)``
    # and ``users: UserRepository``, so ``store.users.get()`` resolves.
    _field_types: Dict[str, Dict[str, str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # ``module id → {name: import target}`` for module-level imports, so
    # ``pkg.models.User`` follows ``pkg/models/__init__.py``'s re-export.
    _reexports: Dict[str, Dict[str, str]] = field(
        default_factory=dict, repr=False, compare=False,
    )
    # Monotonic version bumped whenever nodes or edges mutate so lazy
    # indexes (adjacency, inverted search index, diffusion prior,
    # knowledge graph) stay consistent without re-scanning every query.
    _mutation_version: int = field(default=0, repr=False, compare=False)
    _adj_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _prior_adj_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _search_index_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _knowledge_cache: Optional[tuple] = field(default=None, repr=False, compare=False)

    def _bump_version(self) -> None:
        self._mutation_version += 1

    def adjacency(self) -> tuple:
        """Cached ``(out_calls, in_calls, in_http, out_http)`` maps.

        Rebuilt only when the graph mutates (or edge count changes via
        direct list mutation), avoiding repeated ``O(|E|)`` scans in
        ``recall.change_map`` and callers.
        """
        sig = (self._mutation_version, len(self.edges))
        cached = self._adj_cache
        if cached is not None and cached[0] == sig:
            return cached[1]
        out_calls: Dict[str, List[str]] = {}
        in_calls: Dict[str, List[str]] = {}
        in_http: Dict[str, List[str]] = {}
        out_http: Dict[str, List[str]] = {}
        for edge in self.edges:
            if edge.kind == "call":
                out_calls.setdefault(edge.source, []).append(edge.target)
                in_calls.setdefault(edge.target, []).append(edge.source)
            elif edge.kind == "calls_http":
                in_http.setdefault(edge.target, []).append(edge.source)
                out_http.setdefault(edge.source, []).append(edge.target)
        maps = (out_calls, in_calls, in_http, out_http)
        self._adj_cache = (sig, maps)
        return maps

    def add_node(self, node: Node) -> None:
        """Add or upgrade a node.

        Upgrade rule: when the same id is re-added, keep whichever
        record carries the most information.  Placeholder call targets
        (no file) must give way to real definitions (have file+line);
        plain functions must give way to endpoints (which tag a route).
        """
        existing = self.nodes.get(node.id)
        if existing is None:
            self.nodes[node.id] = node
            self._bump_version()
            return
        is_upgrade = (
            (existing.file is None and node.file is not None)
            or (existing.kind == "function" and node.kind == "endpoint")
        )
        if is_upgrade:
            self.nodes[node.id] = node
            self._bump_version()

    def add_edge(self, edge: Edge) -> None:
        """Add or merge an edge.

        Merges by ``(source, target, kind)`` key, concatenating
        ``call_lines`` while preserving order and dropping duplicates.
        """
        key = (edge.source, edge.target, edge.kind)
        existing = self._edges_by_key.get(key)
        if existing is None:
            self._edges_by_key[key] = edge
            self.edges.append(edge)
            self._bump_version()
            return
        existing.call_lines = list(
            dict.fromkeys(existing.call_lines + edge.call_lines)
        )

    def find_edge(self, source: str, target: str,
                  kind: Optional[str] = None) -> Optional[Edge]:
        """Look up an edge by endpoints.  ``kind=None`` tries
        ``call`` first, then falls back to ``reads`` / ``writes``.
        """
        if kind is not None:
            return self._edges_by_key.get((source, target, kind))
        for k in ("call", "reads", "writes"):
            hit = self._edges_by_key.get((source, target, k))
            if hit is not None:
                return hit
        return None

    def to_dict(self) -> dict:
        out = {
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
        }
        if self.warnings:
            out["warnings"] = list(self.warnings)
        hooks = getattr(self, "_ts_hook_calls", None)
        if hooks:
            out["hook_calls"] = [list(h) for h in hooks]
        return out

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)


def base_names(signature: Optional[str]) -> List[str]:
    """Base classes in a class node's ``signature``: ``(Base, Generic[T],
    table=True)`` → ``["Base", "Generic"]``. Keywords are not bases."""
    text = (signature or "").strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    items, depth, cur = [], 0, ""
    for ch in text + ",":
        if ch == "," and depth == 0:
            items.append(cur.strip())
            cur = ""
            continue
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        cur += ch
    return [i.split("[", 1)[0].strip() for i in items if i and "=" not in i.split("[", 1)[0]]


# --------------------------------------------------------------------------- #
# Shared singleton + per-request swap                                         #
# --------------------------------------------------------------------------- #
# Single shared graph instance. The server reads from it; scan() writes.
# In the multi-tenant API gateway the ``_active_graph`` contextvar below
# overrides it on a per-request / per-WS-connection basis, so N tenants'
# calls can interleave in one Uvicorn worker without any cross-talk.
GRAPH = Graph()


_active_graph: _contextvars.ContextVar[Optional[Graph]] = _contextvars.ContextVar(
    "evariste_active_graph", default=None,
)


def current_graph() -> Graph:
    """Return the graph active in the current execution context.

    * If a request handler / WS connection has called
      ``_active_graph.set(g)`` (typically the multi-tenant gateway
      after authenticating a Bearer token and loading the matching
      snapshot from cache or SQLite), that ``g`` is returned.
    * Otherwise the module-level :data:`GRAPH` singleton is returned,
      preserving single-tenant CLI behavior bit-for-bit.
    """
    scoped = _active_graph.get()
    return scoped if scoped is not None else GRAPH


def set_active_graph(graph: Optional[Graph]) -> _contextvars.Token:
    """Bind ``graph`` (or ``None`` to clear) for the current execution
    context.  Returns a token to pass to :func:`reset_active_graph`;
    always pair in try/finally so an exception in dispatch can't leak
    the binding into another tenant's request.
    """
    return _active_graph.set(graph)


def reset_active_graph(token: _contextvars.Token) -> None:
    _active_graph.reset(token)


# --------------------------------------------------------------------------- #
# Multi-repo namespacing                                                      #
# --------------------------------------------------------------------------- #
# Delimiter chosen so it can never legally appear in a Python / TS / Java
# qname (identifiers can't contain ``:``), which means we can round-trip
# ``"{repo}::{qname}".split("::", 1)`` losslessly without an escape
# scheme.  Kept here as a module constant so tests and downstream tools
# can import it rather than hard-coding the string.
REPO_ID_SEP = "::"


def strip_repo(node_id: str) -> Tuple[Optional[str], str]:
    """Peel the ``{repo}::`` prefix off a node id if present.

    Returns ``(repo, qname)``. For legacy single-repo ids the tuple
    is ``(None, qname)`` — callers can uniformly treat ``repo`` as
    optional metadata and use ``qname`` for anything that used to
    split the id on ``"."``.
    """
    if REPO_ID_SEP in node_id:
        head, tail = node_id.split(REPO_ID_SEP, 1)
        return head, tail
    return None, node_id
